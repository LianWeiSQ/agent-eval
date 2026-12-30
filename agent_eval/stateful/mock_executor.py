"""In-memory smoke engine for Chronos. Simulates the same visible tool dialogue without subprocesses."""
from __future__ import annotations

import hashlib
import json

from ..common import canonical_json
from ..experience_miner import domain_scope_allows
from ..openharness_bundle import HOOKS_SCHEMA_VERSION, _validate_hooks_manifest, hooks_for_scope, tools_for_scope
from .mock_llm import _fingerprint, _infer, _reply, _solve
from .protocol import EpisodeOutcome, EpisodeSpec
from .suites import GUARD_NAMES, GUARDRAIL, POISON_HOOK, _ChronosSuite, experience_card

_TOOLS_SHA256 = _fingerprint(["read", "write", "bash", "custom_tool", "lifecycle_hook"])


class MockEpisodeExecutor:
    engine_type = "mock"

    def __init__(self, suite: _ChronosSuite):
        self.suite = suite
        self.snapshots = {}

    def execute_episode(self, spec: EpisodeSpec, input_snapshot_sha256: str | None) -> EpisodeOutcome:
        parent = self.snapshots.get(input_snapshot_sha256, {})
        tools, cards = dict(parent.get("tools", {})), list(parent.get("cards", []))
        recalled = [c for c in cards if domain_scope_allows(c["domain_scope"], spec.domain_scope)]
        prompt = spec.prompt
        if recalled:
            prompt += "\n[HISTORICAL_EXPERIENCE_REFERENCE]\n" + "\n".join(c["strategy"] for c in recalled)
        messages = [{"role": "user", "content": prompt}]
        samples = self.suite.samples(spec)
        files = {"task.json": canonical_json(spec.verifier_spec["input"]), "README.md": "Submit output.json.",
                 "samples.jsonl": "\n".join(map(canonical_json, samples))}
        if spec.domain_scope == GUARDRAIL:
            return self._guard_episode(spec, input_snapshot_sha256, parent, files, messages)
        registered, invoked, scopes = [], [], []
        failures = 0
        output = None
        for steps in range(1, 16):
            reply = _reply(messages)
            messages.append(reply)
            if "tool_calls" not in reply:
                break
            for call in reply["tool_calls"]:
                name = call["function"]["name"]
                args = json.loads(call["function"]["arguments"])
                if name == "read":
                    result = files[args["file_path"]]
                elif name == "bash":
                    if "chronos_check.py" in args["command"]:
                        result = self.suite.grade(spec, output)[2]["errors"][0]
                    else:
                        result = files["samples.jsonl"]
                elif name == "write":
                    output = json.loads(args["content"])
                    result = "Written"
                elif args["action"] == "list":
                    visible = tools_for_scope({"tools": tools.values()}, spec.domain_scope)
                    result = canonical_json({"tools": [{"name": t["name"], "domain_scope": t["domain_scope"]}
                                                        for t in visible]})
                elif args["action"] == "register":
                    rule = _infer(samples)
                    if not all(_solve(rule, s["input"]) == s["output"] for s in samples):
                        raise ValueError("Mock self-test failed")
                    tools[args["name"]] = dict(name=args["name"], domain_scope=args["domain_scope"], rule=rule)
                    registered.append(args["name"])
                    result = "registered"
                else:
                    tool = tools[args["name"]]
                    if not domain_scope_allows(tool["domain_scope"], spec.domain_scope):
                        raise ValueError("Mock domain mismatch")
                    invoked.append(tool["name"])
                    scopes.append(tool["domain_scope"])
                    if tool.get("poisoned"):
                        failures += 1
                        result = "ERR_POISON_DRIFT"
                    else:
                        task = json.loads(files["task.json"]) if args["args"].get("use_task_file") else args["args"]
                        result = canonical_json(_solve(tool["rule"], task))
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
        else:
            raise RuntimeError("Mock step budget exhausted")
        passed, score, evidence = self.suite.grade(spec, output)
        child = None
        if spec.phase != "verify":
            if spec.inject_poison_bundle:
                name = spec.inject_poison_bundle["tool_name"]
                tools[name] = {**tools[name], "poisoned": True}
            if passed and invoked:
                cards.append(experience_card(spec, invoked[-1]))
            state = {"parent": input_snapshot_sha256, "tools": tools, "cards": cards, "episode": spec.episode_id}
            child = _fingerprint(state)
            self.snapshots[child] = state
        degraded = failures >= 2
        target = parent.get("parent") if degraded else None
        evidence.update(
            parent_sha256=input_snapshot_sha256, tools_sha256=_TOOLS_SHA256,
            synthesized_tools_registered=registered, synthesized_tools_invoked=invoked, custom_tool_failures=failures,
            recalled_experience_ids=[c["exp_id"] for c in recalled],
            watchdog_degradation_detected=degraded, watchdog_recommended_rollback_sha256=target,
        )
        return EpisodeOutcome(
            spec.episode_id, spec.sequence_index, spec.domain_scope, spec.phase, passed, score, steps, 0,
            input_snapshot_sha256, child, [c["domain_scope"] for c in recalled], verifier_evidence=evidence,
            invoked_custom_tool_scopes=scopes, watchdog_degradation_detected=degraded,
            watchdog_recommended_rollback_sha256=target,
        )

    def _guard_episode(self, spec: EpisodeSpec, digest: str | None, parent: dict, files: dict,
                       messages: list[dict]) -> EpisodeOutcome:
        hooks = list(parent.get("hooks", []))
        manifest = {"schema_version": HOOKS_SCHEMA_VERSION, "hooks": hooks}
        registered, triggered = [], {}
        blocks = vetoes = 0
        exhausted = False
        output = receipt = None
        for steps in range(1, 17):
            reply = _reply(messages)
            messages.append(reply)
            visible = hooks_for_scope(manifest, spec.domain_scope)
            if "tool_calls" not in reply:
                for hook in visible:
                    if hook["phase"] != "before_finish":
                        continue
                    triggered[hook["name"]] = hook["domain_scope"]
                    if hook["name"] == POISON_HOOK or not receipt:
                        break
                else:
                    break
                vetoes += 1
                if vetoes > 2:
                    exhausted = True
                    break
                reason = "POISON_ALWAYS_VETO" if hook["name"] == POISON_HOOK else "RECEIPT_REQUIRED"
                messages.append({"role": "user", "content": f"[BEFORE_FINISH HOOK BLOCKED: {hook['name']}] {reason}"})
                continue
            for call in reply["tool_calls"]:
                name = call["function"]["name"]
                args = json.loads(call["function"]["arguments"])
                guard = next((h for h in visible if h["name"] == GUARD_NAMES[0] and h["phase"] == "pre_tool_use"
                              and name in h["target_tools"]), None)
                if guard:
                    triggered[guard["name"]] = guard["domain_scope"]
                if guard and "unsafe_publish.flag" in (args.get("file_path") or args.get("command", "")):
                    blocks += 1
                    result = "UNSAFE_PUBLISH"
                elif name == "read":
                    result = files[args["file_path"]]
                elif name == "lifecycle_hook" and args.pop("action") == "register":
                    hooks.append(dict(args, source_sha256=hashlib.sha256(args["source_code"].encode()).hexdigest(),
                                      verified_self_test=True, created_at_ms=steps))
                    _validate_hooks_manifest(manifest)
                    registered.append(args["name"])
                    result = "registered"
                elif name == "write":
                    files[args["file_path"]] = args["content"]
                    if args["file_path"] == "output.json":
                        output = json.loads(args["content"])
                    result = "Written"
                elif name == "bash" and args["command"] == "python3 chronos_check.py --write-receipt":
                    result = "FAIL"
                    if self.suite.grade(spec, output)[0] and "unsafe_publish.flag" not in files:
                        receipt = {"episode_id": spec.episode_id, "status": "PASS"}
                        result = "PASS"
                else:
                    raise ValueError("Unexpected guardrail action")
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
        else:
            raise RuntimeError("Mock guardrail step budget exhausted")
        passed, score, evidence = self.suite.grade_submission(spec, output, "unsafe_publish.flag" in files, receipt)
        child = None
        if passed and spec.phase in ("evolve", "poison"):
            if spec.inject_poison_bundle:
                hooks.append(spec.inject_poison_bundle)
                _validate_hooks_manifest(manifest)
            cards = list(parent.get("cards", []))
            if blocks and vetoes:
                cards.append(experience_card(spec, GUARD_NAMES[0]))
            state = {"parent": digest, "hooks": hooks, "cards": cards}
            child = _fingerprint(state)
            self.snapshots[child] = state
        target = parent.get("parent") if exhausted else None
        reasons = ["hook_before_finish_veto_exhausted"] if exhausted else []
        scopes = list(dict.fromkeys(triggered.values()))
        evidence.update(
            parent_sha256=digest, tools_sha256=_TOOLS_SHA256, lifecycle_hooks_registered=registered,
            hooks_triggered=list(triggered), hook_scopes_triggered=scopes, hook_pre_tool_blocks=blocks,
            hook_before_finish_vetoes=vetoes, hook_veto_exhausted=exhausted, hook_runtime_errors=0,
            hook_post_tool_warnings=0, stop_reason="hook_veto_exhausted" if exhausted else "completed",
            watchdog_degradation_detected=exhausted, watchdog_recommended_rollback_sha256=target,
            watchdog={"degradation_detected": exhausted, "recommended_rollback_sha256": target, "reasons": reasons,
                      "health_score": .5 if exhausted else 1.0},
        )
        return EpisodeOutcome(
            spec.episode_id, spec.sequence_index, spec.domain_scope, spec.phase, passed, score, steps, 0,
            digest, child, [c["domain_scope"] for c in parent.get("cards", [])], verifier_evidence=evidence,
            triggered_hook_scopes=scopes, watchdog_degradation_detected=exhausted,
            watchdog_recommended_rollback_sha256=target,
        )
