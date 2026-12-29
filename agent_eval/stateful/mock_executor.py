"""In-memory smoke engine for Chronos. Simulates the same visible tool dialogue without subprocesses."""
from __future__ import annotations

import json

from ..common import canonical_json
from ..experience_miner import domain_scope_allows
from ..openharness_bundle import tools_for_scope
from .mock_llm import _fingerprint, _infer, _reply
from .protocol import EpisodeOutcome, EpisodeSpec
from .suites import _ChronosSuite, experience_card


def _solve(rule: dict, task: dict) -> dict:
    checksum = (task["a"] * rule["x"] + task["b"] * rule["y"] + rule["offset"]) % rule["modulus"]
    if task["mode"] == "odd":
        checksum ^= rule["mask"]
    tags = sorted({s.lower() for s in task["tags"]}, reverse=rule["descending"])
    return dict(checksum=checksum, canonical_tags=rule["delim"].join(tags),
                envelope_code=f"{rule['prefix']}-{checksum:03d}-{len(tags)}")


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
            parent_sha256=input_snapshot_sha256, tools_sha256=_fingerprint(["read", "write", "bash", "custom_tool"]),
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
