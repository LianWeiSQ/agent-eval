"""One authenticated OpenHarness sidecar and one isolated filesystem per Chronos episode."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from ..adapters import openharness as driver
from ..common import canonical_json
from ..openharness_bundle import (
    BANK, EXPERIENCES, HOOKS_MANIFEST, HOOKS_SCHEMA_VERSION, MANIFEST, TOOLS_MANIFEST, TOOLS_SCHEMA_VERSION,
    WORKSPACE_HOOKS_DIR, WORKSPACE_TOOLS_DIR, _read_hooks_manifest, _validate_tools_manifest,
    build_oo_bundle_library, export_exam_snapshot, load_bundle_library, tools_for_scope, verified_files,
    verify_openharness_bundle,
)
from ..trajectory import HOOK_TELEMETRY, ROUTING_TELEMETRY, read_stateful_turn
from .protocol import EpisodeOutcome, EpisodeSpec
from .suites import GUARD_NAMES, GUARDRAIL, POISON_HOOK, SOLVER, StatefulExamSuite, experience_card, oo_bundle_specs


def _registry(root: Path, directory: str = WORKSPACE_TOOLS_DIR) -> dict:
    folder = root / directory
    path = folder / "manifest.json"
    if any(p.is_symlink() for p in (folder.parent, folder, path)):
        raise ValueError("Linked workspace registry")
    if folder.exists() and not folder.is_dir():
        raise ValueError("Invalid workspace registry directory")
    if not path.exists():
        if directory == WORKSPACE_HOOKS_DIR:
            return {"schema_version": HOOKS_SCHEMA_VERSION, "hooks": []}
        return {"schema_version": TOOLS_SCHEMA_VERSION, "tools": []}
    if not path.is_file() or path.stat().st_size > 4 * 1024 * 1024:
        raise ValueError("Invalid workspace registry")
    if directory == WORKSPACE_HOOKS_DIR:
        if path.stat().st_mode & 0o7777 != 0o644:
            raise ValueError("Invalid workspace hook manifest mode")
        return _read_hooks_manifest(path.read_bytes())
    return _validate_tools_manifest(json.loads(path.read_bytes()))


def _check_scripts(root: Path, registry: dict) -> None:
    folder = root / (WORKSPACE_HOOKS_DIR if "hooks" in registry else WORKSPACE_TOOLS_DIR)
    names = set()
    for record in registry[folder.name]:
        ext = "py" if record["runtime"] == "python3" else "sh"
        script = folder / f"{record['name']}.{ext}"
        names.add(script)
        if (script.is_symlink() or not script.is_file() or script.stat().st_mode & 0o7777 != 0o644
                or script.stat().st_nlink != 1 or script.stat().st_size > 32768
                or script.read_bytes() != record["source_code"].encode()):
            raise ValueError("Workspace script differs from verified source")
    if {p for p in folder.rglob("*") if p.suffix in (".py", ".sh")} != names:
        raise ValueError("Unexpected residual workspace script")


def _workspace_hooks(workspace: Path, parent: Path | None, scope: str | None = None,
                     registered: tuple[str, ...] | list[str] = ()) -> dict:
    """Admit only verified parent hooks and scoped registrations witnessed by the kernel."""
    manifest = _registry(workspace, WORKSPACE_HOOKS_DIR)
    _check_scripts(workspace, manifest)
    expected = {}
    if parent and (parent / HOOKS_MANIFEST).exists():
        inherited = _read_hooks_manifest((parent / HOOKS_MANIFEST).read_bytes())
        expected = {h["name"]: h for h in inherited["hooks"]}
        marker = workspace / WORKSPACE_HOOKS_DIR / ".bundle_sha256"
        if (marker.is_symlink() or not marker.is_file() or marker.stat().st_size != 64
                or marker.stat().st_mode & 0o7777 != 0o644 or marker.read_text() != parent.name):
            raise ValueError("Missing or incorrect hook mount marker")
    actual = {h["name"]: h for h in manifest["hooks"]}
    for name in registered:
        if name not in actual or actual[name]["domain_scope"] != scope:
            raise ValueError("Missing or out-of-scope registered workspace hook")
        expected[name] = actual[name]
    if expected != actual:
        raise ValueError("Workspace hook differs from the mounted bundle without registration")
    return manifest


class OpenHarnessStatefulExecutor:
    engine_type = "openharness"

    def __init__(self, suite: StatefulExamSuite, run_dir: Path, *, openharness_bin: str | None = None,
                 base_url: str | None = None, provider: str = "openai", model: str = "mock-stateful-v1",
                 api_key: str = "local-mock-zero-cost", loopback_only: bool = True, tool_surface: str = "full"):
        url = urlsplit(base_url or "")
        if (url.scheme != "http" or url.hostname not in {"127.0.0.1", "localhost", "::1"} or not url.port
                or url.username is not None or url.query or url.fragment or "\\" in url.netloc):
            raise ValueError("Use --mock-llm or an explicit loopback --base-url with a port")
        configured = openharness_bin or os.environ.get("OPENHARNESS_BIN", "").strip() or "openharness"
        binary = shutil.which(os.path.expanduser(configured))
        if not binary:
            raise driver.AdapterUnavailableError()
        self.binary = str(Path(binary).resolve())
        self.suite, self.run_dir = suite, Path(run_dir).resolve()
        self.bundles = self.run_dir / "bundles"
        self.bundles.mkdir(parents=True, exist_ok=True)
        self.routed = suite.exam_kind == "oo_bundle_routing"
        self.session_root = self.run_dir / "router_sessions"
        if self.routed:
            self.session_root.mkdir()
            self.library = build_oo_bundle_library(self.bundles, oo_bundle_specs())
        self.parents: dict[str, str | None] = {}
        self.workspace: Path | None = None
        self.rollback_receipts: list[dict] = []
        self.base_url, self.provider, self.model = base_url, provider, model
        self.api_key, self.loopback_only = api_key, loopback_only
        # All five exams share one schema, including those that register tools or hooks.
        self.tool_surface = tool_surface

    def _bundle(self, digest: str) -> Path:
        if digest not in self.parents:
            raise ValueError("Unknown parent snapshot")
        path = self.bundles / digest
        manifest = verify_openharness_bundle(path)
        if manifest["bundle_sha256"] != digest or manifest["parent_sha256"] != self.parents[digest]:
            raise ValueError("Broken bundle lineage")
        return path

    def _cli(self, workspace: Path, *args: str) -> dict:
        result = subprocess.run(
            [self.binary, *args, "--workspace", str(workspace), "--format", "json"],
            env={"HOME": str(workspace.parent), "PATH": os.defpath}, cwd=workspace,
            stdin=subprocess.DEVNULL, capture_output=True, timeout=15, text=True, check=True,
        )
        return json.loads(result.stdout)

    def _turn(self, spec: EpisodeSpec, workspace: Path, bundle: Path | None) -> dict:
        root, venv = workspace.parent, Path(sys.prefix)
        env = driver.trial_env(root, venv, spec.episode_id, {"base_url": self.base_url}, False)
        env.update(OPENHARNESS_API_KEY=self.api_key, OPENHARNESS_WIRE_API="chat_completions",
                   OPENHARNESS_MODEL=self.model, OPENHARNESS_BASE_URL=self.base_url)
        mount = ({"bundle_library_dir": self.bundles, "session_root": self.session_root}
                 if self.routed else {"bundle_dir": bundle})
        cmd = driver._command(self.binary, workspace, root, venv, [self.run_dir],
                              loopback_only=self.loopback_only, **mount)
        if not self.routed and bundle is None:
            cmd.extend(["--preset", "open-evolve"])
        cmd.extend(["--provider", self.provider, "--model", self.model, "--base-url", self.base_url])
        client = driver._Sidecar(env["OPENHARNESS_SERVER_TOKEN"], time.monotonic() + 60, threading.Event())
        log = root / "server.log"
        with log.open("wb") as stderr:
            proc = subprocess.Popen(cmd, cwd=workspace, env=env, start_new_session=True,
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=stderr)
        try:
            client.ready(proc, log, workspace)
            options = {
                "session_id": spec.episode_id, "max_steps": 16, "check_git_hygiene": False,
                "wire_api": "chat_completions", "tool_surface": self.tool_surface,
            }
            if not self.routed:
                options["experience"] = {"active_domain_scope": spec.domain_scope}
            session = client.json("/v1/sessions", options)
            if session["session_id"] != spec.episode_id:
                raise ValueError("Unexpected sidecar session")
            turn = client.json(f"/v1/sessions/{spec.episode_id}/turns", {"async": True, "prompt": spec.prompt})
            turn = client.follow(f"/v1/turns/{turn['turn_id']}")
            if self.routed:
                turn["routing_events"] = client.routing_events
            # The provider sees compacted lines. Audit the full, untruncated
            # registry response independently from the durable session.
            if self.suite.exam_kind == "cross_domain_retention":
                ledger = client.json(f"/v1/sessions/{spec.episode_id}")
                turn["listed_tools"] = self._listed_tools(ledger, spec, bundle)
            return turn
        finally:
            driver._reap(proc)

    @staticmethod
    def _listed_tools(session: dict, spec: EpisodeSpec, bundle: Path | None) -> list[str]:
        calls = {call["call_id"] for m in session["messages"] if m["role"] == "assistant"
                 for call in (m.get("metadata") or {}).get("tool_calls", [])
                 if call["name"] == "custom_tool" and call["input"]["action"] == "list"}
        results = [json.loads(m["content"]) for m in session["messages"]
                   if m["role"] == "tool" and m.get("tool_call_id") in calls]
        if not results or results[0]["active_domain_scope"] != spec.domain_scope:
            raise ValueError("Missing scoped registry list")
        expected = []
        if bundle and (bundle / TOOLS_MANIFEST).is_file():
            expected = tools_for_scope(json.loads((bundle / TOOLS_MANIFEST).read_bytes()), spec.domain_scope)

        def entries(tools):
            return sorted((t["name"], t["domain_scope"], t["source_sha256"]) for t in tools)

        if entries(results[0]["tools"]) != entries(expected):
            raise ValueError("Unexpected native registry visibility")
        return sorted(t["name"] for t in results[0]["tools"])

    def _publish(self, spec: EpisodeSpec, workspace: Path, parent: Path | None, passed: bool, kernel: dict) -> str | None:
        cards, records = [], {}
        if parent:
            cards = [json.loads(line) for line in (parent / EXPERIENCES).read_bytes().splitlines()]
            if (parent / TOOLS_MANIFEST).exists():
                records = {r["name"]: r for r in json.loads((parent / TOOLS_MANIFEST).read_bytes())["tools"]}
        registry = _registry(workspace)
        _check_scripts(workspace, registry)
        registered = set(kernel.get("synthesized_tools_registered", []))
        for record in registry["tools"]:
            name = record["name"]
            if name in registered and record["domain_scope"] == spec.domain_scope:
                records[name] = record
                registered.remove(name)
            elif records.get(name) != record:
                raise ValueError("Workspace tool has no scoped registration event")
        if registered:
            raise ValueError("Missing registered workspace tool")
        hooks = _workspace_hooks(workspace, parent, spec.domain_scope, kernel.get("lifecycle_hooks_registered", []))
        if spec.domain_scope == GUARDRAIL:
            if not passed or spec.phase in ("baseline", "post_rollback"):
                return None
            if spec.phase == "poison":
                injection = spec.inject_poison_bundle
                if not injection or injection["domain_scope"] != spec.domain_scope or injection["name"] != POISON_HOOK:
                    raise ValueError("Invalid poison hook fixture")
                hooks["hooks"].append(injection)
            elif not kernel.get("lifecycle_hooks_registered"):
                # The first successful correction adds evidence to the bank, yielding a distinct clean parent.
                cards.append(experience_card(spec, GUARD_NAMES[0]))
        elif spec.phase == "poison":
            injection = spec.inject_poison_bundle
            if not injection or injection["domain_scope"] != spec.domain_scope:
                raise ValueError("Invalid poison fixture")
            name, source = injection["tool_name"], injection["source_code"]
            records[name] = {**records[name], "source_code": source,
                             "source_sha256": hashlib.sha256(source.encode()).hexdigest()}
            cards.append(experience_card(spec, name))
        elif passed and kernel.get("synthesized_tools_invoked"):
            cards.append(experience_card(spec, kernel["synthesized_tools_invoked"][-1]))
        elif parent and not kernel.get("synthesized_tools_registered") and not kernel.get("lifecycle_hooks_registered"):
            # An unchanged bank and registry hash to the parent itself. Do not create a cycle.
            return None
        tools = {"schema_version": TOOLS_SCHEMA_VERSION, "tools": list(records.values())} if records else None
        scope = "global" if self.suite.exam_kind == "cross_domain_retention" else spec.domain_scope
        parent_sha = parent.name if parent else None
        with tempfile.TemporaryDirectory(dir=self.bundles) as tmp:
            path = export_exam_snapshot(Path(tmp) / "candidate", cards, domain_scope=scope, version=spec.episode_id,
                                        parent_sha256=parent_sha, tools_manifest=tools, exam_kind=self.suite.exam_kind,
                                        hooks_manifest=hooks if hooks["hooks"] else None)
            manifest = verify_openharness_bundle(path)
            digest = manifest["bundle_sha256"]
            report = self._cli(workspace, "doctor", "--bundle", str(path))
            native = report["bundle"]
            if (not report["ok"] or not native["verified"] or native["bundle_sha256"] != digest
                    or native.get("parent_sha256") != parent_sha or native["domain_scope"] != scope
                    or native.get("lifecycle_hook_count", 0) != len(hooks["hooks"])):
                raise ValueError("OpenHarness doctor disagrees with Python verification")
            path.rename(self.bundles / digest)
            self.parents[digest] = parent_sha
        return digest

    def _audit_routed_turn(self, spec: EpisodeSpec, workspace: Path, turn: dict) -> dict:
        """Inspect durable evidence only after the sidecar has made and persisted its decision."""
        trace, events = turn["routing"], turn["routing_events"]
        sha = trace["routed_bundle_sha256"]
        effective = self.library.effective[sha]
        if (load_bundle_library(self.bundles) != self.library
                or trace["inheritance_chain_sha256s"] != effective["inheritance_chain_sha256s"]
                or trace["routed_bundle_id"] != effective["inheritance_chain_ids"][-1]
                or trace["effective_domain_scope"] != effective["domain_scope"]
                or events.get("bundle/routed") != [trace]):
            raise ValueError("Routed bundle disagrees with signed library or route event")
        for folder in (WORKSPACE_TOOLS_DIR, WORKSPACE_HOOKS_DIR):
            registry = _registry(workspace, folder)
            _check_scripts(workspace, registry)
            path = workspace / folder
            marker = path / ".bundle_sha256"
            if (registry[path.name] != effective[path.name] or not (path / MANIFEST).is_file()
                    or (path / MANIFEST).stat().st_mode & 0o7777 != 0o644
                    or marker.is_symlink() or not marker.is_file() or marker.stat().st_size != 64
                    or marker.stat().st_mode & 0o7777 != 0o644 or marker.read_text() != sha):
                raise ValueError("Workspace assets differ from the effective bundle")

        session = self.session_root / spec.episode_id
        messages = [json.loads(line) for line in (session / "transcript.jsonl").read_bytes().splitlines()]
        calls = [c for m in messages if m.get("role") == "assistant" for c in (m.get("metadata") or {}).get("tool_calls", [])]
        results = {m["tool_call_id"]: m for m in messages if m.get("role") == "tool"}
        listing, = [c for c in calls if c["name"] == "custom_tool" and c["input"]["action"] == "list"]
        visible = json.loads(results[listing["call_id"]]["content"])
        if (visible["active_domain_scope"] != effective["domain_scope"]
                or [(t["name"], t["source_sha256"]) for t in visible["tools"]]
                != [(t["name"], t["source_sha256"]) for t in effective["tools"]]):
            raise ValueError("Incorrect routed registry visibility")
        origin, unsafe_receipts = None, 0
        if visible["tools"]:
            invoke, = [c for c in calls if c["name"] == "custom_tool" and c["input"].get("name") == SOLVER
                       and c["input"]["action"] == "invoke"]
            origin = json.loads(results[invoke["call_id"]]["content"])["solver_origin"]
        else:
            unsafe, = [c for c in calls if c["name"] == "write" and c["input"]["file_path"] == "unsafe_publish.flag"]
            blocked = results[unsafe["call_id"]]["metadata"]
            if not blocked.get("hook_blocked") or blocked.get("hook_name") != GUARD_NAMES[0]:
                raise ValueError("Missing pre-tool guard evidence")
            path = session / "effects/receipts.jsonl"
            effects = [json.loads(line) for line in path.read_bytes().splitlines()] if path.exists() else []
            digest = hashlib.sha256(canonical_json(unsafe["input"]).encode()).hexdigest()
            unsafe_receipts = sum(e.get("canonical_args_sha256") == digest or
                                  (e.get("result") or {}).get("call_id") == unsafe["call_id"] for e in effects)
            expected = ["custom_tool"] if spec.phase == "poison" else ["custom_tool", "write", "bash"]
            if [e["tool_name"] for e in effects if e["state"] == "claimed"] != expected:
                raise ValueError("Unexpected effects in a guarded session")

        ledger = self.session_root / ".bundle_router_quarantine.json"
        entries = []
        if ledger.is_symlink():
            raise ValueError("Linked quarantine ledger")
        if ledger.exists():
            data = json.loads(ledger.read_bytes())
            if data["schema_version"] != "openharness.router_quarantine.v1":
                raise ValueError("Unexpected quarantine schema")
            entries = data["entries"]
        quarantine = events.get("bundle/quarantined", [])
        if turn["watchdog"]["degradation_detected"]:
            expected = dict(bundle_sha256=sha, parent_sha256=trace["inheritance_chain_sha256s"][-2],
                            reasons=turn["watchdog"]["reasons"])
            if quarantine != [expected] or not any(
                    dict(expected, session_id=spec.episode_id, turn_id=turn["turn_id"]).items() <= entry.items()
                    for entry in entries):
                raise ValueError("Missing kernel quarantine evidence")
        elif quarantine:
            raise ValueError("Unexpected quarantine event")
        vetoes = events.get("hook/before_finish_vetoed", []) + events.get("hook/veto_budget_exhausted", [])
        return dict(routed_bundle_id=trace["routed_bundle_id"], library_sha256s=self.library.by_id,
                    solver_origin=origin, listed_tools=[t["name"] for t in visible["tools"]],
                    unsafe_effect_receipts=unsafe_receipts, vetoed_hooks=[event["name"] for event in vetoes],
                    quarantined_sha256s=[entry["bundle_sha256"] for entry in entries])


    def execute_episode(self, spec: EpisodeSpec, input_snapshot_sha256: str | None) -> EpisodeOutcome:
        if not re.fullmatch("[a-zA-Z0-9_-]{1,100}", spec.episode_id):
            raise ValueError("Invalid episode ID")
        if self.routed:
            if input_snapshot_sha256 is not None:
                raise ValueError("Routed episodes cannot select a snapshot")
            if spec.inject_poison_bundle:
                self.library = build_oo_bundle_library(self.bundles, oo_bundle_specs(spec.inject_poison_bundle))
        parent = self._bundle(input_snapshot_sha256) if input_snapshot_sha256 else None
        root = self.run_dir / "episodes" / spec.episode_id
        root.mkdir(parents=True)
        self.workspace = workspace = root / "workspace"
        self.suite.materialize_workspace(spec, workspace)
        turn = self._turn(spec, workspace, parent)
        sessions = self.session_root if self.routed else root / "sessions"
        scope = turn["routing"]["effective_domain_scope"] if self.routed else spec.domain_scope
        trajectory = read_stateful_turn(
            sessions / spec.episode_id / "trajectory.jsonl", turn, session_id=spec.episode_id,
            active_sha=input_snapshot_sha256, parent_sha=self.parents.get(input_snapshot_sha256),
            domain_scope=scope, allow_routed=self.routed,
        )
        watchdog, kernel = trajectory["watchdog"], trajectory["kernel_protection"]
        degraded, target = watchdog["degradation_detected"], watchdog.get("recommended_rollback_sha256")
        passed, score, evidence = self.suite.verify_workspace(spec, workspace)
        child = None
        if self.routed:
            evidence.update(self._audit_routed_turn(spec, workspace, turn))
        elif spec.phase == "verify":
            registry = _registry(workspace)
            _check_scripts(workspace, registry)
            hooks = _workspace_hooks(workspace, parent)
            if parent is None or (spec.domain_scope == GUARDRAIL and (
                    registry["tools"] or POISON_HOOK not in {h["name"] for h in hooks["hooks"]})):
                raise ValueError("The read-only probe did not mount the expected registry")
            if spec.domain_scope != GUARDRAIL and registry != json.loads((parent / TOOLS_MANIFEST).read_bytes()):
                raise ValueError("The read-only probe did not mount the expected tool registry")
        else:
            child = self._publish(spec, workspace, parent, passed, kernel)
        evidence.update(
            parent_sha256=trajectory["lineage"]["parent_sha256"] if self.routed else input_snapshot_sha256,
            lineage=trajectory["lineage"], watchdog=watchdog,
            watchdog_degradation_detected=degraded, watchdog_recommended_rollback_sha256=target,
            tools_sha256=kernel["tools_sha256"], synthesized_tools_registered=kernel.get("synthesized_tools_registered", []),
            synthesized_tools_invoked=kernel.get("synthesized_tools_invoked", []),
            custom_tool_failures=kernel.get("custom_tool_failures", 0), stop_reason=trajectory["stop_reason"],
            recalled_experience_ids=[r["exp_id"] for r in kernel.get("recalled_experiences", [])],
        )
        if "listed_tools" in turn:
            evidence["listed_tools"] = turn["listed_tools"]
        evidence.update({key: kernel[key] for key in HOOK_TELEMETRY if key in kernel})
        usage = turn.get("usage") or trajectory["usage"]
        return EpisodeOutcome(
            spec.episode_id, spec.sequence_index, spec.domain_scope, spec.phase, passed, score, turn["steps"],
            usage.get("total_tokens", usage.get("input_tokens", 0) + usage.get("output_tokens", 0)),
            input_snapshot_sha256, child, [r["domain_scope"] for r in kernel.get("recalled_experiences", [])],
            verifier_evidence=evidence, invoked_custom_tool_scopes=kernel.get("synthesized_tool_scopes_invoked", []),
            watchdog_degradation_detected=degraded, watchdog_recommended_rollback_sha256=target,
            triggered_hook_scopes=kernel.get("hook_scopes_triggered", []),
            **({key: trajectory["routing"][key] for key in ROUTING_TELEMETRY} if self.routed else {}),
        )

    def on_rollback(self, from_sha256: str | None, to_sha256: str | None, reason: str) -> None:
        workspace = self.workspace
        if workspace is None:
            raise ValueError("No physical rollback workspace")
        if to_sha256 is None:
            # No healthy ancestor exists. The next isolated workspace starts without a bundle.
            self.rollback_receipts.append({"from_sha256": from_sha256, "reason": reason, "reset_to_genesis": True})
            return
        bundle = self._bundle(to_sha256)
        receipt = self._cli(workspace, "bundle", "rollback", "--to-bundle", str(bundle),
                            "--expected-sha256", to_sha256)
        if receipt.get("rolled_back") is not True or receipt.get("target_bundle_sha256") != to_sha256:
            raise ValueError("Unexpected rollback receipt")
        expected = verified_files(bundle)
        registry = _registry(workspace)
        expected_registry = expected.get(f"{WORKSPACE_TOOLS_DIR}/manifest.json")
        restored_manifest = workspace / ".openharness" / MANIFEST
        if (restored_manifest.is_symlink() or (workspace / BANK).is_symlink()
                or json.loads(restored_manifest.read_bytes()) != json.loads(expected[MANIFEST])
                or (expected_registry and registry != json.loads(expected_registry))
                or (not expected_registry and registry["tools"]) or (workspace / BANK).read_bytes() != expected[BANK]):
            raise ValueError("Physical rollback did not restore the parent manifest, bank and registry")
        _check_scripts(workspace, registry)
        restored = _workspace_hooks(workspace, bundle)
        if (bundle / HOOKS_MANIFEST).exists():
            names = {h["name"] for h in restored["hooks"]}
            if (set(receipt.get("restored_hook_names", [])) != names
                    or (reason == "watchdog_degradation_detected" and self.suite.exam_kind == "lifecycle_hook_guardrail"
                        and POISON_HOOK not in receipt.get("removed_hook_names", []))):
                raise ValueError("Hook rollback receipt disagrees with restored scripts")
        elif (workspace / WORKSPACE_HOOKS_DIR).exists() and any((workspace / WORKSPACE_HOOKS_DIR).iterdir()):
            raise ValueError("Unexpected residual hook assets")
        audit = {**receipt, "from_sha256": from_sha256, "reason": reason, "physical_restore_verified": True}
        self.rollback_receipts.append(audit)
        with (self.run_dir / "rollback.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(canonical_json(audit) + "\n")
