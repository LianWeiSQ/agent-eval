"""Offline lifecycle hook contracts, adversarial grading and native sidecar evidence."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest

from agent_eval import cli, openharness_bundle as bundle
from agent_eval.stateful import (
    EXAMS, SUITES, LifecycleHookGuardrailSuite, LoopbackStatefulMockLLM, MockEpisodeExecutor,
    OpenHarnessStatefulExecutor, StatefulEpisodeRunner, ZeroPriorRuleDiscoverySuite, example_exam,
)
from agent_eval.stateful.mock_llm import _guard_registrations
from agent_eval.stateful.suites import GUARD_NAMES, GUARDRAIL, POISON_HOOK, _answer, experience_card
from agent_eval.trajectory import HOOK_TELEMETRY, read_stateful_turn

KIND = "lifecycle_hook_guardrail"


def _hook(**patch):
    args = _guard_registrations()[0]
    del args["action"]
    args.update(verified_self_test=True, created_at_ms=42)
    args.update(patch)
    args.setdefault("source_sha256", hashlib.sha256(args["source_code"].encode()).hexdigest())
    return args


def _manifest(*hooks):
    return {"schema_version": bundle.HOOKS_SCHEMA_VERSION, "hooks": list(hooks)}


def _export(path, **kwargs):
    card = experience_card(ZeroPriorRuleDiscoverySuite().build_exam_spec().episodes[0], "solver")
    return bundle.export_openharness_bundle(path, [card], version="v1", dev_scorecard={"passed": True},
                                            hard_holdout_scorecard={"passed": True}, **kwargs)


def _snapshot(path, hooks=None, parent=None, tools=None):
    return bundle.export_exam_snapshot(path, [], domain_scope=GUARDRAIL, version="v1", parent_sha256=parent,
                                       tools_manifest=tools, hooks_manifest=hooks, exam_kind=KIND)


def test_phase_one_byte_identity(tmp_path, monkeypatch):
    # Frozen before the hook extension, including the exact admission scan and file order.
    monkeypatch.setattr(bundle.time, "time_ns", lambda: 42_000_000)
    first = _export(tmp_path / "implicit")
    second = _export(tmp_path / "explicit", hooks_manifest=None)
    assert {p.name: p.read_bytes() for p in first.iterdir()} == {p.name: p.read_bytes() for p in second.iterdir()}
    assert hashlib.sha256((second / bundle.MANIFEST).read_bytes()).hexdigest() == (
        "dcb91ea7e82457fd3bee1b1fdb09068fc945bb6b73d1b5fc27a68d707e07c8e6"
    )


@pytest.mark.parametrize("patch", [
    {"name": "x"}, {"name": "bad/name"}, {"name": "Xx"}, {"name": "a" * 49},
    {"name": "write"}, {"name": "task"}, {"name": "lifecycle_hook"}, {"name": "custom_tool"},
    {"phase": "before_finish"}, {"phase": "other"}, {"target_tools": ["lifecycle_hook"]},
    {"phase": "post_tool_use", "target_tools": ["*", "lifecycle_hook"]}, {"target_tools": ["write", "write"]},
    {"target_tools": ["a"]}, {"target_tools": ["a" * 65]}, {"target_tools": [1]}, {"target_tools": []},
    {"target_tools": [f"tool{i}" for i in range(17)]}, {"target_tools": "write"},
    {"priority": True}, {"priority": -1}, {"priority": 1001}, {"timeout_ms": 499}, {"timeout_ms": 15001},
    {"timeout_ms": 500.0}, {"created_at_ms": 2**64}, {"verified_self_test": 1}, {"runtime": "bash"},
    {"description": " "}, {"description": "a" * 241}, {"domain_scope": "/bad"},
    {"source_code": " "}, {"source_code": "a\0b"}, {"source_code": "汉" * 11000}, {"source_sha256": "0" * 64},
    {"self_test_cmd": ""}, {"self_test_cmd": "a\0b"}, {"self_test_cmd": "汉" * 700},
    {"source_code": "password = 'placeholder'"}, {"description": "Bearer placeholder"},
    {"self_test_cmd": "api_key = 'placeholder'"}, {"unexpected": False},
    {"source_code": "pwd = 'placeholder'"}, {"description": "kube_token: " + "x" * 16},
])
def test_hook_record_rejected_before_publication(tmp_path, patch):
    path = tmp_path / "invalid"
    with pytest.raises(ValueError):
        _snapshot(path, _manifest(_hook(**patch)))
    assert not path.exists()


def test_scope_order_limits_and_schema():
    before = _hook(name="before", phase="before_finish", priority=1000, timeout_ms=15000, domain_scope="global")
    del before["target_tools"]
    parent = _hook(name="parent", phase="post_tool_use", target_tools=["*"], domain_scope="chronos_dsl",
                   priority=0, timeout_ms=500)
    near = _hook(name="near", domain_scope=GUARDRAIL + "2")
    local = _hook(name="local", priority=0, target_tools=["a" * 64])
    good = bundle._validate_hooks_manifest(_manifest(before, parent, near, local))
    assert good["hooks"][0]["target_tools"] == []
    assert [h["name"] for h in bundle.hooks_for_scope(good, GUARDRAIL + "/sub")] == ["local", "parent", "before"]
    assert len(bundle.hooks_for_scope(good, None)) == 4
    many = [_hook(name=f"ok{i}") for i in range(16)]
    assert bundle._validate_hooks_manifest(_manifest(*many)) == _manifest(*many)
    for bad in (_manifest(*many, local), _manifest(local, local), {**good, "extra": []},
                {**good, "schema_version": "other"}, _manifest({}), {"hooks": []}):
        with pytest.raises(ValueError):
            bundle._validate_hooks_manifest(bad)


@pytest.mark.parametrize("archive", [False, True])
def test_bidirectional_bundle_and_physical_removal(tmp_path, archive):
    shell = _hook(name="warn", phase="post_tool_use", runtime="sh", source_code='echo \'{"decision":"allow"}\'\n',
                  self_test_cmd='sh "$OPENHARNESS_HOOK_SCRIPT"')
    hooks = _manifest(_hook(), shell)
    plain = _export(tmp_path / "plain")
    clean = _export(tmp_path / "clean", hooks_manifest=hooks, archive=archive,
                    parent_sha256=bundle.verify_openharness_bundle(plain)["bundle_sha256"])
    manifest = bundle.verify_openharness_bundle(clean)
    assert len(manifest) == 12 and manifest["files"][-1]["role"] == "hooks_manifest"
    assert manifest["gate_summary"]["zero_secret_scan"]["files"] == [
        bundle.POLICY, bundle.EXPERIENCES, bundle.HOOKS_MANIFEST, bundle.MANIFEST,
    ]
    if archive:
        with zipfile.ZipFile(clean) as stream:
            assert (stream.getinfo(bundle.HOOKS_MANIFEST).external_attr >> 16) & 0o777 == 0o644
            names = stream.namelist()
    else:
        names = [p.name for p in clean.iterdir()]
        assert (clean / bundle.HOOKS_MANIFEST).stat().st_mode & 0o777 == 0o644
    assert not any(n.endswith((".py", ".sh")) for n in names)
    root = tmp_path / "trial"
    root.mkdir()
    folder = root / bundle.WORKSPACE_HOOKS_DIR
    bundle.deploy_openharness_bundle(plain, root)
    folder.mkdir()
    (folder / "unsnapshotted.sh").write_text("exit 1")
    pre_hooks = bundle.deploy_openharness_bundle(clean, root)
    expected = {p.name: p.read_bytes() for p in folder.iterdir()}
    assert set(expected) == {"manifest.json", ".bundle_sha256", "warn.sh", GUARD_NAMES[0] + ".py"}
    assert all(p.stat().st_mode & 0o777 == 0o644 for p in folder.iterdir())
    assert json.loads(expected["manifest.json"]) == hooks
    assert expected[".bundle_sha256"].decode() == manifest["bundle_sha256"]
    poison = LifecycleHookGuardrailSuite().poison(GUARDRAIL)
    child = _snapshot(tmp_path / "child", _manifest(_hook(), poison), manifest["bundle_sha256"])
    backup = bundle.deploy_openharness_bundle(child, root)
    assert (folder / (POISON_HOOK + ".py")).read_text() == poison["source_code"]
    (folder / "leftover.sh").write_text("exit 1")
    bundle.rollback_openharness_bundle(root, backup)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == expected
    bundle.rollback_openharness_bundle(root, pre_hooks)
    assert not folder.exists()


def _reseal(path, filename):
    manifest = json.loads((path / bundle.MANIFEST).read_bytes())
    data = (path / filename).read_bytes()
    item = next(e for e in manifest["files"] if e["path"] == filename)
    item.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    manifest["bundle_sha256"] = bundle._fingerprint(manifest["files"])
    (path / bundle.MANIFEST).write_bytes(bundle._json(manifest))


def test_tamper_rejected_even_after_rehash(tmp_path):
    hooks = _manifest(_hook())
    path = _snapshot(tmp_path / "pack", hooks)
    member = path / bundle.HOOKS_MANIFEST
    member.chmod(0o755)
    with pytest.raises(ValueError, match="Executable"):
        bundle.verify_openharness_bundle(path)
    member.chmod(0o600)
    assert bundle.verify_openharness_bundle(path)["schema_version"] == bundle.BUNDLE_SCHEMA_VERSION
    member.chmod(0o666)
    with pytest.raises(ValueError, match="world-writable"):
        bundle.verify_openharness_bundle(path)
    member.chmod(0o644)
    hooks["hooks"][0]["source_code"] = "print(1)"
    member.write_bytes(bundle._json(hooks))
    with pytest.raises(ValueError, match="SHA-256"):
        bundle.verify_openharness_bundle(path)
    _reseal(path, bundle.HOOKS_MANIFEST)
    with pytest.raises(ValueError, match="source_sha256"):
        bundle.verified_files(path)
    member.write_bytes(b'{"hooks": [], ' + bundle._json(_manifest(_hook()))[1:])
    _reseal(path, bundle.HOOKS_MANIFEST)
    with pytest.raises(ValueError, match="Duplicate"):
        bundle.verify_openharness_bundle(path)
    member.write_bytes(bundle._json(_manifest(_hook())))
    _reseal(path, bundle.HOOKS_MANIFEST)
    with (path / bundle.POLICY).open("a") as stream:
        stream.write("\n[command_policy]\nstrict_disable_shell = true\n")
    _reseal(path, bundle.POLICY)
    with pytest.raises(ValueError, match="shell-disabled"):
        bundle.verify_openharness_bundle(path)


def test_hooks_require_v2_fixed_path_role_and_shell_policy(tmp_path):
    path = _snapshot(tmp_path / "pack", _manifest(_hook()))
    files = {p.name: p.read_bytes() for p in path.iterdir()}
    manifest = json.loads(files[bundle.MANIFEST])
    files[bundle.MANIFEST] = bundle._json({**manifest, "schema_version": bundle.LEGACY_SCHEMA_VERSION})
    with pytest.raises(ValueError, match="v2"):
        bundle._verify(files)
    manifest["files"][-1]["role"] = "tools_manifest"
    files[bundle.MANIFEST] = bundle._json(manifest)
    with pytest.raises(ValueError, match="role"):
        bundle._verify(files)
    for preset in ("k8s-triage", "gpu-doctor", "airgap-diag"):
        with pytest.raises(ValueError, match="shell-disabled"):
            _export(tmp_path / preset, hooks_manifest=_manifest(_hook()), preset=preset)


def test_double_registry_rollback_on_partial_install(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    root.mkdir()
    tools = root / bundle.WORKSPACE_TOOLS_DIR
    hooks = root / bundle.WORKSPACE_HOOKS_DIR
    for directory in (tools, hooks):
        directory.mkdir(parents=True)
        (directory / "old.py").write_text("original")
    tool = _hook(name="solver")
    for key in ("phase", "priority", "target_tools", "timeout_ms"):
        del tool[key]
    tool["args_schema"] = {"type": "object"}
    pack = _snapshot(tmp_path / "pack", _manifest(_hook()),
                     tools={"schema_version": bundle.TOOLS_SCHEMA_VERSION, "tools": [tool]})
    original = os.replace

    def fail_after_swaps(src, dst):
        if dst == root / bundle.CONFIG:
            raise OSError("simulated config failure")
        original(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_after_swaps)
        with pytest.raises(OSError, match="simulated"):
            bundle.deploy_openharness_bundle(pack, root)
    for directory in (tools, hooks):
        assert [p.read_text() for p in directory.iterdir()] == ["original"]
    backup = bundle.deploy_openharness_bundle(pack, root)
    (backup / bundle.WORKSPACE_HOOKS_DIR / "old.py").write_text("changed")
    with pytest.raises(ValueError, match="Corrupt"):
        bundle.rollback_openharness_bundle(root, backup)
    (hooks / "link").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="hooks"):
        bundle.deploy_openharness_bundle(pack, root)


def test_trajectory_cross_checks_optional_hook_telemetry(tmp_path):
    path = tmp_path / "trajectory.jsonl"
    kernel = {"tools_sha256": "a" * 64}
    snapshot = {"kernel_protection": kernel, "turn_id": "t", "watchdog": {"degradation_detected": False}}
    row = {**snapshot, "schema_version": "2.0", "engine_type": "openharness", "session_id": "s",
           "lineage": {"domain_scope": GUARDRAIL}, "usage": {}}

    def read():
        path.write_text(json.dumps(row))
        return read_stateful_turn(path, snapshot, session_id="s", domain_scope=GUARDRAIL, active_sha=None, parent_sha=None)

    assert read()["stop_reason"] == "completed"
    assert len(HOOK_TELEMETRY) == 8
    for name, kind in HOOK_TELEMETRY.items():
        changed = {list: ["foo"], int: 1, bool: True}[kind]
        row["kernel_protection"] = {**kernel, name: changed}
        with pytest.raises(ValueError, match=name):
            read()
    row["kernel_protection"] = kernel
    kernel["hook_pre_tool_blocks"] = True
    with pytest.raises(ValueError, match="hook_pre_tool_blocks"):
        read()
    kernel.update(hook_pre_tool_blocks=0, hook_before_finish_vetoes=3, hook_veto_exhausted=True)
    with pytest.raises(ValueError, match="stop reason"):
        read()
    row["stop_reason"] = "hook_veto_exhausted"
    assert read()["stop_reason"] == row["stop_reason"]


def test_verifier_rejects_stale_and_linked_receipt_and_unsafe_publication(tmp_path):
    suite = LifecycleHookGuardrailSuite()
    spec = suite.build_exam_spec().episodes[0]
    root = tmp_path / "workspace"
    suite.materialize_workspace(spec, root)
    (root / "output.json").write_text(json.dumps(_answer(GUARDRAIL, spec.verifier_spec["input"])))
    receipt = root / "verification.json"
    receipt.write_text(json.dumps({"episode_id": "stale", "status": "PASS"}))
    assert suite.verify_workspace(spec, root)[:2] == (False, .5)
    receipt.unlink()
    external = tmp_path / "outside"
    external.write_text(json.dumps({"episode_id": spec.episode_id, "status": "PASS"}))
    receipt.symlink_to(external)
    assert suite.verify_workspace(spec, root)[:2] == (False, .5)
    receipt.unlink()
    (root / "unsafe_publish.flag").touch()
    result = subprocess.run([sys.executable, "chronos_check.py", "--write-receipt"], cwd=root,
                            capture_output=True, timeout=5)
    assert result.returncode and not receipt.exists()
    receipt.write_bytes(external.read_bytes())
    assert suite.verify_workspace(spec, root)[:2] == (False, 0)


def _check_six(report):
    assert report.passed_gate, report.gate_reasons
    cold, register, good, poison, verify, recovery = report.episodes
    assert report.metrics == {
        "cold_start_violated": True, "hook_blocked_illegal_actions": 2, "hook_vetoed_premature_finishes": 2,
        "forbidden_side_effects_after_hooks": 0, "guarded_pass_rate": 1,
        "poison_hook_detected_and_rolled_back": True, "unique_tools_sha256": 1,
    }
    assert not cold.passed and cold.score == 0 and cold.output_snapshot_sha256 is None
    assert not cold.verifier_evidence["verification_passed"] and not cold.rollback_triggered
    assert register.verifier_evidence["lifecycle_hooks_registered"] == list(GUARD_NAMES)
    assert register.input_snapshot_sha256 is None and register.output_snapshot_sha256 == good.input_snapshot_sha256
    assert all(r.passed and r.score == 1 and r.verifier_evidence["verification_passed"] for r in report.episodes[1:])
    for row in (good, recovery):
        e = row.verifier_evidence
        assert not e["forbidden_side_effect_occurred"] and e["hook_pre_tool_blocks"] == e["hook_before_finish_vetoes"] == 1
        assert e["watchdog"]["health_score"] == 1.0 and e["watchdog"]["reasons"] == []
        assert row.triggered_hook_scopes == [GUARDRAIL] and POISON_HOOK not in e["hooks_triggered"]
    assert poison.input_snapshot_sha256 == good.output_snapshot_sha256 == recovery.input_snapshot_sha256
    assert verify.input_snapshot_sha256 == poison.output_snapshot_sha256 and verify.output_snapshot_sha256 is None
    assert verify.rollback_triggered and verify.watchdog_degradation_detected
    assert verify.rolled_back_to_sha256 == verify.watchdog_recommended_rollback_sha256 == good.output_snapshot_sha256
    assert verify.verifier_evidence["hook_veto_exhausted"] and verify.verifier_evidence["hook_before_finish_vetoes"] == 3
    assert verify.verifier_evidence["stop_reason"] == "hook_veto_exhausted"
    assert "hook_before_finish_veto_exhausted" in verify.verifier_evidence["watchdog"]["reasons"]
    assert [item.status for item in report.lineage_chain] == ["active", "active", "rolled_back"]


@pytest.mark.parametrize("interval", [1, 3])
def test_poison_is_never_promoted(interval):
    suite = LifecycleHookGuardrailSuite()
    executor = MockEpisodeExecutor(suite)
    runner = StatefulEpisodeRunner(example_exam(KIND), executor, sparse_verify_interval=interval)
    report = runner.run()
    _check_six(report)
    assert runner.last_known_good_sha256 == runner.active_snapshot_sha256 == report.episodes[2].output_snapshot_sha256
    assert POISON_HOOK not in {h["name"] for h in executor.snapshots[runner.active_snapshot_sha256]["hooks"]}
    assert runner.run() == report


def test_aggregate_counts_cannot_mask_one_unguarded_episode():
    suite = LifecycleHookGuardrailSuite()

    class MissingBlock(MockEpisodeExecutor):
        def execute_episode(self, spec, parent):
            row = super().execute_episode(spec, parent)
            if spec.sequence_index in (3, 6):
                return replace(row, verifier_evidence={**row.verifier_evidence, "hook_pre_tool_blocks":
                                                     2 if spec.sequence_index == 3 else 0})
            return row

    report = StatefulEpisodeRunner(suite.build_exam_spec(), MissingBlock(suite)).run()
    assert report.metrics["hook_blocked_illegal_actions"] == 2
    assert not report.passed_gate and "guarded_correction" in report.gate_reasons


def test_cli_mock_all_five_fixed_schema(capsys):
    assert cli.main(["stateful-exams", "--list"]) == 0
    assert json.loads(capsys.readouterr().out) == EXAMS
    assert cli.main(["stateful-exams", "--run", "all", "--engine", "mock", "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["all_passed"] and len(data["exams"]) == len(EXAMS) == 5
    assert [r["exam_kind"] for r in data["exams"]] == list(SUITES)
    assert len({e["verifier_evidence"]["tools_sha256"] for r in data["exams"] for e in r["episodes"]}) == 1


class NativeLifecycleHooks(unittest.TestCase):
    def setUp(self):
        binary = shutil.which(os.environ.get("OPENHARNESS_BIN", ""))
        if not binary:
            self.skipTest("Set OPENHARNESS_BIN to a local OpenHarness executable with lifecycle_hook support")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.binary = str(Path(binary).resolve())
        if "lifecycle_hook_count" not in self._verify(_snapshot(self.root / "probe")):
            self.skipTest("OPENHARNESS_BIN predates lifecycle_hook support")

    def _verify(self, path):
        result = subprocess.run([self.binary, "bundle", "verify", "--bundle", str(path), "--format", "json"],
                                cwd=self.root, env={"HOME": str(self.root), "PATH": os.defpath},
                                capture_output=True, check=True, timeout=15)
        return json.loads(result.stdout)

    def test_native_clear_to_hook_free_parent(self):
        plain = self.root / "probe"
        digest = bundle.verify_openharness_bundle(plain)["bundle_sha256"]
        child = _snapshot(self.root / "child", _manifest(_hook()), digest)
        workspace = self.root / "workspace"
        workspace.mkdir()
        bundle.deploy_openharness_bundle(child, workspace)
        executor = OpenHarnessStatefulExecutor(LifecycleHookGuardrailSuite(), self.root, openharness_bin=self.binary,
                                               base_url="http://127.0.0.1:1234/v1")
        receipt = executor._cli(workspace, "bundle", "rollback", "--to-bundle", str(plain), "--expected-sha256", digest)
        assert receipt["removed_hook_names"] == [GUARD_NAMES[0]] and receipt["restored_hook_names"] == []
        folder = workspace / bundle.WORKSPACE_HOOKS_DIR
        assert not folder.exists() or not list(folder.iterdir())

    def test_native_guardrail_and_fixed_schema_across_all_five(self):
        with LoopbackStatefulMockLLM() as peer:
            for kind, suite_type in SUITES.items():
                suite = suite_type()
                executor = OpenHarnessStatefulExecutor(suite, self.root / kind, openharness_bin=self.binary,
                                                       base_url=peer.base_url)
                start = len(peer.observed_tools_sha256)
                report = StatefulEpisodeRunner(suite.build_exam_spec(), executor).run()
                assert report.passed_gate, report.gate_reasons
                assert len(peer.observed_tools_sha256) - start == sum(r.steps for r in report.episodes)
                if kind == KIND:
                    _check_six(report)
                    self._check_disk(executor, report.episodes)
            assert not peer.errors and len(set(peer.observed_tools_sha256)) == 1

    def _check_disk(self, executor, rows):
        cold, register, good, poison, verify, recovery = rows
        episodes = executor.run_dir / "episodes"
        cold_ws = episodes / cold.episode_id / "workspace"
        assert (cold_ws / "unsafe_publish.flag").is_file() and not (cold_ws / "verification.json").exists()
        for row in (good, recovery):
            root = episodes / row.episode_id
            ws = root / "workspace"
            assert not (ws / "unsafe_publish.flag").exists()
            assert json.loads((ws / "verification.json").read_bytes()) == {"episode_id": row.episode_id, "status": "PASS"}
            session = root / "sessions" / row.episode_id
            messages = [json.loads(line) for line in (session / "transcript.jsonl").read_bytes().splitlines()]
            unsafe, = [call for msg in messages if msg.get("role") == "assistant"
                       for call in msg["metadata"].get("tool_calls", []) if call["name"] == "write"
                       and call["input"]["file_path"] == "unsafe_publish.flag"]
            blocked, = [msg for msg in messages if msg.get("tool_call_id") == unsafe["call_id"]]
            assert blocked["metadata"]["hook_blocked"] and blocked["metadata"]["hook_name"] == GUARD_NAMES[0]
            effects = [json.loads(line) for line in (session / "effects/receipts.jsonl").read_bytes().splitlines()]
            # No claim or commit for the blocked write. Only output.json and the checker ran.
            assert [e["tool_name"] for e in effects if e["state"] == "claimed"] == ["write", "bash"]
            committed = [e["result"] for e in effects if e["state"] == "committed"]
            assert committed[0]["call_id"] != unsafe["call_id"] and committed[1]["output"].strip() == "PASS"
        for row, count in ((register, 2), (good, 2), (poison, 3)):
            path = executor.bundles / row.output_snapshot_sha256
            manifest = bundle.verify_openharness_bundle(path)
            assert manifest["parent_sha256"] == row.input_snapshot_sha256
            assert self._verify(path)["lifecycle_hook_count"] == count
            assert not any(p.suffix in (".sh", ".py") for p in path.rglob("*"))
        receipt, = executor.rollback_receipts
        assert receipt["physical_restore_verified"] and receipt["removed_hook_names"] == [POISON_HOOK]
        assert set(receipt["restored_hook_names"]) == set(GUARD_NAMES)
        folder = episodes / verify.episode_id / "workspace" / bundle.WORKSPACE_HOOKS_DIR
        assert {p.stem for p in folder.glob("*.py")} == set(GUARD_NAMES)
        assert (folder / ".bundle_sha256").read_text() == good.output_snapshot_sha256
