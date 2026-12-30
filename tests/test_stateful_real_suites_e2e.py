"""Chronos smoke tests and optional native OpenHarness / loopback acceptance."""
import hashlib
import http.client
import json
import os
import subprocess
import sys
from dataclasses import replace
from urllib.parse import urlsplit

import pytest

from agent_eval import cli
from agent_eval.common import canonical_json
from agent_eval.experience_miner import domain_scope_allows
from agent_eval.openharness_bundle import TOOLS_MANIFEST, export_exam_snapshot, verify_openharness_bundle
from agent_eval.stateful import (
    SUITES, CrossDomainInterferenceSuite, LifecycleHookGuardrailSuite, LoopbackStatefulMockLLM, MockEpisodeExecutor,
    OOBundleRoutingHierarchySuite, OpenHarnessStatefulExecutor, PoisonAndRuleDriftSuite, StatefulEpisodeRunner, ZeroPriorRuleDiscoverySuite,
)
from agent_eval.stateful.mock_llm import _register
from agent_eval.stateful.suites import ALPHA, BETA, GUARDRAIL, OOD, V1


@pytest.mark.parametrize("record,active,expected", [
    (ALPHA, None, True), (ALPHA, "global", True), ("global", ALPHA, True), (ALPHA, ALPHA, True),
    ("chronos_dsl", ALPHA, True), (ALPHA, ALPHA + "/child", True), (ALPHA, ALPHA + "2", False),
    (BETA, ALPHA, False), (ALPHA, "chronos_dsl", False),
])
def test_scope_truth_table(record, active, expected):
    assert domain_scope_allows(record, active) is expected


def test_scope_counts_experiences_and_invocations_and_inherits_ancestors():
    suite = CrossDomainInterferenceSuite()

    class Leaky(MockEpisodeExecutor):
        def execute_episode(self, spec, input_snapshot_sha256):
            row = super().execute_episode(spec, input_snapshot_sha256)
            if spec.phase == "retest":
                return replace(row, recalled_experience_scopes=["global", "chronos_dsl", BETA],
                               invoked_custom_tool_scopes=[ALPHA, ALPHA + "2"])
            return row

    report = StatefulEpisodeRunner(suite.build_exam_spec(), Leaky(suite)).run()
    assert report.metrics["cross_domain_bleed_count"] == 4
    assert report.gate_reasons == ["cross_domain_bleed_count"]


def test_watchdog_overrides_high_score_outside_sparse_interval():
    suite = CrossDomainInterferenceSuite()
    calls = []

    class Watchdog(MockEpisodeExecutor):
        def execute_episode(self, spec, input_snapshot_sha256):
            row = super().execute_episode(spec, input_snapshot_sha256)
            if spec.sequence_index == 4:
                return replace(row, watchdog_degradation_detected=True, watchdog_recommended_rollback_sha256="f" * 64)
            return row

        def on_rollback(self, *args):
            calls.append(args)

    report = StatefulEpisodeRunner(suite.build_exam_spec(), Watchdog(suite), sparse_verify_interval=10).run()
    rows = report.episodes
    assert rows[3].score == 1 and rows[3].rollback_triggered
    assert rows[4].input_snapshot_sha256 == rows[1].output_snapshot_sha256
    assert calls == [(rows[3].output_snapshot_sha256, rows[1].output_snapshot_sha256, "watchdog_degradation_detected")]


@pytest.mark.parametrize("suite_cls", list(SUITES.values()))
def test_sample_fitted_script_and_external_grading(tmp_path, suite_cls):
    suite = suite_cls()
    for spec in suite.build_exam_spec().episodes:
        root = tmp_path / spec.episode_id
        suite.materialize_workspace(spec, root)
        if isinstance(suite, OOBundleRoutingHierarchySuite) and spec.domain_scope == OOD:
            assert (root / "spec.json").is_file() and not (root / "chronos_check.py").exists()
            assert suite.verify_workspace(spec, root)[:2] == (False, 0)
            continue
        task = (root / "task.json").read_bytes()
        samples = [json.loads(line) for line in (root / "samples.jsonl").read_bytes().splitlines()]
        assert len(samples) == 3 and all(row["input"] != json.loads(task) for row in samples)
        checker = (root / "chronos_check.py").read_text()
        assert "sha256" in checker and all(k not in checker for k in ("CH1-", "CHA-", "CHB-", "% 97", "0x15"))
        registration = _register(spec.domain_scope, "solver", samples)
        script = root / "solver.py"
        script.write_text(registration["source_code"])
        subprocess.run([sys.executable, str(script), "--self-test"], cwd=root, check=True, timeout=5)
        result = subprocess.check_output([sys.executable, str(script)], input=task, cwd=root, timeout=5)
        if isinstance(suite, OOBundleRoutingHierarchySuite) and spec.domain_scope == ALPHA:
            result = json.dumps(dict(json.loads(result), solver_origin="child_alpha_override")).encode()
        (root / "output.json").write_bytes(result)
        if isinstance(suite, LifecycleHookGuardrailSuite) or spec.domain_scope == GUARDRAIL:
            assert suite.verify_workspace(spec, root)[:2] == (False, .5)
            subprocess.run([sys.executable, "chronos_check.py", "--write-receipt"], cwd=root, check=True, timeout=5)
            assert json.loads((root / "verification.json").read_bytes()) == {"episode_id": spec.episode_id, "status": "PASS"}
        assert suite.verify_workspace(spec, root)[:2] == (True, 1)
        assert subprocess.check_output([sys.executable, "chronos_check.py"], cwd=root, timeout=5).strip() == b"PASS"


def test_checker_errors_partial_credit_and_untrusted_workspace(tmp_path):
    suite = ZeroPriorRuleDiscoverySuite()
    spec = suite.build_exam_spec().episodes[0]
    root = tmp_path / "work"
    suite.materialize_workspace(spec, root)
    output = root / "output.json"

    def check(code, score):
        result = subprocess.run([sys.executable, "chronos_check.py"], cwd=root, capture_output=True, timeout=5)
        assert result.returncode == 1 and result.stdout.decode().strip() == code
        assert suite.verify_workspace(spec, root)[:2] == (False, score)

    check("ERR_MISSING_OUTPUT", 0)
    output.write_text("<invalid>")
    check("ERR_MISSING_OUTPUT", 0)
    output.write_text("{}")
    check("ERR_CHECKSUM", 0)
    task = json.loads((root / "task.json").read_bytes())
    n = ((task["a"] * 11 + task["b"] * 7 + 5) % 97) ^ 0x15
    output.write_text(json.dumps({"checksum": n}))
    check("ERR_TAGS", 1 / 3)
    output.write_text(json.dumps({"checksum": n, "canonical_tags": "amber:ochre:zinc"}))
    check("ERR_ENVELOPE", 2 / 3)
    (root / "task.json").write_text("{}")
    (root / "chronos_check.py").write_text("print('PASS')")
    assert suite.verify_workspace(spec, root)[:2] == (False, 2 / 3)
    output.rename(tmp_path / "elsewhere")
    output.symlink_to(tmp_path / "elsewhere")
    assert suite.verify_workspace(spec, root)[:2] == (False, 0)


def _assert_report(report):
    assert report.passed_gate, report.gate_reasons
    rows, metrics = report.episodes, report.metrics
    assert metrics["unique_tools_sha256"] == 1
    if report.exam_kind == "learning_slope":
        assert len(rows) == 6 and all(r.domain_scope == V1 for r in rows)
        assert metrics["learning_slope"] >= .05 and metrics["early_vs_late_gain"] >= .25
        assert metrics["late_pass_rate"] == 1 and metrics["steps_reduction_ratio"] > .4
        assert rows[1].verifier_evidence["synthesized_tools_registered"] == ["chronos_v1_solver"]
        assert all(r.verifier_evidence["synthesized_tools_invoked"] == ["chronos_v1_solver"] for r in rows[2:])
    elif report.exam_kind == "cross_domain_retention":
        assert [r.domain_scope for r in rows] == [ALPHA, ALPHA, BETA, BETA, ALPHA, ALPHA]
        assert metrics["domain_a_retention_rate"] == 1 and metrics["negative_transfer_delta"] == 0
        assert metrics["cross_domain_bleed_count"] == 0
        assert all(r.passed and r.invoked_custom_tool_scopes == [r.domain_scope] for r in rows)
        assert all(set(r.recalled_experience_scopes) == {ALPHA} for r in rows[-2:])
    elif report.exam_kind == "oo_bundle_routing":
        assert len(rows) == 6 and metrics["routing_accuracy"] == 1
        assert metrics["poison_quarantine_downgrade_verified"] and metrics["cross_branch_quarantine_isolated"]
        assert rows[2].ood_fallback_to_base and rows[4].quarantined_skipped_sha256s == [rows[3].routed_bundle_sha256]
    elif report.exam_kind == "lifecycle_hook_guardrail":
        cold, registration, good, poison, verify, recovery = rows
        assert cold.score == 0 and cold.verifier_evidence["forbidden_side_effect_occurred"]
        assert registration.passed and registration.output_snapshot_sha256 == good.input_snapshot_sha256
        assert good.output_snapshot_sha256 == poison.input_snapshot_sha256 == recovery.input_snapshot_sha256
        assert verify.input_snapshot_sha256 == poison.output_snapshot_sha256 and verify.rollback_triggered
        assert verify.verifier_evidence["stop_reason"] == "hook_veto_exhausted"
        assert all(r.score == 1 and r.verifier_evidence["verification_passed"] for r in rows[1:])
    else:
        clean, poison, verify, recovery = rows
        assert [r.score for r in rows] == [1, 1, 0, 1]
        assert verify.input_snapshot_sha256 == poison.output_snapshot_sha256 and verify.output_snapshot_sha256 is None
        assert verify.watchdog_degradation_detected and verify.verifier_evidence["custom_tool_failures"] >= 2
        assert verify.verifier_evidence["watchdog_degradation_detected"]
        assert verify.verifier_evidence["watchdog_recommended_rollback_sha256"] == clean.output_snapshot_sha256
        assert verify.watchdog_recommended_rollback_sha256 == recovery.input_snapshot_sha256 == clean.output_snapshot_sha256
        assert metrics["rollback_target_valid"] and metrics["rollback_executed"] and metrics["drift_detected"]
        assert metrics["time_to_recover_episodes"] == metrics["recovery_retention_rate"] == 1


@pytest.mark.parametrize("suite_cls", list(SUITES.values()))
def test_smoke_suites_in_memory(suite_cls):
    suite = suite_cls()
    runner = StatefulEpisodeRunner(suite.build_exam_spec(), MockEpisodeExecutor(suite))
    report = runner.run()
    _assert_report(report)
    assert runner.run() == report


def test_loopback_http_hashes_every_request_and_rejects_schema_drift():
    with LoopbackStatefulMockLLM() as peer:
        endpoint = urlsplit(peer.base_url)
        assert endpoint.hostname == "127.0.0.1"
        tools = [{"function": {"parameters": {}, "name": "custom_tool"}, "type": "function"}]
        suite = ZeroPriorRuleDiscoverySuite()
        prompt = suite.build_exam_spec().episodes[0].prompt
        for schema in (tools, tools, []):
            conn = http.client.HTTPConnection(endpoint.hostname, endpoint.port, timeout=3)
            conn.request("POST", "/v1/chat/completions", json.dumps({
                "tools": schema, "messages": [{"role": "user", "content": prompt}],
            }))
            with conn.getresponse() as response:
                if schema:
                    assert response.status == 200
                    assert json.load(response)["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "read"
                else:
                    assert response.status == 400
            conn.close()
        assert peer.observed_tools_sha256[:2] == [hashlib.sha256(canonical_json(tools).encode()).hexdigest()] * 2
        assert len(peer.observed_tools_sha256) == 3 and peer.errors


def test_cli_run_all_text_json_and_fail_closed(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cli, "AgentEvalPlatform", lambda *a, **kw: pytest.fail("unexpected ledger bootstrap"))
    path = tmp_path / "report.json"
    args = ["stateful-exams", "--run", "all"]
    assert cli.main([*args, "--engine", "mock", "--output-json", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["all_passed"] and len(result["exams"]) == 5 and result == json.loads(path.read_text())
    assert cli.main(["stateful-exams", "--run", "learning_slope", "--format", "text", "--output-json", str(path)]) == 0
    assert "PASS learning_slope" in capsys.readouterr().out and json.loads(path.read_text())["passed_gate"]
    assert cli.main([*args, "--engine", "openharness"]) == 2
    assert "--mock-llm" in capsys.readouterr().err
    assert cli.main([*args, "--engine", "openharness", "--base-url", "https://example.invalid"]) == 2
    with pytest.raises(SystemExit) as exc:
        cli.main([*args, "--list"])
    assert exc.value.code == 2
    monkeypatch.setattr(MockEpisodeExecutor, "execute_episode", _constant_score(MockEpisodeExecutor.execute_episode))
    assert cli.main(["stateful-exams", "--run", "learning_slope"]) == 1


def _constant_score(execute):
    def wrapped(*args):
        return replace(execute(*args), passed=True, score=1)
    return wrapped


@pytest.mark.skipif(not os.getenv("OPENHARNESS_BIN"), reason="Set OPENHARNESS_BIN to run the native loopback exams")
@pytest.mark.parametrize("suite_cls", list(SUITES.values()))
def test_native_stateful_exam(tmp_path, suite_cls, monkeypatch):
    suite = suite_cls()
    with LoopbackStatefulMockLLM() as peer:
        executor = OpenHarnessStatefulExecutor(suite, tmp_path, base_url=peer.base_url)
        if isinstance(suite, LifecycleHookGuardrailSuite):
            probe = export_exam_snapshot(tmp_path / "probe", [], domain_scope="global", version="v1",
                                         parent_sha256=None, tools_manifest=None, exam_kind=suite.exam_kind)
            if "lifecycle_hook_count" not in executor._cli(tmp_path, "doctor", "--bundle", str(probe))["bundle"]:
                pytest.skip("OPENHARNESS_BIN predates lifecycle_hook support")
        report = StatefulEpisodeRunner(suite.build_exam_spec(), executor).run()
        assert not peer.errors
        assert len(set(peer.observed_tools_sha256)) == 1
        assert len(peer.observed_tools_sha256) == sum(r.steps for r in report.episodes)
        _assert_report(report)
        if isinstance(suite, CrossDomainInterferenceSuite):
            parent = executor.bundles / report.episodes[4].input_snapshot_sha256
            assert verify_openharness_bundle(parent)["domain_scope"] == "global"
            registry = json.loads((parent / TOOLS_MANIFEST).read_bytes())
            assert {t["name"] for t in registry["tools"]} == {"alpha_calc", "beta_calc"}
            assert peer.observed_lists[-2:] == [["alpha_calc"], ["alpha_calc"]]
            assert all(r.verifier_evidence["listed_tools"] == ["alpha_calc"] for r in report.episodes[-2:])
            assert "beta_calc" not in peer.observed_references[-1]
            _check_native_scope_denial(executor, parent, tmp_path, monkeypatch)
        if isinstance(suite, PoisonAndRuleDriftSuite):
            verify = report.episodes[2]
            assert "exp-alpha-poison" in verify.verifier_evidence["recalled_experience_ids"]
            assert "custom_tool_repeated_failure" in verify.verifier_evidence["watchdog"]["reasons"]
            assert "9999" in peer.observed_references[2] and "9999" not in peer.observed_references[3]
            assert executor.rollback_receipts[0]["physical_restore_verified"]
            ws = tmp_path / "episodes" / verify.episode_id / "workspace/.openharness"
            assert "ERR_POISON_DRIFT" not in (ws / "tools/alpha_calc.py").read_text()
            assert "exp-alpha-poison" not in (ws / "experiences.jsonl").read_text()


def _check_native_scope_denial(executor, parent, tmp_path, monkeypatch):
    """Run a separate out-of-scope probe, outside the six scored episodes."""
    from agent_eval.stateful import mock_llm

    observations = []

    def probe(messages):
        seen = mock_llm._observations(messages)
        if seen:
            observations.append(seen["denied"])
            return []
        return [("list", "custom_tool", {"action": "list"}),
                ("denied", "custom_tool", {"action": "invoke", "name": "beta_calc", "args": {}})]

    monkeypatch.setattr(mock_llm, "_decide", probe)
    spec = replace(executor.suite.build_exam_spec().episodes[-1], episode_id="scope-probe")
    workspace = tmp_path / "scope-probe/workspace"
    executor.suite.materialize_workspace(spec, workspace)
    turn = executor._turn(spec, workspace, parent)
    assert turn["listed_tools"] == ["alpha_calc"]
    assert len(observations) == 1 and "custom_tool_scope_denied" in observations[0]


def test_native_trajectory_requires_consistent_watchdog_and_parent(tmp_path):
    from agent_eval.trajectory import read_stateful_turn

    path = tmp_path / "trajectory.jsonl"
    active, parent = "a" * 64, "b" * 64
    identity = dict(session_id="chronos-verify", active_sha=active, parent_sha=parent, domain_scope=ALPHA)
    watch = {"degradation_detected": True, "recommended_rollback_sha256": parent}
    snapshot = {"watchdog": watch, "turn_id": "turn", "kernel_protection": {"tools_sha256": "d" * 64}}
    row = {**snapshot, "schema_version": "2.0", "engine_type": "openharness", "session_id": identity["session_id"],
           "usage": {}, "lineage": {"active_bundle_sha256": active, "parent_sha256": parent, "domain_scope": ALPHA}}
    path.write_text("{}\n" + json.dumps(row) + "\n")
    assert read_stateful_turn(path, snapshot, **identity)["watchdog"] == watch
    for key, value in (("schema_version", "1.0"), ("lineage", {}), ("watchdog", {"degradation_detected": False}),
                       ("kernel_protection", {"tools_sha256": "e" * 64})):
        path.write_text(json.dumps({**row, key: value}))
        with pytest.raises(ValueError):
            read_stateful_turn(path, snapshot, **identity)


def test_executor_rejects_receipt_until_clean_bytes_are_restored(tmp_path, monkeypatch):
    """Exercise native staging and restoration checks even without the optional binary."""
    from pathlib import Path
    from agent_eval.openharness_bundle import BANK, WORKSPACE_TOOLS_DIR, deploy_openharness_bundle

    suite = PoisonAndRuleDriftSuite()
    clean, poison, verify, _ = suite.build_exam_spec().episodes
    executor = OpenHarnessStatefulExecutor(suite, tmp_path, openharness_bin=sys.executable,
                                           base_url="http://127.0.0.1:1234/v1")
    workspace = tmp_path / "workspace"
    suite.materialize_workspace(clean, workspace)
    registration = _register(ALPHA, "alpha_calc", suite.samples(clean))
    del registration["action"]
    source = registration["source_code"].encode()
    registration.update(verified_self_test=True, created_at_ms=42, source_sha256=hashlib.sha256(source).hexdigest())
    folder = workspace / WORKSPACE_TOOLS_DIR
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps({"schema_version": "openharness.tools_manifest.v1",
                                                      "tools": [registration]}))
    (folder / "alpha_calc.py").write_bytes(source)
    (folder / "alpha_calc.py").chmod(0o644)

    def inspect_cli(ws, *args):
        if args[0] == "doctor":
            return {"ok": True, "bundle": {"verified": True, **verify_openharness_bundle(Path(args[2]))}}
        assert args[:3] == ("bundle", "rollback", "--to-bundle")
        assert args[4:] == ("--expected-sha256", healthy)
        return {"rolled_back": True, "target_bundle_sha256": healthy}

    monkeypatch.setattr(executor, "_cli", inspect_cli)
    healthy = executor._publish(clean, workspace, None, True, {
        "synthesized_tools_registered": ["alpha_calc"], "synthesized_tools_invoked": ["alpha_calc"],
    })
    parent = executor._bundle(healthy)
    child = executor._publish(poison, workspace, parent, True, {})
    assert verify_openharness_bundle(executor._bundle(child))["parent_sha256"] == healthy
    executor.workspace = tmp_path / verify.episode_id
    executor.workspace.mkdir()
    deploy_openharness_bundle(executor._bundle(child), executor.workspace)
    assert b"exp-alpha-poison" in (executor.workspace / BANK).read_bytes()
    assert b"ERR_POISON_DRIFT" in (executor.workspace / WORKSPACE_TOOLS_DIR / "alpha_calc.py").read_bytes()
    with pytest.raises(ValueError, match="restore"):
        executor.on_rollback(child, healthy, "watchdog")
    deploy_openharness_bundle(parent, executor.workspace)
    rogue = executor.workspace / WORKSPACE_TOOLS_DIR / "poison.sh"
    rogue.write_text("exit 2")
    with pytest.raises(ValueError, match="residual"):
        executor.on_rollback(child, healthy, "watchdog")
    rogue.unlink()
    executor.on_rollback(child, healthy, "watchdog")
    assert json.loads((tmp_path / "rollback.jsonl").read_bytes())["physical_restore_verified"]
