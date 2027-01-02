"""OH-4 evidence through AE-3 attribution to the unchanged AE-2 gate."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from agent_eval.adapters.openharness import trajectory_from_turn
from agent_eval.attribution import (
    ERROR_CLASSES,
    FailureAttribution,
    apply_attribution_to_trial_record,
    attribute_trial,
)
from agent_eval.trajectory import read_stateful_turn
from agent_eval.verdict import TrialRecord, evaluate_verdict

FIXTURES = Path(__file__).parent / "fixtures" / "oh4_trajectories"
FAILED = TrialRecord(
    task_id="add", split="holdout", arm="candidate", solved=False, f2p_passed=0, f2p_total=1,
    p2p_passed=1, p2p_failed=0, p2p_ungradable=0, tokens=100, duration=1,
)


def native(case):
    return json.loads((FIXTURES / f"{case}.jsonl").read_text())


def summary(counts):
    return {"kernel_protection": {"tool_error_classes": counts}}


@pytest.mark.parametrize("case,counts", [
    ("environment", {"env.missing_dependency": 1}),
    ("harness", {"guard.policy_block": 1, "usage.path_not_found": 1}),
    ("model", {"env.timeout": 1}),
    ("unknown", {"unknown": 1}),
])
def test_native_oh4_and_gate_mapping(case, counts):
    row = native(case)
    assert row["engine_type"] == "openharness" and row["schema_version"] == "2.0"
    assert row["kernel_protection"]["tool_error_classes"] == counts
    # The same calls appear twice. Either source, or both, should give the same answer.
    for omit in (None, "tool_results", "kernel_protection"):
        trace = {key: value for key, value in row.items() if key != omit}
        cause = attribute_trial(FAILED, trace)
        assert (cause.category, cause.confidence, cause.error_class_counts) == (case, "high", counts)
        assert cause.reasons and cause.env_failure == (case == "environment")
        assert FailureAttribution(**json.loads(json.dumps(cause.to_dict()))) == cause
        expected = replace(FAILED, env_failure=cause.env_failure)
        assert apply_attribution_to_trial_record(FAILED, cause) == expected
        assert apply_attribution_to_trial_record(FAILED, trace) == expected
    assert not FAILED.env_failure


def test_solved_has_no_attribution_even_with_stale_adapter_exclusion():
    record = replace(FAILED, solved=True, f2p_passed=1, env_failure=True)
    cause = attribute_trial(record, native("environment"))
    assert cause == FailureAttribution(None, None, {}, [])
    assert apply_attribution_to_trial_record(record, native("environment")).gradable
    assert record.env_failure


@pytest.mark.parametrize("version", ["2.0", "2.1"])
def test_native_reader_preserves_evidence_and_version(tmp_path, version):
    turn = native("environment")
    turn["schema_version"] = version
    if version == "2.1":
        turn["kernel_protection"]["harness_config_summary"] = {"preset": "sandbox"}
    path = tmp_path / "trajectory.jsonl"
    path.write_text(json.dumps(turn) + "\n")
    row = read_stateful_turn(path, turn, session_id=turn["session_id"], active_sha=None,
                             parent_sha=None, domain_scope=turn["lineage"]["domain_scope"])
    assert row["schema_version"] == version
    assert attribute_trial(FAILED, row).category == "environment"


def test_short_timeout_then_wrong_patch_is_still_a_gradable_regression():
    trace = native("model")
    assert [r["name"] for r in trace["tool_results"]] == ["bash", "read", "edit", "read"]
    record = replace(FAILED, env_failure=True, f2p_passed=1, p2p_passed=0, p2p_failed=1)
    candidate = apply_attribution_to_trial_record(record, trace)
    baseline = replace(FAILED, arm="baseline", solved=True, f2p_passed=1)
    verdict = evaluate_verdict([baseline, candidate])
    assert candidate.gradable and verdict.decision == "REJECT"
    assert verdict.metrics["new_p2p_failures"] == [{"split": "holdout", "task_id": "add", "tests": []}]


def test_projected_ae_adapter_preserves_order_and_counters():
    row = native("model")
    messages = [
        {"role": "tool", "tool_call_id": r["call_id"], "name": r["name"], "metadata": r}
        for r in row["tool_results"]
    ]
    trace = trajectory_from_turn(
        {**row, "status": "completed"}, {"messages": messages}, tool_events={}, snapshot={},
        task_id="add", profile="G1", trace_id="trace", trial_id=None, duration_s=1,
    )
    assert "kernel_protection" not in trace
    assert trace["metadata"]["openharness_kernel"]["tool_error_classes"] == {"env.timeout": 1}
    cause = attribute_trial({"resolved": False, "trajectory": trace})
    assert (cause.category, cause.confidence, cause.error_class_counts) == ("model", "high", {"env.timeout": 1})


def test_oh4_vocabulary_and_partial_counters_across_turns():
    assert set(ERROR_CLASSES) == {
        "env.timeout", "env.network", "env.missing_dependency", "env.sandbox_denied",
        "usage.invalid_args", "usage.path_not_found", "guard.policy_block", "guard.hook_veto", "unknown",
    }
    first = {
        **summary({"guard.hook_veto": 2, "env.network": 1}),
        "tool_results": [{"error_class": "env.network"}, {"error_class": "usage.invalid_args"}],
    }
    second = {"steps": [
        {"kind": "tool_call", "metadata": {"tool_result": {"error_class": "usage.invalid_args"}}},
        {"kind": "tool_call", "error_class": "guard.hook_veto"},
    ]}
    cause = attribute_trial(FAILED, iter([first, second]))
    assert cause == attribute_trial(FAILED, {"turns": [first, second]})
    assert cause.error_class_counts == {"env.network": 1, "guard.hook_veto": 3, "usage.invalid_args": 2}
    assert cause.category == "harness"


@pytest.mark.parametrize("cls", ["env.timeout", "env.network", "env.missing_dependency", "env.sandbox_denied"])
def test_unrecovered_environment_and_recovery_across_turns(cls):
    tool_result = {"call_id": "a", "error": "failed", "error_class": cls}
    assert attribute_trial(FAILED, tool_result).env_failure
    follow_up = {"tool_results": [{"call_id": "b", "name": "edit"}]}
    assert attribute_trial(FAILED, [tool_result, follow_up]).category == "model"
    assert attribute_trial(FAILED, [follow_up, tool_result]).env_failure


@pytest.mark.parametrize("cls", ["guard.policy_block", "guard.hook_veto", "usage.path_not_found", "usage.invalid_args"])
def test_inclusive_configurable_friction_threshold(cls):
    once = {**summary({cls: 1}), "tool_results": [{"error_class": cls}]}
    assert attribute_trial(FAILED, once).category == "model"
    assert attribute_trial(FAILED, [once, once]).category == "harness"
    assert attribute_trial(FAILED, [once, once], harness_threshold=3).category == "model"
    assert attribute_trial(FAILED, once, harness_threshold=1).category == "harness"


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_threshold(value):
    with pytest.raises(ValueError, match="harness_threshold"):
        attribute_trial(FAILED, native("harness"), harness_threshold=value)


def test_strict_majority_includes_unknown_and_terminal_cause_breaks_tie():
    counts = {"env.network": 1, "env.timeout": 1, "usage.invalid_args": 2}
    assert attribute_trial(FAILED, summary(counts)).category == "harness"
    counts["env.timeout"] += 1
    assert attribute_trial(FAILED, summary(counts)).category == "environment"
    counts["unknown"] = 1
    assert attribute_trial(FAILED, summary(counts)).category == "harness"
    assert attribute_trial(FAILED, {**summary(counts), "stop_reason": "timed_out"}).env_failure
    veto = {**summary({"guard.hook_veto": 1}), "stop_reason": "hook_veto_exhausted"}
    assert attribute_trial(FAILED, veto).category == "harness"


def test_terminal_timeout_must_match_the_final_turn():
    timed = summary({"env.timeout": 1})
    trace = [timed, {"stop_reason": "completed", "tool_results": [{"name": "edit"}]}]
    cause = attribute_trial({"solved": False, "timed_out": True}, trace)
    assert (cause.category, cause.confidence) == ("model", "high")


def test_raw_tool_results_include_recovery_and_ignore_tool_diagnostics():
    trace = [
        {"call_id": "a", "error": "late", "error_class": "env.timeout"},
        {"call_id": "b", "output": "container exited with code 137", "error": None},
    ]
    assert attribute_trial(FAILED, trace).category == "model"


@pytest.mark.parametrize("bad", [None, False, True, -1, 0, "2", 1.5, [], {}])
def test_malformed_or_off_contract_fields_cannot_exclude_tasks(bad):
    trace = {
        **summary({"env.network": bad, "env.fake": 2}),
        "tool_results": [None, {}, {"error_class": []}, {"error_class": "env.fake"}],
        "steps": 2,
    }
    cause = attribute_trial(FAILED, trace)
    assert (cause.category, cause.confidence, cause.error_class_counts) == ("unknown", "low", {})


@pytest.mark.parametrize("raw", [
    {"timed_out": True}, {"env_failure": True}, {"failure": "infra"}, {"outcome": "infra_failed"},
    {"failure_type": "provider_unavailable"}, {"termination_reason": "timeout"},
    {"meta": {"attempts": [{"exit_code": 124}]}}, {"process": {"exit_code": -9}},
    {"trajectory": {"metadata": {"openharness_kernel": {"status": "timed_out"}}}},
    {"errors": ["Container exited with code 137"]}, {"error": {"message": "Process exited unexpectedly"}},
])
def test_legacy_adapter_infrastructure_is_low_confidence(raw):
    cause = attribute_trial({"solved": False, **raw})
    assert (cause.category, cause.confidence, cause.error_class_counts) == ("environment", "low", {})
    assert apply_attribution_to_trial_record(FAILED, cause).env_failure


def test_legacy_oh4_projection_without_classes_and_incomplete_trajectories():
    trace = native("model")
    del trace["kernel_protection"]["tool_error_classes"]
    for call in trace["tool_results"]:
        call.pop("error_class", None)
    cause = attribute_trial(FAILED, trace)
    assert (cause.category, cause.confidence) == ("model", "low")
    for trace in (None, {}, [], {"steps": [None, {}]}, {"kernel_protection": {"tool_error_classes": {}}}):
        cause = attribute_trial(FAILED, trace)
        assert (cause.category, cause.confidence) == ("unknown", "low")
    blocked = attribute_trial(FAILED, {"kernel_protection": {"policy_blocked_commands": 2}})
    assert (blocked.category, blocked.confidence) == ("harness", "low")


def test_unclassified_normal_execution_does_not_exclude_a_failed_test():
    trace = {"stop_reason": "completed", "usage": {"output_tokens": 60}}
    cause = attribute_trial({"resolved": False, "verdict": {"exit_code": 1}}, trace)
    assert (cause.category, cause.confidence) == ("model", "low")
    assert apply_attribution_to_trial_record(FAILED, cause).gradable


@pytest.mark.parametrize("raw", [{}, {"solved": "false"}, {"resolved": 1}])
def test_requires_a_boolean_result(raw):
    with pytest.raises(ValueError, match="boolean"):
        attribute_trial(raw, native("environment"))


def test_diagnostics_do_not_override_classes_or_scan_generated_content():
    raw = {"solved": False, "error": "Connection refused", "env_failure": True}
    assert attribute_trial(raw, native("harness")).category == "harness"
    raw = {"solved": False, "model_patch": "timeout", "attempts_meta": [{"timed_out": True}, {"exit_code": 0}]}
    trace = {"steps": [{"kind": "tool_call", "is_error": False, "output": "process exited unexpectedly"}]}
    assert attribute_trial(raw, trace).category == "model"


@pytest.mark.parametrize("excluded,decision", [(1, "SHIP"), (2, "INCONCLUSIVE")])
def test_real_environment_failures_exclude_paired_work_before_quality_gate(excluded, decision):
    rows = []
    for i in range(10):
        invalid = i < excluded
        baseline = replace(FAILED, task_id=str(i), arm="baseline", solved=True, f2p_passed=1)
        candidate = replace(
            FAILED, task_id=str(i), solved=not invalid, f2p_passed=int(not invalid),
            tokens=1_000_000 if invalid else 80, p2p_failed=int(invalid),
        )
        rows.extend([baseline, apply_attribution_to_trial_record(candidate, native("environment"))])
    verdict = evaluate_verdict(rows)
    assert verdict.decision == decision
    metrics = verdict.metrics
    assert metrics["env_or_ungradable_rate"] == excluded / 10
    assert metrics["excluded_tasks"] == [f"holdout/{i}" for i in range(excluded)]
    assert metrics["new_p2p_failures"] == []
    for arm, tokens in (("baseline", 100), ("candidate", 80)):
        stats = metrics[arm]
        assert stats["trial_count"] == stats["solved_count"] == 10 - excluded
        assert stats["pass_rate"] == 1 and stats["total_cost"] == (10 - excluded) * tokens
    if excluded > 1:
        assert "2/10" in verdict.reasons[0]
