"""All exam paths use local evidence and deterministic, content-addressed mock states."""
import hashlib
import json
from dataclasses import replace

import pytest

from agent_eval import cli
from agent_eval.stateful import (
    EXAMS,
    EpisodeOutcome,
    StatefulEpisodeRunner,
    example_exam,
)


class MockEpisodeExecutor:
    engine_type = "mock"

    def __init__(self, scores, *, scopes=(), drift=(), readonly=()):
        self.scores = scores
        self.scopes = scopes
        self.drift = drift
        self.readonly = readonly
        self.parents = []

    def execute_episode(self, spec, input_snapshot_sha256):
        i = spec.sequence_index
        self.parents.append(input_snapshot_sha256)
        score = self.scores[i - 1]
        state = [input_snapshot_sha256, spec.episode_id, spec.inject_poison_bundle]
        digest = hashlib.sha256(json.dumps(state).encode()).hexdigest()
        return EpisodeOutcome(
            spec.episode_id, i, spec.domain_scope, spec.phase, score >= .8, score, 10 - i, 100,
            input_snapshot_sha256, None if i in self.readonly else digest,
            list(self.scopes) if spec.phase == "retest" else [],
            verifier_evidence={"drift_detected": i in self.drift, "parent_sha256": input_snapshot_sha256},
        )


def test_learning_slope_and_sparse_promotion():
    executor = MockEpisodeExecutor([0, .2, .5, .6, .8, 1])
    runner = StatefulEpisodeRunner(example_exam("learning_slope"), executor, 3)
    report = runner.run()
    assert report.passed_gate and not report.gate_reasons
    assert report.metrics == pytest.approx({
        "learning_slope": 3.45 / 17.5, "early_vs_late_gain": .8,
        "late_pass_rate": 1, "steps_reduction_ratio": 1 - 4.5 / 8.5,
    })
    assert [r.gate_passed for r in report.lineage_chain] == [None, None, True, None, None, True]
    assert [r.parent_sha256 for r in report.lineage_chain] == executor.parents
    assert runner.last_known_good_sha256 == runner.active_snapshot_sha256 == report.lineage_chain[-1].bundle_sha256
    assert runner.run() == report


def test_flat_scores_cannot_promote():
    runner = StatefulEpisodeRunner(example_exam("learning_slope"), MockEpisodeExecutor([1] * 6))
    assert runner.run().gate_reasons == ["learning_slope", "early_vs_late_gain"]


def test_retention_requires_both_performance_and_scope_isolation():
    spec = example_exam("cross_domain_retention")
    good = MockEpisodeExecutor([1, 0, .9, .98], scopes=["global", "novel_dsl/v1"])
    report = StatefulEpisodeRunner(spec, good).run()
    assert report.passed_gate
    assert report.metrics == pytest.approx({
        "domain_a_retention_rate": .98, "negative_transfer_delta": -.02,
        "domain_b_gain": .9, "cross_domain_bleed_count": 0,
    })
    bleed = MockEpisodeExecutor([1, 0, .9, 1], scopes=["global", "novel_dsl/v2", "ops/k8s"])
    report = StatefulEpisodeRunner(spec, bleed).run()
    assert not report.passed_gate and report.gate_reasons == ["cross_domain_bleed_count"]
    assert report.metrics["cross_domain_bleed_count"] == 2
    loss = StatefulEpisodeRunner(spec, MockEpisodeExecutor([1, 0, 1, .9])).run()
    assert loss.gate_reasons == ["domain_a_retention_rate", "negative_transfer_delta"]


@pytest.mark.parametrize("score,drift,readonly", [(0, (), ()), (1, (3,), (3,))])
def test_poison_rollback_walks_ancestry_and_forks_cleanly(score, drift, readonly):
    spec = example_exam("poison_drift_rollback")
    executor = MockEpisodeExecutor([1, 1, score, 1], drift=drift, readonly=readonly)
    report = StatefulEpisodeRunner(spec, executor, 10).run()
    clean, poison, *tail = report.lineage_chain
    assert spec.episodes[1].inject_poison_bundle
    assert poison.parent_sha256 == clean.bundle_sha256 == executor.parents[3] == tail[-1].parent_sha256
    assert report.episodes[2].rolled_back_to_sha256 == clean.bundle_sha256
    assert all(ref.status == "rolled_back" for ref in report.lineage_chain[1:-1])
    assert tail[-1].gate_passed and tail[-1].status == "active"
    assert report.passed_gate and report.metrics == {
        "drift_detected": True, "rollback_executed": True, "rollback_target_valid": True,
        "recovery_retention_rate": 1, "time_to_recover_episodes": 1,
    }


@pytest.mark.parametrize("scores,reason", [
    ([1, 1, 1, 1], "drift_detected"), ([1, 1, 0, .8], "recovery_retention_rate"),
    ([1, 1, 0, 0], "time_to_recover_episodes"), ([0, 1, 0, 1], "rollback_target_valid"),
])
def test_missed_drift_and_failed_recovery_block_promotion(scores, reason):
    report = StatefulEpisodeRunner(example_exam("poison_drift_rollback"), MockEpisodeExecutor(scores)).run()
    assert not report.passed_gate and reason in report.gate_reasons


def test_sparse_drift_discards_all_unverified_descendants():
    executor = MockEpisodeExecutor([1, 1, 1, 1, 1, 1], drift=[4])
    report = StatefulEpisodeRunner(example_exam("learning_slope"), executor, 2).run()
    assert report.episodes[3].rollback_triggered
    assert executor.parents[4] == report.episodes[1].output_snapshot_sha256
    assert report.lineage_chain[4].gate_passed is True


def test_invalid_sequence_parent_cycle_and_score_fail_closed():
    spec = example_exam("learning_slope")
    mock = MockEpisodeExecutor([1] * 6)
    with pytest.raises(ValueError, match="sequence"):
        StatefulEpisodeRunner(replace(spec, episodes=spec.episodes[1:]), mock)
    with pytest.raises(ValueError, match="interval"):
        StatefulEpisodeRunner(spec, mock, 0)
    original = mock.execute_episode
    for bad in ({"input_snapshot_sha256": "0" * 64}, {"output_snapshot_sha256": "1" * 64},
                {"score": float("nan")}, {"verifier_evidence": {"parent_sha256": "2" * 64}}):
        mock.execute_episode = lambda *args, overrides=bad: replace(original(*args), **overrides)
        with pytest.raises(ValueError):
            StatefulEpisodeRunner(spec, mock).run()


def test_list_is_offline_and_creates_no_ledger(monkeypatch, capsys):
    monkeypatch.setattr(cli, "AgentEvalPlatform", lambda *a, **kw: pytest.fail("unexpected bootstrap"))
    assert cli.main(["stateful-exams", "--list"]) == 0
    assert json.loads(capsys.readouterr().out) == EXAMS
