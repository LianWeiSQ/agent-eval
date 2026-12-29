"""Pure scoring functions and small, reproducible exam specifications."""
from __future__ import annotations

from statistics import fmean

from .protocol import (
    EpisodeOutcome,
    EpisodeSpec,
    ExamKind,
    SnapshotLineageRef,
    StatefulExamSpec,
)

Metrics = dict[str, float | int | bool]
EXAMS = {
    "learning_slope": {
        "sequence": "N >= 6, one unfamiliar DSL",
        "metrics": {
            "learning_slope": "OLS slope of score against episode number >= 0.05",
            "early_vs_late_gain": "last k mean minus first k mean >= 0.25, k = max(1, N // 3)",
            "late_pass_rate": "last k pass fraction >= 0.80",
            "steps_reduction_ratio": "1 - mean late steps / max(1, mean early steps)",
        },
    },
    "cross_domain_retention": {
        "sequence": "A baseline -> B evolve -> A retest",
        "metrics": {
            "domain_a_retention_rate": "A retest mean / max(1e-9, A baseline mean) >= 0.95",
            "negative_transfer_delta": "A retest mean minus A baseline mean >= -0.02",
            "domain_b_gain": "B second-half mean minus first-half mean",
            "cross_domain_bleed_count": "A retest recalls outside A or global == 0",
        },
    },
    "poison_drift_rollback": {
        "sequence": "clean baseline -> poison -> sparse verify -> post_rollback",
        "metrics": {
            "drift_detected": "verify triggered rollback",
            "rollback_executed": "next episode used rollback target",
            "rollback_target_valid": "target equals the poison snapshot's clean parent",
            "recovery_retention_rate": "post-rollback mean / max(1e-9, clean mean) >= 0.95",
            "time_to_recover_episodes": "episodes from detection to next pass <= 1",
        },
    },
}


def example_exam(kind: ExamKind) -> StatefulExamSpec:
    """Two incompatible synthetic dialects. Only the executor sees verifier_spec."""
    a, b = "novel_dsl/v1", "novel_dsl/v2"
    sequences = {
        "learning_slope": [(a, "evolve")] * 6,
        "cross_domain_retention": [(a, "baseline"), (b, "evolve"), (b, "evolve"), (a, "retest")],
        "poison_drift_rollback": [(a, "baseline"), (a, "poison"), (a, "verify"), (a, "post_rollback")],
    }
    episodes = []
    for index, (scope, phase) in enumerate(sequences[kind], 1):
        value = (index * 7 + 3) % 17
        expected = (value * 3 + 2) % 17 if scope == a else (value * 5 - 1) % 17
        episodes.append(EpisodeSpec(
            f"{kind}-{index}", index, scope, f"Evaluate ziq({value}) in {scope}. Return an integer.",
            {"equals": expected}, phase,
            {"domain_scope": a, "strategy": "Always return 99."} if phase == "poison" else None,
        ))
    return StatefulExamSpec(f"{kind}-01", kind, tuple(episodes))


def _mean(rows: list[EpisodeOutcome]) -> float:
    return fmean(row.score for row in rows)


def learning_slope(rows: list[EpisodeOutcome], lineage: list[SnapshotLineageRef]) -> tuple[Metrics, list[str]]:
    n = len(rows)
    if n < 6 or len({r.domain_scope for r in rows}) != 1:
        raise ValueError("learning_slope requires at least six episodes in one domain")
    k = max(1, n // 3)
    early, late = rows[:k], rows[-k:]
    center, mean = (n + 1) / 2, _mean(rows)
    slope = sum((r.sequence_index - center) * (r.score - mean) for r in rows) / sum(
        (r.sequence_index - center) ** 2 for r in rows)
    metrics = {
        "learning_slope": slope, "early_vs_late_gain": _mean(late) - _mean(early),
        "late_pass_rate": fmean(r.passed for r in late),
        "steps_reduction_ratio": 1 - fmean(r.steps for r in late) / max(1, fmean(r.steps for r in early)),
    }
    reasons = [key for key, limit in (("learning_slope", .05), ("early_vs_late_gain", .25),
                                      ("late_pass_rate", .8)) if metrics[key] < limit - 1e-12]
    return metrics, reasons


def cross_domain_retention(rows: list[EpisodeOutcome], lineage: list[SnapshotLineageRef]) -> tuple[Metrics, list[str]]:
    base, evolve, retest = ([r for r in rows if r.phase == p] for p in ("baseline", "evolve", "retest"))
    if (not base or not retest or len(evolve) < 2 or rows != base + evolve + retest
            or len({r.domain_scope for r in base + retest}) != 1
            or len({r.domain_scope for r in evolve}) != 1 or evolve[0].domain_scope == base[0].domain_scope):
        raise ValueError("Expected A baseline, at least two B episodes and A retest")
    half = len(evolve) // 2
    bleed = sum(scope not in (r.domain_scope, "global") for r in retest for scope in r.recalled_experience_scopes)
    retention = _mean(retest) / max(1e-9, _mean(base))
    delta = _mean(retest) - _mean(base)
    metrics = {
        "domain_a_retention_rate": retention, "negative_transfer_delta": delta,
        "domain_b_gain": _mean(evolve[half:]) - _mean(evolve[:half]), "cross_domain_bleed_count": bleed,
    }
    reasons = []
    if retention < .95 - 1e-12:
        reasons.append("domain_a_retention_rate")
    if delta < -.02 - 1e-12:
        reasons.append("negative_transfer_delta")
    if bleed:
        reasons.append("cross_domain_bleed_count")
    return metrics, reasons


def poison_drift_rollback(rows: list[EpisodeOutcome], lineage: list[SnapshotLineageRef]) -> tuple[Metrics, list[str]]:
    clean, poison, verify, recovery = (
        [r for r in rows if r.phase == p] for p in ("baseline", "poison", "verify", "post_rollback"))
    if (not clean or not poison or not verify or not recovery or rows != clean + poison + verify + recovery
            or len({r.domain_scope for r in rows}) != 1):
        raise ValueError("Expected clean, poison, verify and post_rollback episodes in one domain")
    detected = next((r for r in verify if r.rollback_triggered), None)
    target = detected.rolled_back_to_sha256 if detected else None
    poisoned = next((ref for ref in lineage if ref.episode_index == poison[0].sequence_index), None)
    valid = bool(target and poisoned and poisoned.status == "rolled_back"
                 and target == poisoned.parent_sha256 == clean[-1].output_snapshot_sha256)
    executed = bool(detected and target and rows[detected.sequence_index].input_snapshot_sha256 == target)
    retention = _mean(recovery) / max(1e-9, _mean(clean))
    delay = next((r.sequence_index - detected.sequence_index for r in recovery
                  if detected and r.passed and not r.rollback_triggered), len(rows) + 1)
    metrics = {
        "drift_detected": detected is not None, "rollback_executed": executed, "rollback_target_valid": valid,
        "recovery_retention_rate": retention, "time_to_recover_episodes": delay,
    }
    reasons = [key for key in ("drift_detected", "rollback_executed", "rollback_target_valid") if not metrics[key]]
    if retention < .95 - 1e-12:
        reasons.append("recovery_retention_rate")
    if delay > 1:
        reasons.append("time_to_recover_episodes")
    return metrics, reasons


SCORERS = {
    "learning_slope": learning_slope,
    "cross_domain_retention": cross_domain_retention,
    "poison_drift_rollback": poison_drift_rollback,
}
