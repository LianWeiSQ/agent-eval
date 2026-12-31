"""Pure, task-paired admission gate. See docs/replay-verdicts.md for the estimators."""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from fractions import Fraction
from statistics import NormalDist, variance
from typing import Literal

Arm = Literal["baseline", "candidate"]
BlindSplit = Literal["holdout", "hard_holdout"]
Decision = Literal["SHIP", "REJECT", "INCONCLUSIVE"]
Method = Literal["aa_repeat_noise_band", "paired_task_bootstrap", "unavailable"]


@dataclass(frozen=True, kw_only=True)
class TrialRecord:
    task_id: str
    split: Literal["dev", "holdout", "hard_holdout"]
    arm: Arm
    run_index: int = 0
    solved: bool
    f2p_passed: int
    f2p_total: int
    p2p_passed: int
    p2p_failed: int
    p2p_ungradable: int
    p2p_failed_tests: tuple[str, ...] = ()
    tokens: int
    cost: float | None = None
    duration: float
    env_failure: bool = False

    def __post_init__(self) -> None:
        if (
            not isinstance(self.task_id, str)
            or not self.task_id.strip()
            or self.split not in ("dev", "holdout", "hard_holdout")
        ):
            raise ValueError("Invalid task_id or split")
        if self.arm not in ("baseline", "candidate"):
            raise ValueError("Invalid arm")
        if type(self.solved) is not bool or type(self.env_failure) is not bool:
            raise ValueError("solved and env_failure must be boolean")
        counts = (
            self.run_index,
            self.f2p_passed,
            self.f2p_total,
            self.p2p_passed,
            self.p2p_failed,
            self.p2p_ungradable,
            self.tokens,
        )
        if any(type(x) is not int or x < 0 for x in counts) or self.f2p_passed > self.f2p_total:
            raise ValueError("Invalid trial counts")
        for x in (self.duration, self.cost if self.cost is not None else 0):
            if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
                raise ValueError("Invalid duration or cost")
        names = self.p2p_failed_tests
        if not isinstance(names, (tuple, list)) or any(
            not isinstance(n, str) or not n.strip() for n in names
        ):
            raise ValueError("Invalid P2P test names")
        if names and (len(set(names)) != len(names) or len(names) != self.p2p_failed):
            raise ValueError("Provide all failed P2P test names exactly once or omit them")
        object.__setattr__(self, "p2p_failed_tests", tuple(names))

    @property
    def gradable(self) -> bool:
        return (
            not self.env_failure
            and not self.p2p_ungradable
            and self.f2p_total + self.p2p_passed + self.p2p_failed > 0
        )


@dataclass(frozen=True)
class VerdictConfig:
    max_env_or_ungradable_rate: float = 0.10
    max_cost_increase_ratio: float = 0.20
    min_cost_reduction_for_ship: float = 0.15
    confidence_level: float = 0.95
    bootstrap_resamples: int = 10_000
    random_seed: int = 42
    confirm_p2p_across_runs: Literal["all", "any"] = "all"
    gate_splits: tuple[BlindSplit, ...] = ("holdout",)

    def __post_init__(self) -> None:
        if not 0 <= self.max_env_or_ungradable_rate <= 1 or not 0 <= self.min_cost_reduction_for_ship <= 1:
            raise ValueError("Invalid rate threshold")
        if not 0 <= self.max_cost_increase_ratio < math.inf or not 0 < self.confidence_level < 1:
            raise ValueError("Invalid cost threshold or confidence level")
        if (
            type(self.bootstrap_resamples) is not int
            or self.bootstrap_resamples < 1
            or type(self.random_seed) is not int
        ):
            raise ValueError("Expected positive bootstrap_resamples and integer random_seed")
        if self.confirm_p2p_across_runs not in ("all", "any"):
            raise ValueError("Unknown P2P confirmation policy")
        if not self.gate_splits or set(self.gate_splits) - {"holdout", "hard_holdout"}:
            raise ValueError("gate_splits must contain only blind splits")
        object.__setattr__(self, "gate_splits", tuple(sorted(set(self.gate_splits))))

    def to_dict(self) -> dict:
        return {**asdict(self), "gate_splits": list(self.gate_splits)}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)


@dataclass(frozen=True)
class Verdict:
    decision: Decision
    reasons: list[str]
    metrics: dict
    uncertainty_method: Method
    suggested_additional_runs: int

    @property
    def exit_code(self) -> int:
        return {"SHIP": 0, "REJECT": 1, "INCONCLUSIVE": 3}[self.decision]

    def to_dict(self) -> dict:
        return {**asdict(self), "exit_code": self.exit_code}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False)


# Each arm may have its own repeat schedule. Keep whole tasks so comparisons
# and repeat noise use identical tasks and each task has the same weight.
Panel = dict[tuple[str, str], dict[Arm, list[TrialRecord]]]


def _panel(records: list[TrialRecord]) -> tuple[Panel, dict]:
    tasks = defaultdict(dict)
    runs: dict[Arm, set[int]] = {"baseline": set(), "candidate": set()}
    for r in records:
        task = tasks[r.split, r.task_id]
        key = r.arm, r.run_index
        if key in task:
            raise ValueError(f"Duplicate trial: {r.split}/{r.task_id}/{key}")
        task[key] = r
        runs[r.arm].add(r.run_index)

    schedule = {arm: sorted(indices) for arm, indices in runs.items()}
    expected = sum(map(len, schedule.values())) if all(schedule.values()) else 0
    valid: Panel = {}
    excluded = []
    for key, trials in sorted(tasks.items()):
        if len(trials) != expected or not all(r.gradable for r in trials.values()):
            excluded.append("/".join(key))
            continue
        valid[key] = {arm: [trials[arm, i] for i in indices] for arm, indices in schedule.items()}
    return valid, {
        "task_count": len(tasks),
        "valid_task_count": len(valid),
        "excluded_tasks": excluded,
        "env_or_ungradable_rate": len(excluded) / len(tasks) if tasks else None,
    }


def _summarize(panel: Panel, metrics: dict) -> Fraction | None:
    """Charge all valid trials using one common unit. Compare exact decimal ratios."""
    use_cost = bool(panel) and all(
        r.cost is not None for pair in panel.values() for rows in pair.values() for r in rows
    )
    metrics["cost_unit"] = "cost" if use_cost else "tokens"
    costs = {}
    for arm in ("baseline", "candidate"):
        rows = [r for pair in panel.values() for r in pair[arm]]
        solved = sum(r.solved for r in rows)
        total = sum(Fraction(str(r.cost)) if use_cost else r.tokens for r in rows)
        costs[arm] = Fraction(total, solved) if solved else None
        metrics[arm] = {
            "trial_count": len(rows),
            "solved_count": solved,
            "pass_rate": solved / len(rows) if rows else None,
            "total_cost": float(total) if use_cost else total,
            "cost_per_solved": float(costs[arm]) if solved else None,
        }
    change = None
    if costs["baseline"] and costs["candidate"] is not None:
        change = costs["candidate"] / costs["baseline"] - 1
    metrics["cost_change_ratio"] = float(change) if change is not None else None
    return change


def _new_failures(panel: Panel, config: VerdictConfig) -> list[dict]:
    result = []
    for (split, task_id), pair in panel.items():
        base, cand = pair["baseline"], pair["candidate"]
        required = len(cand) if config.confirm_p2p_across_runs == "all" else 1
        known = {name for r in base for name in r.p2p_failed_tests}
        hits = Counter(name for r in cand for name in r.p2p_failed_tests if name not in known)
        # A baseline failure without names could be the very same test.
        if any(r.p2p_failed and not r.p2p_failed_tests for r in base):
            continue
        new = sorted(name for name, count in hits.items() if count >= required)
        # A count-only run cannot establish a test name or reconcile
        # disjoint named failures in the other runs.
        unnamed = sum(bool(r.p2p_failed and not r.p2p_failed_tests) for r in cand)
        counts_only = not known and unnamed and unnamed + max(hits.values(), default=0) >= required
        if new or counts_only:
            result.append({"split": split, "task_id": task_id, "tests": new})
    return result


def _percentile(ordered: list[int], p: Fraction) -> Fraction:
    position = (len(ordered) - 1) * p
    i = math.floor(position)
    return ordered[i] + (ordered[math.ceil(position)] - ordered[i]) * (position - i)


def _interval(panel: Panel, metrics: dict, config: VerdictConfig) -> Method:
    # Work in integer units of 1 / (baseline runs * candidate runs) up
    # to the final division, so equality at zero and -band stays exact.
    first = next(iter(panel.values()))
    nb, nc = len(first["baseline"]), len(first["candidate"])
    diffs = [
        sum(r.solved for r in p["candidate"]) * nb - sum(r.solved for r in p["baseline"]) * nc
        for p in panel.values()
    ]
    scale = nb * nc * len(panel)
    delta = sum(diffs)
    metrics["delta_pass_rate"] = delta / scale
    metrics["paired_variance"] = variance(diffs) / (nb * nc) ** 2 if len(diffs) > 1 else None
    if nb >= 2:
        totals = [sum(p["baseline"][i].solved for p in panel.values()) for i in range(nb)]
        band = (max(totals) - min(totals)) * nb * nc
        metrics.update(
            noise_band=band / scale, ci_lower=(delta - band) / scale, ci_upper=(delta + band) / scale
        )
        return "aa_repeat_noise_band"

    rng = random.Random(config.random_seed)
    samples = sorted(sum(rng.choices(diffs, k=len(diffs))) for _ in range(config.bootstrap_resamples))
    # Decimal confidence levels can land exactly on a zero order statistic.
    # Interpolating with a rounded rank could change the admission decision.
    tail = (1 - Fraction(str(config.confidence_level))) / 2
    metrics.update(
        noise_band=0.0,
        ci_lower=float(_percentile(samples, tail) / scale),
        ci_upper=float(_percentile(samples, 1 - tail) / scale),
    )
    return "paired_task_bootstrap"


def _suggest(metrics: dict, config: VerdictConfig) -> tuple[int, str]:
    n, delta, var = metrics["valid_task_count"], metrics["delta_pass_rate"], metrics["paired_variance"]
    if not delta or not var:
        return (
            1,
            "No finite precision estimate for a tie or missing variation. Add 1 paired repeat to measure noise.",
        )
    z = -NormalDist().inv_cdf((1 - config.confidence_level) / 2)
    extra = max(1, math.floor(z * z * var / delta**2) + 1 - n)
    batches = math.ceil(extra / n)
    metrics["suggested_additional_tasks"] = extra
    return batches, (
        f"Paired variance suggests {extra} additional independent tasks "
        f"({batches} paired batches of size {n}, normal approximation)."
    )


def evaluate_verdict(records: Iterable[TrialRecord], config: VerdictConfig = VerdictConfig()) -> Verdict:
    """Evaluate blind splits only. Dev metrics are descriptive and never gate admission."""
    rows = list(records)
    panel, metrics = _panel([r for r in rows if r.split in config.gate_splits])
    dev, dev_metrics = _panel([r for r in rows if r.split == "dev"])
    _summarize(dev, dev_metrics)
    metrics["dev"] = dev_metrics
    change = _summarize(panel, metrics)
    metrics.update(
        config=config.to_dict(),
        new_p2p_failures=_new_failures(panel, config),
        delta_pass_rate=None,
        ci_lower=None,
        ci_upper=None,
        noise_band=None,
        paired_variance=None,
    )
    method = _interval(panel, metrics, config) if panel else "unavailable"

    if not metrics["task_count"]:
        return Verdict(
            "INCONCLUSIVE", ["Missing holdout data. Run 1 paired blind evaluation."], metrics, method, 1
        )
    if not panel or metrics["env_or_ungradable_rate"] > config.max_env_or_ungradable_rate:
        reason = (
            f"Environment failures or ungradable pairs exclude {len(metrics['excluded_tasks'])}"
            f"/{metrics['task_count']} tasks (limit {config.max_env_or_ungradable_rate:.2%}). "
            "Repair and rerun excluded tasks in 1 paired batch."
        )
        return Verdict("INCONCLUSIVE", [reason], metrics, method, 1)

    lower, upper = metrics["ci_lower"], metrics["ci_upper"]
    reject = []
    if metrics["new_p2p_failures"]:
        reject.append(
            "Confirmed new P2P failures on " + ", ".join(f["task_id"] for f in metrics["new_p2p_failures"])
        )
    if upper < 0:
        reject.append("Pass-rate delta upper bound is negative.")
    if change is not None and change > Fraction(str(config.max_cost_increase_ratio)) and lower <= 0:
        reject.append("Cost per solve exceeds the allowed increase without a confirmed pass-rate gain.")
    if reject:
        return Verdict("REJECT", reject, metrics, method, 0)

    ship = []
    if lower > 0:
        ship.append("Pass-rate delta lower bound is positive.")
    if (
        change is not None
        and change <= -Fraction(str(config.min_cost_reduction_for_ship))
        and lower >= -metrics["noise_band"]
    ):
        ship.append("Cost reduction meets the target and the pass-rate lower bound is within tolerance.")
    if ship:
        return Verdict("SHIP", ship, metrics, method, 0)

    runs, suggestion = _suggest(metrics, config)
    reasons = ["Pass-rate interval includes zero and no cost saving qualifies.", suggestion]
    if change is None:
        reasons.insert(1, "Cost change is undefined with zero solves or zero baseline cost.")
    return Verdict("INCONCLUSIVE", reasons, metrics, method, runs)
