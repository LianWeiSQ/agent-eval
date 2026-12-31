"""Executable contract for the offline admission gate."""

import json
import random
from dataclasses import replace

import pytest

from agent_eval.verdict import TrialRecord, VerdictConfig, evaluate_verdict


def trial(arm, task="t", solved=True, *, failures=(), **kwargs):
    fields = {
        "task_id": task,
        "split": "holdout",
        "arm": arm,
        "solved": solved,
        "f2p_passed": int(solved),
        "f2p_total": 1,
        "p2p_passed": 0,
        "p2p_failed": len(failures),
        "p2p_failed_tests": failures,
        "p2p_ungradable": 0,
        "tokens": 1000,
        "duration": 1.0,
    }
    return TrialRecord(**{**fields, **kwargs})


def pair(base, cand, *, split="holdout", run_index=0):
    return [
        trial(arm, str(i), char == "1", split=split, run_index=run_index)
        for arm, sequence in [("baseline", base), ("candidate", cand)]
        for i, char in enumerate(sequence)
    ]


def test_defaults_and_serialization():
    config = VerdictConfig()
    assert (
        json.loads(config.to_json())
        == config.to_dict()
        == {
            "gate_splits": ["holdout"],
            "max_env_or_ungradable_rate": 0.1,
            "max_cost_increase_ratio": 0.2,
            "min_cost_reduction_for_ship": 0.15,
            "confidence_level": 0.95,
            "bootstrap_resamples": 10000,
            "random_seed": 42,
            "confirm_p2p_across_runs": "all",
        }
    )
    assert VerdictConfig(**config.to_dict()) == config


@pytest.mark.parametrize(
    "base,cand,decision,code",
    [
        ("0000", "1111", "SHIP", 0),
        ("1111", "0000", "REJECT", 1),
        ("0000", "0000", "INCONCLUSIVE", 3),
    ],
)
def test_zero_solves_and_exit_codes(base, cand, decision, code):
    verdict = evaluate_verdict(pair(base, cand))
    assert verdict.decision == decision and verdict.exit_code == code
    assert verdict.metrics["cost_change_ratio"] is None
    assert verdict.metrics["baseline" if "1" not in base else "candidate"]["cost_per_solved"] is None
    assert json.loads(verdict.to_json()) == verdict.to_dict()
    assert verdict.to_dict()["exit_code"] == code
    assert verdict.reasons
    assert (verdict.suggested_additional_runs > 0) == (code == 3)


@pytest.mark.parametrize("bad,decision", [(100, "SHIP"), (101, "INCONCLUSIVE")])
def test_quality_by_task_inclusive_limit_and_filtering(bad, decision):
    rows = []
    for i in range(1000):
        excluded = i < bad
        rows.extend(
            [
                trial("baseline", str(i), env_failure=excluded and i % 2 == 0),
                trial(
                    "candidate",
                    str(i),
                    p2p_ungradable=int(excluded and i % 2 == 1),
                    tokens=10**6 if excluded else 850,
                    p2p_failed=int(excluded),
                ),
            ]
        )
    v = evaluate_verdict(rows, VerdictConfig(bootstrap_resamples=20))
    assert v.decision == decision
    assert v.metrics["env_or_ungradable_rate"] == bad / 1000
    assert v.metrics["valid_task_count"] == 1000 - bad
    assert v.metrics["cost_change_ratio"] == -0.15
    assert not v.metrics["new_p2p_failures"]


@pytest.mark.parametrize(
    "bad_row",
    [
        trial("candidate", "b", env_failure=True),
        trial("candidate", "b", p2p_ungradable=1),
        trial("candidate", "b", False, f2p_total=0),
        None,
    ],
)
def test_missing_ungradable_or_environment_failure_precedes_p2p_veto(bad_row):
    rows = [trial("baseline"), trial("candidate", solved=False, p2p_failed=1), trial("baseline", "b")]
    v = evaluate_verdict(rows + ([bad_row] if bad_row else []))
    assert v.decision == "INCONCLUSIVE" and v.suggested_additional_runs == 1
    assert v.metrics["excluded_tasks"] == ["holdout/b"]
    assert v.metrics["new_p2p_failures"]
    assert "1/2" in v.reasons[0]


def test_all_invalid_or_absent_is_inconclusive_even_with_permissive_config():
    for rows in ([], [trial("candidate")], [trial("baseline", env_failure=True), trial("candidate")]):
        v = evaluate_verdict(rows, VerdictConfig(max_env_or_ungradable_rate=1))
        assert v.uncertainty_method == "unavailable"
        assert v.decision == "INCONCLUSIVE" and v.metrics["ci_lower"] is None
        assert v.suggested_additional_runs == 1


@pytest.mark.parametrize(
    "tokens,decision",
    [
        (1200, "INCONCLUSIVE"),
        (1201, "REJECT"),
        (850, "SHIP"),
        (851, "INCONCLUSIVE"),
    ],
)
def test_cost_boundaries_when_lower_bound_is_zero(tokens, decision):
    v = evaluate_verdict([trial("baseline"), trial("candidate", tokens=tokens)])
    assert v.metrics["ci_lower"] == v.metrics["ci_upper"] == 0
    assert v.decision == decision


@pytest.mark.parametrize("tokens,decision", [(1101, "REJECT"), (900, "SHIP")])
def test_configured_thresholds_apply_independently_of_defaults(tokens, decision):
    config = VerdictConfig(max_cost_increase_ratio=0.10, min_cost_reduction_for_ship=0.10)
    rows = [trial("baseline"), trial("candidate", tokens=tokens)]
    assert evaluate_verdict(rows).decision == "INCONCLUSIVE"
    assert evaluate_verdict(rows, config).decision == decision


def test_cost_unit_applies_to_both_arms_including_failed_attempts():
    rows = [
        trial("baseline", cost=0.1),
        trial("baseline", "b", False, cost=0.2),
        trial("candidate", cost=0.2),
        trial("candidate", "b", False, cost=0.055),
    ]
    v = evaluate_verdict(rows)
    assert v.metrics["cost_unit"] == "cost"
    assert v.metrics["baseline"]["cost_per_solved"] == 0.3
    assert v.metrics["cost_change_ratio"] == -0.15 and v.decision == "SHIP"
    rows[-1] = replace(rows[-1], cost=None)
    v = evaluate_verdict(rows)
    assert v.metrics["cost_unit"] == "tokens"
    assert v.metrics["candidate"]["cost_per_solved"] == 2000
    assert v.decision == "INCONCLUSIVE"


def test_zero_baseline_price_is_undefined_and_zero_candidate_price_is_a_saving():
    v = evaluate_verdict([trial("baseline", cost=0), trial("candidate", cost=1)])
    assert v.decision == "INCONCLUSIVE" and v.metrics["cost_change_ratio"] is None
    assert evaluate_verdict([trial("baseline", cost=1), trial("candidate", cost=0)]).decision == "SHIP"


def test_pass_gain_allows_expense_but_does_not_override_p2p():
    rows = pair("10000000", "11111111")
    rows = [replace(r, tokens=20000) if r.arm == "candidate" else r for r in rows]
    v = evaluate_verdict(rows)
    assert v.metrics["ci_lower"] > 0 and v.metrics["cost_change_ratio"] > 0.2
    assert v.decision == "SHIP"
    rows[-1] = trial("candidate", "7", False, p2p_failed=1)
    v = evaluate_verdict(rows)
    assert v.metrics["ci_lower"] > 0 and v.decision == "REJECT"
    assert "P2P" in v.reasons[0]


@pytest.mark.parametrize(
    "base,cand,veto",
    [
        ((), ("new",), True),
        (("old",), ("old",), False),
        (("old",), ("new",), True),
        (("old",), ("old", "new"), True),
    ],
)
def test_named_p2p_veto_is_test_specific(base, cand, veto):
    rows = [trial("baseline", solved=False, failures=base), trial("candidate", solved=False, failures=cand)]
    v = evaluate_verdict(rows)
    assert v.decision == ("REJECT" if veto else "INCONCLUSIVE")
    if veto:
        assert v.metrics["new_p2p_failures"] == [{"split": "holdout", "task_id": "t", "tests": ["new"]}]


@pytest.mark.parametrize(
    "base,cand,decision", [(0, 2, "REJECT"), (1, 2, "INCONCLUSIVE"), (1, 0, "INCONCLUSIVE")]
)
def test_counts_need_clean_baseline(base, cand, decision):
    rows = [
        trial("baseline", solved=False, p2p_failed=base),
        trial("candidate", solved=False, p2p_failed=cand),
    ]
    assert evaluate_verdict(rows).decision == decision


def test_repeated_named_p2p_requires_same_new_failure_and_clean_history():
    rows = [
        trial("baseline", solved=False),
        trial("baseline", solved=False, run_index=1, failures=("old",)),
        trial("candidate", solved=False, failures=("new",)),
        trial("candidate", solved=False, run_index=1, failures=("other",)),
    ]
    assert evaluate_verdict(rows).decision == "INCONCLUSIVE"
    assert evaluate_verdict(rows, VerdictConfig(confirm_p2p_across_runs="any")).decision == "REJECT"
    rows[-1] = replace(rows[-1], p2p_failed_tests=("new",))
    assert evaluate_verdict(rows).decision == "REJECT"
    rows[1] = replace(rows[1], p2p_failed_tests=("new",))
    assert evaluate_verdict(rows).decision == "INCONCLUSIVE"
    rows[1] = replace(rows[1], p2p_failed_tests=())
    assert evaluate_verdict(rows).decision == "INCONCLUSIVE"


def test_repeated_counts_require_every_run_by_default():
    rows = [
        trial("baseline", solved=False),
        trial("candidate", solved=False, p2p_failed=2),
        trial("candidate", solved=False, run_index=1),
    ]
    assert evaluate_verdict(rows).decision == "INCONCLUSIVE"
    rows[-1] = replace(rows[-1], p2p_failed=1)
    assert evaluate_verdict(rows).decision == "REJECT"


def test_unnamed_trial_cannot_reconcile_conflicting_names():
    rows = [
        trial("baseline", solved=False),
        trial("candidate", solved=False, p2p_failed=1),
        trial("candidate", solved=False, run_index=1, failures=("a",)),
        trial("candidate", solved=False, run_index=2, failures=("b",)),
    ]
    assert evaluate_verdict(rows).decision == "INCONCLUSIVE"
    rows[-1] = replace(rows[-1], p2p_failed_tests=("a",))
    assert evaluate_verdict(rows).metrics["new_p2p_failures"] == [
        {"split": "holdout", "task_id": "t", "tests": []}
    ]


def test_dev_cannot_authorize_or_veto_blind_admission():
    dev = pair("000", "111", split="dev")
    v = evaluate_verdict(dev)
    assert v.decision == "INCONCLUSIVE" and "holdout" in v.reasons[0]
    assert v.metrics["dev"]["candidate"]["pass_rate"] == 1
    assert evaluate_verdict(dev + pair("111", "111")).decision == "INCONCLUSIVE"
    assert evaluate_verdict(dev + pair("111", "000")).decision == "REJECT"
    dev[-1] = replace(dev[-1], p2p_failed=1)
    assert evaluate_verdict(dev + pair("000", "111")).decision == "SHIP"


def test_select_or_combine_blind_splits_explicitly():
    rows = pair("000", "111") + pair("111", "000", split="hard_holdout")
    assert evaluate_verdict(rows).decision == "SHIP"
    assert evaluate_verdict(rows, VerdictConfig(gate_splits=("hard_holdout",))).decision == "REJECT"
    v = evaluate_verdict(rows, VerdictConfig(gate_splits=("holdout", "hard_holdout")))
    assert v.metrics["valid_task_count"] == 6 and v.decision == "INCONCLUSIVE"


def test_seeded_paired_bootstrap_reproducible_and_independent_of_input_order_or_global_rng():
    rows = pair("10000000", "00110000")
    config = VerdictConfig(bootstrap_resamples=11, confidence_level=0.8)
    state = random.getstate()
    v = evaluate_verdict(rows, config)
    assert v.uncertainty_method == "paired_task_bootstrap"
    assert v.metrics["noise_band"] == 0 and v.metrics["delta_pass_rate"] == 1 / 8
    assert v.metrics["ci_lower"] == -1 / 8 and v.metrics["ci_upper"] == 3 / 8
    assert v.decision == "INCONCLUSIVE"  # Lower bound < 0 despite cheaper solves.
    assert v.metrics["suggested_additional_tasks"] > 0 and v.suggested_additional_runs > 0
    assert str(v.suggested_additional_runs) in v.reasons[-1]
    assert evaluate_verdict(reversed(rows), config).to_json() == v.to_json()
    assert random.getstate() == state
    assert evaluate_verdict(rows, replace(config, random_seed=7)).metrics["ci_upper"] == 2 / 8


def test_bootstrap_samples_tasks_and_averages_candidate_repeats():
    rows = pair("01", "01") + [
        trial("candidate", "0", run_index=1),
        trial("candidate", "1", False, run_index=1),
    ]
    v = evaluate_verdict(rows)
    assert v.uncertainty_method == "paired_task_bootstrap"
    assert v.metrics["delta_pass_rate"] == 0
    assert (v.metrics["ci_lower"], v.metrics["ci_upper"]) == (-0.5, 0.5)
    # The same marginal rates, paired without any switches.
    v = evaluate_verdict(pair("01", "01"))
    assert v.metrics["ci_lower"] == v.metrics["ci_upper"] == 0


def test_exact_zero_percentile_is_not_rounded_into_a_negative_lower_bound():
    # Sorted replicate sums start [-1, 0, 1, ...]. The lower rank is exactly 1.
    config = VerdictConfig(bootstrap_resamples=11, confidence_level=0.8, random_seed=0)
    v = evaluate_verdict(pair("1000", "0110"), config)
    assert v.metrics["ci_lower"] == 0 and v.decision == "SHIP"


@pytest.mark.parametrize(
    "candidate,price,lower,upper,decision",
    [
        ("1100", 850, -0.5, 0.5, "SHIP"),  # equality at -band
        ("1100", 851, -0.5, 0.5, "INCONCLUSIVE"),
        ("1000", 100, -0.75, 0.25, "INCONCLUSIVE"),
        ("1111", 2000, 0, 1, "INCONCLUSIVE"),
        ("0000", 0, -1, 0, "INCONCLUSIVE"),  # only upper < 0 vetoes
    ],
)
def test_aa_noise_uses_baseline_range_even_with_unequal_repeat_counts(
    candidate, price, lower, upper, decision
):
    rows = pair("1000", candidate)
    rows += pair("1110", "", run_index=7)
    rows = [replace(r, tokens=price) if r.arm == "candidate" else r for r in rows]
    v = evaluate_verdict(rows)
    assert v.uncertainty_method == "aa_repeat_noise_band"
    assert v.metrics["noise_band"] == 0.5
    assert (v.metrics["ci_lower"], v.metrics["ci_upper"]) == (lower, upper)
    assert v.decision == decision


def test_aa_uses_all_runs_and_rejects_clear_pass_loss_even_when_cheaper():
    rows = pair("1111", "1000") + pair("1110", "1000", run_index=1) + pair("1111", "", run_index=2)
    rows = [replace(r, tokens=1) if r.arm == "candidate" else r for r in rows]
    v = evaluate_verdict(rows)
    assert v.metrics["noise_band"] == 0.25
    assert v.metrics["delta_pass_rate"] == pytest.approx(0.25 - 11 / 12)
    assert v.metrics["ci_upper"] < 0 and v.metrics["cost_change_ratio"] < -0.15
    assert v.decision == "REJECT"


def test_incomplete_repeats_do_not_create_unpaired_noise_estimate():
    rows = pair("01", "11") + [trial("baseline", "0", run_index=1)]
    v = evaluate_verdict(rows)
    assert v.metrics["excluded_tasks"] == ["holdout/1"]
    assert v.decision == "INCONCLUSIVE"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gate_splits": ("dev",)},
        {"gate_splits": ()},
        {"bootstrap_resamples": 0},
        {"confidence_level": 1},
        {"max_env_or_ungradable_rate": -1},
        {"random_seed": None},
        {"max_cost_increase_ratio": -1},
        {"min_cost_reduction_for_ship": 2},
        {"confirm_p2p_across_runs": "maybe"},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        VerdictConfig(**kwargs)


def test_invalid_or_duplicate_observations():
    with pytest.raises(ValueError, match="Duplicate trial"):
        evaluate_verdict([trial("baseline")] * 2)
    for kwargs in (
        {"tokens": -1},
        {"cost": float("nan")},
        {"f2p_passed": 2},
        {"p2p_failed_tests": ("a", "a")},
        {"p2p_failed_tests": ("",)},
        {"split": "typo"},
        {"run_index": -1},
        {"arm": "typo"},
        {"solved": "false"},
    ):
        with pytest.raises(ValueError):
            replace(trial("candidate"), **kwargs)


def test_archived_verdicts_regenerate_from_the_checked_in_evidence():
    from scripts.replay_verdicts import REPORT, render_report

    current = REPORT.read_text(encoding="utf-8")
    assert render_report(current) == current
