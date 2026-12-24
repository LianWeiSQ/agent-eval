"""Replay the published live evidence without model calls, credentials or a local seed cache."""
import hashlib
import json

import pytest

from scripts import run_openharness_rsi_m3 as m3


@pytest.fixture(scope="module")
def report():
    return json.loads((m3.PUBLIC / "ablation_summary.json").read_text())


def test_archive_reaggregates_every_trial_and_gate(report):
    tasks = m3.sealed_tasks()
    cards = report["experience_cards"]
    assert tasks == report["split_manifest"]
    assert hashlib.sha256(m3.bank_bytes(cards)).hexdigest() == report["bank_sha256"]
    assert len(report["trials"]) == report["trace_count"] == report["langfuse_verified"] == 200
    for key, value in m3.analyze(report["trials"], cards, tasks).items():
        assert report[key] == value
    assert bool(report["published_bundle"]) == report["gate_verdict"]["promoted"]
    for arm in report["all_summaries"].values():
        assert arm["p2p_pass"] + arm["p2p_regressions"] + arm["p2p_ungraded"] == arm["p2p_total"]


def test_frozen_traces_are_rejected_even_if_relabeled(report):
    miner = m3.ExperienceMiner(langfuse_host=m3.LF)
    for trial in report["trials"]:
        if trial["split"] != "dev":
            with pytest.raises(m3.HoldoutLeakageError):
                miner.mine([trial])
            with pytest.raises(m3.HoldoutLeakageError):
                miner.mine([{**trial, "split": "dev"}])


def test_candidate_sources_and_single_factor_controls(report):
    dev = [x for x in report["trials"] if x["split"] == "dev" and x["arm"] in (m3.G0, m3.G1)]
    source_ids = {x["trace_id"] for x in dev}
    assert len(dev) == 16
    for card in report["experience_cards"]:
        assert set(card["source_trace_ids"]) <= source_ids
    baseline = m3.arms()[m3.G2]["retrieval_policy"]
    factors = set()
    for arm in (m3.HEAD, *m3.FACTORS, m3.SHORT):
        policy = m3.arms()[arm]["retrieval_policy"]
        changed = {key for key in baseline if baseline[key] != policy[key]}
        assert len(changed) == 1
        factors.update(changed)
    assert factors == {"threshold", "top_k", "placement", "max_chars_per_item", "include_guardrail"}
