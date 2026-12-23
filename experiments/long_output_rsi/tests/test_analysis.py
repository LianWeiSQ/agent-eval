"""Validate the descriptive report against the archived, scored traces."""

import pytest

from experiments.long_output_rsi.analysis.derive import analyze, dominates
from experiments.long_output_rsi.common import ROOT, read

OUT = ROOT / "evidence"


def test_latency_tradeoff_is_not_dominance():
    summaries = read(OUT / "summary.json")["runs"]["dev"]
    baseline = summaries["baseline"]["metrics"]
    v2 = summaries["v2"]["metrics"]
    assert not dominates(v2, baseline)
    assert not dominates(baseline, v2)
    assert not dominates(v2, v2)


def test_taxonomy_roundtrip():
    report = analyze(OUT)
    assert report == read(OUT / "analysis.json")
    runs = read(OUT / "summary.json")["runs"]
    for split, versions in report["splits"].items():
        for version, stats in versions.items():
            m = runs[split][version]["metrics"]
            assert sum(stats["failure_taxonomy"].values()) + m["passed"] == m["total"]
            assert sum(stats["tool_calls_by_type"].values()) == sum(
                row["tool_calls"] for row in runs[split][version]["tasks"]
            )
            assert sum(stats["mean_api_ms_per_assigned_task_by_step"].values()) + stats[
                "mean_non_api_ms"
            ] == pytest.approx(m["avg_latency_ms"], abs=0.001)
    failed = report["splits"]["dev"]["v1"]["tasks"][8]
    assert failed["failure_step_id"] == 1 and failed["terminal_step_id"] == 2
    assert len(failed["omitted_unrecovered"]) == 2
    recovered = report["splits"]["dev"]["v2"]["tasks"][8]
    assert all(x["recovered_step_id"] == 2 for x in recovered["recovered"])
    assert len(recovered["recovered"]) == 2
