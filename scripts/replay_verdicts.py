"""Regrade checked-in evidence offline and regenerate the AE-2 comparison tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent_eval.verdict import TrialRecord, VerdictConfig, evaluate_verdict
from experiments.long_output_rsi.common import BASE, FIXTURES, ROOT, ROUNDS
from experiments.long_output_rsi.verifier import aggregate, grade

REPO = Path(__file__).resolve().parents[1]
REPORT = REPO / "docs/replay-verdicts.md"
LEDGER = REPO / "experiments/openharness_rsi/ablation_summary.json"
EVIDENCE = ROOT / "evidence"
G0 = "G0_bare_loop"
G1 = "G1_hard_guard"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _check(actual, expected, label):
    if actual != expected:
        raise ValueError(f"Evidence mismatch: {label}")


def harness_records(ledger, baseline, candidate):
    """Use the official counters, including measured preflight passes on empty diffs."""
    rows = []
    for t in ledger["trials"]:
        if t["arm"] not in (baseline, candidate):
            continue
        _check(t["split"], ledger["split_manifest"][t["task_id"]], t["trial_id"])
        _check(t["status"], "completed", t["trial_id"])
        ungraded = t["p2p_total"] - t["p2p_pass"] - t["p2p_regressions"]
        rows.append(
            TrialRecord(
                task_id=t["task_id"],
                split=t["split"],
                arm="baseline" if t["arm"] == baseline else "candidate",
                solved=t["resolved"],
                f2p_passed=t["f2p_pass"],
                f2p_total=t["f2p_total"],
                p2p_passed=t["p2p_pass"],
                p2p_failed=t["p2p_regressions"],
                p2p_ungradable=ungraded,
                tokens=t["total_tokens"],
                duration=t["duration_s"],
            )
        )
    return rows


def long_output_rows(summary):
    """Regrade the original traces and the recorded early-stop control from run.challenges."""
    policies = _read(EVIDENCE / "policies.json")["policies"]
    results = {version: [] for version in ROUNDS}
    short = []
    for split, versions in summary["runs"].items():
        for version, reference in versions.items():
            for i, expected in enumerate(reference["tasks"]):
                task_id = expected["id"]
                path = FIXTURES / split / task_id / "task.json"
                trace = _read(EVIDENCE / split / version / f"{task_id}.json")
                _check((trace["split"], trace["version"]), (split, version), task_id)
                row = grade(path, policies[version], trace)
                _check(row, expected, f"{version}/{task_id}")
                results[version].append((split, row))
                if (split, version) != ("holdout", "baseline"):
                    continue
                if i % 10 == 0 or len(trace["steps"]) < 2:
                    short.append(row)
                else:
                    first = trace["steps"][0]
                    ms = sum(a.get("latency_ms", 0) for a in first["attempts"])
                    prefix = {**trace, "steps": [first], "exit": "early_stop", "latency_ms": ms}
                    short.append(grade(path, BASE, prefix))
    control = summary["adversarial"]["early_stop_prefix_replay"]
    _check(aggregate(short), control["metrics"], "early stop")
    results["early_stop"] = [("holdout", row) for row in short]
    return results


def long_output_records(results, baseline, candidate):
    # Each task has one joint hard assertion and no separate preservation suite.
    return [
        TrialRecord(
            task_id=r["id"],
            split=split,
            arm=arm,
            solved=r["passed"] is True,
            f2p_passed=int(r["passed"] is True),
            f2p_total=1,
            p2p_passed=0,
            p2p_failed=0,
            p2p_ungradable=0,
            tokens=r["input_tokens"] + r["output_tokens"],
            duration=r["latency_ms"] / 1000,
            env_failure=r["failure"] == "infra",
        )
        for arm, version in [("baseline", baseline), ("candidate", candidate)]
        for split, r in results[version]
        if candidate != "early_stop" or split == "holdout"
    ]


def _table(cases):
    lines = [
        "| 基线 → 候选 | 原结论 | AE-2 | 有效 / 全部 | 解题数 | Δ 及区间（百分点） | 每解 Token（变化） | 新 P2P 失败题 |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for label, old, verdict in cases:
        _check(verdict.uncertainty_method, "paired_task_bootstrap", label)
        m = verdict.metrics
        b, c = m["baseline"], m["candidate"]
        failures = "、".join(f"`{f['task_id']}`" for f in m["new_p2p_failures"]) or "—"
        lines.append(
            f"| {label} | {old} | **{verdict.decision}** | {m['valid_task_count']} / {m['task_count']} "
            f"| {b['solved_count']} → {c['solved_count']} | {100 * m['delta_pass_rate']:+.2f} "
            f"[{100 * m['ci_lower']:+.2f}, {100 * m['ci_upper']:+.2f}] "
            f"| {b['cost_per_solved']:,.2f} → {c['cost_per_solved']:,.2f} ({m['cost_change_ratio']:+.2%}) "
            f"| {failures} |"
        )
    return "\n".join(lines)


def _harness_tables(ledger):
    _check(len(ledger["trials"]), ledger["trace_count"], "trial count")
    labels = {
        G1: "G0 → G1",
        "G2_rsi_recommended": "G1 → G2 推荐",
        "G2_noisy_topk3_low_thresh": "G1 → G2 宽召回",
        "G2_system_head": "G1 → G2 系统头部",
    }
    full = set(ledger["holdout_summaries"])
    _check(full, {G0, *labels}, "full arms")
    _check({t["arm"] for t in ledger["trials"]}, set(ledger["dev_summaries"]), "archive arms")
    pairs = {arm: harness_records(ledger, G0 if arm == G1 else G1, arm) for arm in labels}
    tables = {}
    for name, splits in [
        ("hard", ("hard_holdout",)),
        ("legacy", ("holdout",)),
        ("pooled", ("holdout", "hard_holdout")),
    ]:
        cases = []
        for arm, label in labels.items():
            v = evaluate_verdict(pairs[arm], VerdictConfig(gate_splits=splits))
            old = "未单独准入"
            if name == "hard":
                old = "保留 G1"
                if arm != G1:
                    gate = ledger["gate_verdicts"][arm]
                    _check(gate["decision"], "REJECTED_P2P_REGRESSION", arm)
                    old = "拒绝（Gate 3 " + ("通过" if gate["gates"]["gate_3"]["passed"] else "未过") + "）"
            cases.append((label, old, v))
        tables[name] = _table(cases)
        if name == "hard":
            m = cases[0][2].metrics
            excluded = m["excluded_tasks"]
            for _, _, v in cases:
                _check(v.metrics["excluded_tasks"], excluded, "excluded tasks")
            missing = "、".join(f"`{key.split('/')[1]}`" for key in excluded)
            tables[name] += (
                f"\n\n共同剔除 {missing}。不可判分占 {len(excluded)}/{m['task_count']}"
                f"（{m['env_or_ungradable_rate']:.2%}），超过 {m['config']['max_env_or_ungradable_rate']:.0%}。"
                f"建议修复测试补丁冲突后，补跑 {cases[0][2].suggested_additional_runs} 批受影响的配对试验。"
            )

    dev = ["| 仅 Dev 的候选 | 原结论 | 配对有效题 | G1 → 候选解题数 | AE-2 |", "|---|---|---:|---:|---|"]
    for arm in sorted(set(ledger["dev_summaries"]) - full):
        rows = harness_records(ledger, G1, arm)
        v = evaluate_verdict(r for r in rows if r.split == "dev")
        _check(v.uncertainty_method, "unavailable", arm)
        d = v.metrics["dev"]
        dev.append(
            f"| `{arm}` | 未做盲测 | {d['valid_task_count']} / {d['task_count']} "
            f"| {d['baseline']['solved_count']} → {d['candidate']['solved_count']} | **{v.decision}** |"
        )
    tables["dev"] = "\n".join(dev)
    return tables


def _long_table(summary):
    results = long_output_rows(summary)
    cases = []
    for baseline, candidate in [
        ("baseline", "v1"),
        ("baseline", "v2"),
        ("v1", "v2"),
        ("baseline", "early_stop"),
    ]:
        if baseline == "v1":
            old = "仅对比"
        elif candidate == "early_stop":
            old = "拒绝" if summary["adversarial"]["early_stop_prefix_replay"]["rejected_by"] else "通过"
        else:
            old = "拒绝" if any(summary["gate_rejections"][candidate].values()) else "通过"
        v = evaluate_verdict(long_output_records(results, baseline, candidate))
        cases.append((f"{baseline} → {candidate}", old, v))
    return _table(cases)


def render_report(template):
    config = VerdictConfig()
    ledger = _read(LEDGER)
    summary = _read(EVIDENCE / "summary.json")
    tables = _harness_tables(ledger)
    tables["long"] = _long_table(summary)
    traces = sum(len(run["tasks"]) for split in summary["runs"].values() for run in split.values())
    tables["method"] = (
        f"数据来自 OpenHarness 的 {len(ledger['trials'])} 条试验和长输出的 {traces} 条正式轨迹。"
        f"有盲测的案例每题每臂都只跑过一次，统一用 `paired_task_bootstrap`，"
        f"置信度 {config.confidence_level:.0%}，重采样 {config.bootstrap_resamples:,} 次，种子 {config.random_seed}。"
        f"独立噪声带为零。没有盲测时方法为 `unavailable`。\n\n"
        f"按题剔除比例超过 {config.max_env_or_ungradable_rate:.0%} 时先判无法判定。其后依次检查拒绝与合入条件。"
        f"新增且确认的 P2P 失败、区间上界小于零，或每解成本涨幅超过 {config.max_cost_increase_ratio:.0%} "
        f"且下界不大于零，均拒绝。其余情况下，下界大于零，或每解成本至少降低 "
        f"{config.min_cost_reduction_for_ship:.0%} 且下界不低于负噪声带，才合入。"
    )
    for key, body in tables.items():
        start, end = f"<!-- {key} -->", f"<!-- /{key} -->"
        if template.count(start) != 1 or template.count(end) != 1:
            raise ValueError(f"Expected one report section: {key}")
        before, _, rest = template.partition(start)
        template = before + start + "\n" + body + "\n" + end + rest.partition(end)[2]
    return template


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail on stale results without writing")
    args = parser.parse_args()
    current = REPORT.read_text(encoding="utf-8")
    updated = render_report(current)
    if args.check:
        if current != updated:
            raise SystemExit("Stale report. Run python -m scripts.replay_verdicts")
        print("Verified docs/replay-verdicts.md against archived trials and traces.")
    else:
        REPORT.write_text(updated, encoding="utf-8")


if __name__ == "__main__":
    main()
