"""Plan and confirm a paired evaluation, then publish the AE-2 verdict and evidence."""

from __future__ import annotations

import json
import tempfile
from argparse import Namespace
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .common import canonical_json, redact
from .engine_adapters import ENGINE_ADAPTERS
from .gate_trials import CATEGORIES, execute_trial, load_snapshot, load_tasks, token_estimate
from .html_report import render_report
from .verdict import TrialRecord, evaluate_verdict


ARMS = ("baseline", "candidate")


def _confirm(args: Namespace, tasks: list[dict], snapshots: dict, schedule: dict) -> dict:
    calls = len(tasks) * sum(schedule.values())
    tokens = sum(token_estimate(args.agent, snapshots[a], tasks, n) for a, n in schedule.items())
    print(
        f"Budget ({args.agent}): {len(tasks)} tasks × ({schedule['baseline']} baseline + "
        f"{schedule['candidate']} candidate) = {calls} estimated calls, {tokens} estimated tokens."
        + (" Offline mock, no external calls." if args.agent == "mock" else " Each trial may use multiple model turns."),
        flush=True,
    )
    if not args.yes:
        try:
            answer = input("Proceed? [y/N] ")
        except (EOFError, OSError):
            answer = ""
        if answer.strip().lower() not in ("y", "yes"):
            raise ValueError("Cancelled before execution.")
    return {"estimated_calls": calls, "estimated_tokens": tokens}


def _summarize(rows: list[TrialRecord]) -> dict:
    n = len(rows)
    return {
        "runs": n, "solved": sum(r.solved for r in rows),
        "p2p_passed": sum(r.p2p_passed for r in rows),
        "p2p_failed": sum(r.p2p_failed for r in rows),
        "p2p_ungradable": sum(r.p2p_ungradable for r in rows),
        "mean_tokens": sum(r.tokens for r in rows) / n,
        "mean_duration": sum(r.duration for r in rows) / n,
    }


def _task_diff(task: dict, pair: dict) -> dict:
    b, c = (_summarize(pair[arm]) for arm in ARMS)
    delta = c["solved"] * b["runs"] - b["solved"] * c["runs"]
    if not all(r.gradable for rows in pair.values() for r in rows):
        status = "excluded"
    elif delta:
        status = "improved" if delta > 0 else "regressed"
    else:
        status = "unchanged"
    return {
        "task_id": task["id"], "split": pair["baseline"][0].split, "source_split": task["split"],
        "result": status, "baseline": b, "candidate": c,
        "tokens_delta": c["mean_tokens"] - b["mean_tokens"],
        "duration_delta": c["mean_duration"] - b["mean_duration"],
    }


def _config_diff(summaries: dict) -> list[dict]:
    b, c = (summaries[a] for a in ARMS)
    if b is None or c is None:
        return []
    # Preserve the difference between a missing key and a literal JSON null.
    return [
        {"key": k, **{arm: s[k] for arm, s in summaries.items() if k in s}}
        for k in sorted(b.keys() | c.keys())
        if k not in b or k not in c or canonical_json(b[k]) != canonical_json(c[k])
    ]


def _publish(out: Path, report: dict) -> None:
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        html = Path(tmp) / "report.html"
        verdict = Path(tmp) / "verdict.json"
        verdict.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        html.write_text(render_report(report), encoding="utf-8")
        for path in (html, verdict):
            path.replace(out / path.name)
            print(out / path.name)


def run_gate(args: Namespace) -> int:
    if args.runs < 1 or args.aa_runs < 0:
        raise ValueError("--runs must be positive and --aa-runs must be nonnegative")
    if not args.agent.startswith("script:") and args.agent not in ("mock", *ENGINE_ADAPTERS):
        raise ValueError("Expected mock, a registered agent, or script:<path>")
    snapshots = {a: load_snapshot(getattr(args, a), args.agent) for a in ARMS}
    tasks = load_tasks(args.suite, args.agent, args.data_dir)
    schedule = {"baseline": args.runs + args.aa_runs, "candidate": args.runs}
    budget = _confirm(args, tasks, snapshots, schedule)
    args.report.mkdir(parents=True, exist_ok=True)

    records, trials, differences = [], [], []
    failures = Counter()
    summaries = {}
    totals = {}
    for task in tasks:
        pair = {a: [] for a in ARMS}
        for index in range(schedule["baseline"]):
            for arm, runs in schedule.items():
                if index >= runs:
                    continue
                record, labels, summary = execute_trial(
                    args.agent, snapshots[arm], task, arm, index, args.data_dir,
                )
                records.append(record)
                pair[arm].append(record)
                trials.append({**asdict(record), **labels})
                if labels["failure_category"]:
                    failures[labels["failure_category"]] += 1
                if summary is not None:
                    if arm in summaries and summaries[arm] != summary:
                        raise ValueError(f"Inconsistent harness_config_summary for {arm}")
                    summaries[arm] = summary
        differences.append(_task_diff(task, pair))

    verdict = evaluate_verdict(records)
    for arm in ARMS:
        rows = [r for r in records if r.arm == arm]
        totals[arm] = {
            "tokens": sum(r.tokens for r in rows),
            "cost": sum(r.cost for r in rows) if all(r.cost is not None for r in rows) else None,
        }
        summaries.setdefault(arm, redact(snapshots[arm].get("harness_config_summary")))
    report = {
        **verdict.to_dict(),
        "run": {
            "agent": args.agent, "suite": args.suite, "task_count": len(tasks),
            "baseline": args.baseline, "candidate": args.candidate,
            "runs": args.runs, "aa_runs": args.aa_runs, "schedule": schedule, **budget,
        },
        "tasks": differences, "trials": trials, "totals": totals,
        "failure_distribution": {
            k: {"count": failures[k], "ratio": failures[k] / failures.total() if failures else 0}
            for k in CATEGORIES
        },
        "harness_config_summary": summaries, "config_diff": _config_diff(summaries),
    }
    _publish(args.report, report)
    print(f"{verdict.decision} (exit {verdict.exit_code})")
    return verdict.exit_code
