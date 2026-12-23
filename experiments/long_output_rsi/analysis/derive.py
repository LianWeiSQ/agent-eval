"""Post-run descriptive analysis. Never imported by the optimizer or verifier."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from ..common import FIXTURES, ROOT, read, save
from ..run import sha
from ..tools import parse
from ..verifier import valid_citation

CATEGORIES = (
    "Infra Error",
    "Context Truncation Loss",
    "Redundant Tool Loop",
    "Hallucinated Citation",
    "Other",
)


def explain(directory, trace, row):
    task = read(directory / "task.json")
    answer = read(directory / "answer.json")
    steps = trace["steps"]
    events = [(step["step_id"], event) for step in steps for event in step["events"]]
    final = parse(steps[-1].get("reply", "")).get("final")
    omissions, restored, invalid = [], [], []
    for side, (name, key) in zip(("A", "B"), task["sources"].items(), strict=True):
        source = (directory / (name + ".txt")).read_text().splitlines()
        line = answer[side]["line"]
        raw = source[int(line[1:]) - 1]
        relevant = [
            (step, e)
            for step, e in events
            if not e["denied"]
            and (e.get("source_name") or e["call"].get("name")) == name
        ]
        missing = [
            step
            for step, e in relevant
            if "source" in e and raw not in e["output"].splitlines()
        ]
        recovered = [
            step
            for step, e in relevant
            if e["readback"] and raw in e["output"].splitlines()
        ]
        if missing:
            rec = {"side": side, "name": name, "line": line, "step_id": missing[0]}
            if recovered:
                restored.append({**rec, "recovered_step_id": recovered[0]})
            else:
                omissions.append(rec)
        if (
            isinstance(final, dict)
            and isinstance(final.get(side), dict)
            and "line" in final[side]
            and not valid_citation(
                final[side], name, key, task["field"], directory, [e for _, e in events]
            )
        ):
            invalid.append(side)
    repeated = [n for n, e in events if e["repeat"]]
    api_errors = [
        s["step_id"] for s in steps if any("error" in x for x in s["attempts"])
    ]
    category = None
    at = steps[-1]["step_id"]
    if row["passed"] is None:
        category = "Infra Error"
    elif not row["passed"]:
        if invalid:
            category = "Hallucinated Citation"
        elif repeated:
            category, at = "Redundant Tool Loop", repeated[0]
        elif omissions and row["failure"] == "missing_evidence":
            category, at = "Context Truncation Loss", omissions[0]["step_id"]
        else:
            category = "Other"
    return {
        "id": row["id"],
        "failure": category,
        "failure_step_id": at if category else None,
        "terminal_step_id": steps[-1]["step_id"],
        "omitted_unrecovered": omissions,
        "recovered": restored,
        "invalid_citation_sides": invalid,
        "repeated_steps": repeated,
        "transport_error_steps": api_errors,
    }


def dominates(x, y):
    # Higher pass@1, lower tokens/solved task, lower mean latency.
    def point(m):
        cost = m["tokens_per_passed_task"]
        return (
            -m["pass_rate"],
            cost if cost is not None else float("inf"),
            m["avg_latency_ms"],
        )

    a, b = point(x), point(y)
    return a != b and all(val <= other for val, other in zip(a, b, strict=True))


def analyze(out):
    checks = read(out / "checksums.json")
    summary = read(out / "summary.json")
    if sha(summary) != checks["summary.json"]:
        raise ValueError("summary mismatch")
    result = {"summary_sha256": sha(summary), "splits": {}}
    for split, runs in summary["runs"].items():
        panels = {}
        result["splits"][split] = panels
        for version, run in runs.items():
            m = run["metrics"]
            errors = Counter(dict.fromkeys(CATEGORIES, 0))
            tasks = []
            step_ms = defaultdict(int)
            tools = Counter()
            appended = 0
            for row in run["tasks"]:
                key = f"{split}/{version}/{row['id']}.json"
                trace = read(out / key)
                if sha(trace) != checks[key]:
                    raise ValueError("trace mismatch")
                rec = explain(FIXTURES / split / row["id"], trace, row)
                if rec["failure"]:
                    errors[rec["failure"]] += 1
                tasks.append(rec)
                for step in trace["steps"]:
                    step_ms[step["step_id"]] += sum(
                        a.get("latency_ms", 0) for a in step["attempts"]
                    )
                    tools.update(event["call"]["tool"] for event in step["events"])
                    if step["events"]:
                        reply = step["reply"].strip()
                        if json.JSONDecoder().raw_decode(reply)[1] < len(reply):
                            appended += 1
            improvements = {}
            for other, comparison in runs.items():
                if other == version:
                    continue
                pairs = list(zip(run["tasks"], comparison["tasks"], strict=True))
                if any(left["id"] != right["id"] for left, right in pairs):
                    raise ValueError("unpaired tasks")
                eligible = [
                    (a, b)
                    for a, b in pairs
                    if a["passed"] is not None and b["passed"] is not None
                ]
                improvements[other] = {
                    "gained": [
                        a["id"] for a, b in eligible if a["passed"] and not b["passed"]
                    ],
                    "lost": [
                        a["id"] for a, b in eligible if b["passed"] and not a["passed"]
                    ],
                }
            dominators = [k for k, v in runs.items() if dominates(v["metrics"], m)]
            panels[version] = {
                "pass@1": m["pass_rate"],
                "counter_pass@1": m["counter_example_pass_rate"],
                "cost_per_solved_task": m["tokens_per_passed_task"],
                "mean_ms": m["avg_latency_ms"],
                "median_ms": median(r["latency_ms"] for r in run["tasks"]),
                "mean_api_ms_per_assigned_task_by_step": {
                    str(k): v / m["total"] for k, v in step_ms.items()
                },
                "mean_non_api_ms": round(
                    mean(r["latency_ms"] for r in run["tasks"])
                    - sum(step_ms.values()) / m["total"],
                    3,
                ),
                "tool_calls_by_type": tools,
                "ignored_trailing_blocks": appended,
                "pareto_frontier": not dominators,
                "dominated_by": dominators,
                "paired": improvements,
                "failure_taxonomy": errors,
                "tasks": tasks,
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "evidence")
    args = parser.parse_args()
    save(args.out / "analysis.json", analyze(args.out))
