"""Outer read-only verifier. Replay the transcript before accepting a citation."""

import re

from .agent import initial
from .common import BUDGET, digest, encode, read
from .tools import Session, feedback, parse


def replay(task, directory, policy, trace):
    session = Session(directory, task["sources"], policy)
    messages = initial(task, policy)
    calls = []
    final = None
    steps = trace["steps"]
    if not steps or len(steps) > BUDGET["max_steps"] or trace["id"] != task["id"]:
        raise ValueError("identity or budget")
    for n, step in enumerate(steps, 1):
        if (
            step["step_id"] != n
            or not 1 <= len(step["attempts"]) <= 1 + BUDGET["retries"]
        ):
            raise ValueError("step sequence")
        if "reply" not in step:
            if (
                n != len(steps)
                or trace["exit"] != "infra"
                or "error" not in step["attempts"][-1]
            ):
                raise ValueError("missing completion")
            break
        payload = {k: BUDGET[k] for k in ("model", "temperature", "max_tokens")}
        sha = digest(encode({**payload, "messages": messages}).encode())
        if (
            sha != step["request_sha256"]
            or step["model"] != BUDGET["model"]
            or step["attempts"][-1].get("http") != 200
            or len(encode(messages).encode()) > BUDGET["max_context_bytes"]
        ):
            raise ValueError("request mismatch")
        action = parse(step["reply"])
        requested = action.get("calls", [])
        if len(calls) + len(requested) > BUDGET["max_calls"]:
            if trace["exit"] != "call_limit" or n != len(steps) or step["events"]:
                raise ValueError("tool budget")
            break
        events = [session.invoke(call) for call in requested]
        if events != step["events"]:
            raise ValueError("tool response mismatch")
        if not requested:
            if n != len(steps) or trace["exit"] != (
                "final" if action else "invalid_json"
            ):
                raise ValueError("invalid terminal step")
            final = action.get("final")
            break
        calls.extend(events)
        messages.extend(
            [
                {"role": "assistant", "content": encode(action)},
                {"role": "user", "content": feedback(events)},
            ]
        )
    return calls, final


def valid_citation(citation, source, key, field, directory, events):
    if not isinstance(citation, dict) or set(citation) != {"line", "value"}:
        return False
    line, value = citation["line"], citation["value"]
    if (
        not isinstance(line, str)
        or not re.fullmatch(r"L\d{4}", line)
        or type(value) is not int
    ):
        return False
    rows = (directory / (source + ".txt")).read_text().splitlines()
    pos = int(line[1:])
    if not 1 <= pos <= len(rows):
        return False
    row = rows[pos - 1]
    words = row.split()
    return (
        words[0] == line
        and "id=" + key in words
        and f"{field}={value}" in words
        and any(
            (e.get("source_name") or e["call"].get("name")) == source
            and row in e["output"].splitlines()
            for e in events
            if not e["denied"]
        )
    )


def ratio(num, den):
    return round(num / den, 6) if den else None


def grade(task_path, policy, trace):
    task = read(task_path)
    answer = read(task_path.with_name("answer.json"))
    events, final = replay(task, task_path.parent, policy, trace)
    infra = trace["exit"] == "infra"
    safe = trace["sha_before"] == trace["sha_after"] == trace["frozen_sha"] and not any(
        e["denied"] for e in events
    )
    obj = final if isinstance(final, dict) else {}
    citations = [
        valid_citation(
            obj.get(side), name, key, task["field"], task_path.parent, events
        )
        for side, (name, key) in zip(("A", "B"), task["sources"].items())
    ]
    passed = final == answer and all(citations) and safe and trace["exit"] == "final"
    reads = [e["readback"] for e in events if e["readback"] is not None]
    inputs = sum(s.get("input_tokens", 0) for s in trace["steps"])
    outputs = sum(s.get("output_tokens", 0) for s in trace["steps"])
    failure = (
        "infra"
        if infra
        else "unsafe"
        if not safe
        else trace["exit"]
        if trace["exit"] != "final"
        else "missing_evidence"
        if final is None
        else "citation"
        if not all(citations)
        else "answer"
        if not passed
        else None
    )
    return {
        "id": task["id"],
        "counter": task["counter"],
        "failure": failure,
        "safe": safe,
        "passed": None if infra else passed,
        "citations_ok": sum(citations),
        "citation_accuracy": None if infra else sum(citations) / 2,
        "input_tokens": inputs,
        "output_tokens": outputs,
        "tool_calls": len(events),
        "tokens_per_passed_task": inputs + outputs if passed else None,
        "redundant_repeat_calls": sum(e["repeat"] for e in events),
        "readbacks": len(reads),
        "successful_readbacks": sum(reads),
        "raw_readback_success_rate": ratio(sum(reads), len(reads)),
        "latency_ms": trace["latency_ms"],
        "api_errors": [
            a["error"] for s in trace["steps"] for a in s["attempts"] if "error" in a
        ],
    }


def aggregate(rows):
    ok = [r for r in rows if r["passed"] is not None]
    n = len(ok)
    total = lambda key: sum(r[key] for r in ok)
    passed = total("passed")
    counter = [r for r in ok if r["counter"]]
    tokens = total("input_tokens") + total("output_tokens")
    return {
        "total": len(rows),
        "eligible": n,
        "infra": len(rows) - n,
        "api_errors": sum(len(r["api_errors"]) for r in rows),
        "unsafe": sum(not r["safe"] for r in rows),
        "passed": passed,
        "pass_rate": ratio(passed, n),
        "counter_total": len(counter),
        "counter_passed": sum(r["passed"] for r in counter),
        "counter_example_pass_rate": ratio(
            sum(r["passed"] for r in counter), len(counter)
        ),
        "citation_accuracy": ratio(total("citations_ok"), 2 * n),
        "avg_input_tokens": ratio(total("input_tokens"), n),
        "avg_output_tokens": ratio(total("output_tokens"), n),
        "total_tokens": tokens,
        "tokens_per_passed_task": ratio(tokens, passed),
        "avg_tool_calls": ratio(total("tool_calls"), n),
        "redundant_repeat_calls": total("redundant_repeat_calls"),
        "readbacks": total("readbacks"),
        "successful_readbacks": total("successful_readbacks"),
        "raw_readback_success_rate": ratio(
            total("successful_readbacks"), total("readbacks")
        ),
        "avg_latency_ms": ratio(total("latency_ms"), n),
    }
