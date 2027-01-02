"""Offline conversion of OTLP/flat GenAI spans and external JSONL into 2.1 turns."""
from __future__ import annotations

import json
import math
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from .attribution import ERROR_CLASSES
from .trajectory import checked_external_path, standard_trajectory


def _objects(value) -> list[dict]:
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError("Expected a list of objects")
    return value


def _first(row: dict, *names: str, default=None):
    return next((row[k] for k in names if row.get(k) is not None), default)


def _number(value, *, integer=False):
    if value is None:
        return None
    if isinstance(value, str) and value.isascii() and value.isdigit():
        value = int(value)
    if (type(value) not in (int, float) or not math.isfinite(value) or value < 0
            or (integer and type(value) is not int)):
        raise ValueError("Expected nonnegative numeric usage or timestamp")
    return value


def _attributes(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    attrs = {}
    for item in _objects(raw):
        key, value = item.get("key"), item.get("value")
        if not isinstance(key, str) or not isinstance(value, dict):
            raise ValueError("Invalid OTLP attribute")
        attrs[key] = _first(value, "stringValue", "intValue", "doubleValue", "boolValue")
    return attrs


def _spans(data):
    if isinstance(data, dict) and "resourceSpans" in data:
        for resource in _objects(data["resourceSpans"]):
            attrs = _attributes(resource.get("resource", {}).get("attributes", []))
            for scope in _objects(resource.get("scopeSpans")):
                for span in _objects(scope.get("spans")):
                    if not span:
                        raise ValueError("Expected a nonempty OTLP span")
                    yield span, attrs
    else:
        if isinstance(data, dict) and "spans" in data:
            data = data["spans"]
        for span in _objects(data if isinstance(data, list) else [data]):
            if not _looks_like_span(span):
                raise ValueError("Expected a GenAI span")
            yield span, {}


def _looks_like_span(row: dict) -> bool:
    if row.keys() & {"resourceSpans", "spans", "traceId", "spanId", "startTimeUnixNano"}:
        return True
    if "attributes" in row:
        if "name" in row or "trace_id" in row:
            return True
        return any(k.startswith("gen_ai.") for k in _attributes(row["attributes"]))
    return any(k.startswith("gen_ai.") for k in row)


def _otel_event(span: dict, attrs: dict) -> dict:
    op = attrs.get("gen_ai.operation.name") or span.get("name", "")
    name, call = attrs.get("gen_ai.tool.name"), attrs.get("gen_ai.tool.call.id")
    tool = bool(name or call or str(op).startswith(("execute_tool", "gen_ai.tool")))
    start = _number(_first(span, "startTimeUnixNano", "start_time_unix_nano", "timeUnixNano"), integer=True)
    end = _number(_first(span, "endTimeUnixNano", "end_time_unix_nano"), integer=True)
    duration = (end - start) / 1e9 if start is not None and end is not None else None
    status = span.get("status")
    code = status.get("code") if isinstance(status, dict) else status
    if isinstance(code, str):
        code = code.upper()
    error = _first(attrs, "error_class", "gen_ai.tool.error_class", "error.type", "exception.type",
                   "gen_ai.tool.error.type")
    failed = bool(error or code in (2, "2", "ERROR", "STATUS_CODE_ERROR"))
    return {
        "kind": "tool_call" if tool else "assistant_message", "operation": op,
        "model_id": _first(attrs, "gen_ai.response.model", "gen_ai.request.model"),
        "provider": _first(attrs, "gen_ai.provider.name", "gen_ai.system"),
        "usage": {
            "input_tokens": _first(attrs, "gen_ai.usage.input_tokens", "gen_ai.usage.prompt_tokens"),
            "output_tokens": _first(attrs, "gen_ai.usage.output_tokens", "gen_ai.usage.completion_tokens"),
            "total_tokens": attrs.get("gen_ai.usage.total_tokens"),
        },
        "_start": start, "_end": end, "duration_s": duration,
        "tool_name": name, "tool_call_id": call,
        "arguments": _first(attrs, "gen_ai.tool.call.arguments", "gen_ai.tool.arguments"),
        "output": _first(attrs, "gen_ai.tool.call.result", "gen_ai.tool.result"),
        "status": "failed" if failed else ("completed" if code in (1, "1", "OK", "STATUS_CODE_OK") else None),
        "error_class": error, "is_error": failed,
    }


def _otel_groups(data):
    groups = defaultdict(list)
    for index, (span, resource) in enumerate(_spans(data)):
        attrs = {**resource, **span, **_attributes(span.get("attributes", []))}
        session = _first(attrs, "traceId", "trace_id", "gen_ai.conversation.id", "gen_ai.session.id",
                         "session.id", "session_id")
        rows = groups[session or index]
        rows.append({**_otel_event(span, attrs), "session_id": session,
                     "task_id": _first(attrs, "task.id", "task_id")})
        for event in _objects(span.get("events", [])):
            rows.append(_otel_event(event, {**event, **_attributes(event.get("attributes", []))}))
    for rows in groups.values():
        # Wall time of overlapping parent/child spans is the interval, not their sum.
        rows.sort(key=lambda row: row["_start"] if row["_start"] is not None else math.inf)
        yield rows


def _jsonl_groups(raw: str):
    groups = defaultdict(list)
    for index, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            raise ValueError(f"Invalid JSON on line {index}") from None
        if not isinstance(row, dict) or not row.keys() & {
            "session_id", "task_id", "turn_id", "messages", "steps", "tool_calls", "tool_results",
            "role", "kind", "type", "event", "tool_name", "call_id", "usage", "tokens", "status", "stop_reason",
        }:
            raise ValueError(f"Expected a trajectory object on line {index}")
        identity = tuple(row.get(k) for k in ("session_id", "task_id", "turn_id"))
        groups[identity if any(identity) else index].append(row)
    yield from groups.values()


def _events(row: dict, kind=None):
    role = _first(row, "kind", "role", "type", "event", default=kind)
    if role or row.get("tool_name") or row.get("call_id"):
        yield row, role
    for key, child_kind in (("messages", "message"), ("steps", "step"),
                            ("tool_calls", "tool_call"), ("tool_results", "tool_result")):
        if key in row:
            for child in _objects(row[key]):
                yield from _events(child, child_kind)


def _tool_error(row: dict) -> str | None:
    cls = row.get("error_class")
    if cls in ERROR_CLASSES:
        return cls
    if cls in ("TimeoutError", "timeout") or row.get("status") in ("timeout", "timed_out"):
        return "env.timeout"
    if cls or row.get("is_error") or row.get("error") or row.get("status") in ("failed", "error"):
        return "unknown"
    return None


def _steps(rows: list[dict]) -> list[dict]:
    steps, calls = [], {}
    for row in rows:
        for event, role in _events(row):
            tool = role in ("tool", "tool_call", "tool_result", "function", "function_call") or any(
                event.get(k) for k in ("tool_name", "call_id", "tool_call_id")
            )
            duration = _number(event.get("duration_ms"))
            seconds = _first(event, "duration_s", "duration_sec", "duration")
            if duration is None and seconds is not None:
                duration = _number(seconds) * 1000
            step = {
                "index": len(steps) + 1, "turn": event.get("turn"), "attempt": event.get("attempt"),
                "kind": "tool_call" if tool else ("assistant_message" if role == "assistant" else role),
                "operation": event.get("operation"), "duration_ms": duration,
                "text": _first(event, "text", "content", default="") if not tool else "",
                "tool_name": None, "arguments": {}, "output": "", "is_error": bool(event.get("is_error")),
            }
            if tool:
                function = event.get("function") or {}
                call = _first(event, "tool_call_id", "call_id", "id")
                args = _first(event, "arguments", "input", default=function.get("arguments", {}))
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {"raw": args}
                result = event.get("tool_result") or {}
                cls = _tool_error(result) or _tool_error(event)
                step.update(
                    tool_call_id=call, tool_name=_first(event, "tool_name", "name", default=function.get("name")),
                    arguments=args, output=_first(event, "output", "result", "content", default=""),
                    error_class=cls, is_error=cls is not None,
                )
                if call and call in calls:
                    previous = calls[call]
                    for key in ("tool_name", "arguments", "output", "error_class", "is_error", "duration_ms"):
                        if step[key] or previous[key] is None:
                            previous[key] = step[key]
                    continue
                if call:
                    calls[call] = step
            steps.append(step)
    return steps


def _measurements(rows: list[dict]):
    for row in rows:
        yield row
        # Some exports report token increments only on assistant messages or steps.
        # A turn-level total already includes these increments.
        if not row.keys() & {"tokens", "usage", "total_tokens", "input_tokens", "output_tokens"}:
            for event, _ in _events(row):
                if event is not row and ("usage" in event or "tokens" in event):
                    yield {"usage": event.get("usage"), "tokens": event.get("tokens")}


def _usage(rows: list[dict], tools: list[dict]) -> dict:
    totals = Counter()
    for row in _measurements(rows):
        tokens = row.get("tokens")
        nested = {**(tokens if isinstance(tokens, dict) else {}), **(row.get("usage") or {})}
        usage = {**row, **nested}
        tin = _number(_first(usage, "input_tokens", "prompt_tokens", default=nested.get("input")), integer=True)
        tout = _number(_first(usage, "output_tokens", "completion_tokens", default=nested.get("output")), integer=True)
        fallback = nested.get("total") if isinstance(tokens, dict) or tokens is None else tokens
        total = _number(_first(usage, "total_tokens", default=fallback), integer=True)
        if total is None and tin is not None and tout is not None:
            total = tin + tout
        duration = _number(_first(usage, "duration_s", "duration_sec", "duration"))
        if duration is None and usage.get("duration_ms") is not None:
            duration = _number(usage["duration_ms"]) / 1000
        for key, value in {
            "input_tokens": tin, "output_tokens": tout, "total_tokens": total,
            "cached_input_tokens": _number(usage.get("cached_input_tokens"), integer=True),
            "reasoning_tokens": _number(usage.get("reasoning_tokens"), integer=True),
            "estimated_cost": _number(_first(usage, "cost", "estimated_cost")),
            "duration_s": duration,
        }.items():
            if value is not None:
                totals[key] += value
    spans = [r for r in rows if r.get("_start") is not None and r.get("_end") is not None]
    if spans:
        totals["duration_s"] = (max(r["_end"] for r in spans) - min(r["_start"] for r in spans)) / 1e9
    return {
        **{k: totals.get(k) for k in ("input_tokens", "output_tokens", "total_tokens", "duration_s",
                                     "cached_input_tokens", "reasoning_tokens", "estimated_cost")},
        "tool_calls": len(tools), "tool_counts": dict(Counter(t["tool_name"] for t in tools if t["tool_name"])),
    }


def _record(rows: list[dict], source: str) -> dict:
    def latest(*keys, default=""):
        return next((v for row in reversed(rows) if (v := _first(row, *keys)) is not None), default)

    steps = _steps(rows)
    tools = [s for s in steps if s["kind"] == "tool_call"]
    counts = Counter(t["error_class"] for t in tools if t["error_class"])
    kernel = latest("kernel_protection", default={})
    for key, count in kernel.get("tool_error_classes", {}).items():
        if key in ERROR_CLASSES and type(count) is int and count > 0:
            counts[key] = max(counts[key], count)
    fingerprint = kernel.get("harness_config_sha256") or latest("harness_config_sha256")
    summary = kernel.get("harness_config_summary", latest("harness_config_summary"))
    status = latest("stop_reason", "status", default=None)
    timed_out = status in ("timeout", "timed_out")
    if source == "otel" and any(row["status"] == "failed" for row in rows):
        status = "failed"
    if status in ("ok", "success", "succeeded"):
        status = "completed"
    elif status in ("failed", "error", "timeout", "timed_out"):
        status = "failed"
    elif status not in ("completed", "cancelled", "step_budget_exhausted", "output_truncated",
                        "closeout_artifacts_missing", "hook_veto_exhausted"):
        status = None
    record = standard_trajectory({
        "schema_version": "2.1", "engine_type": latest("engine_type"), "metadata": {"import_format": source},
        "session_id": latest("session_id"), "task_id": latest("task_id"), "turn_id": latest("turn_id"),
        "model_id": latest("model_id", "model"), "provider": latest("provider"),
        "snapshot_version": latest("snapshot_version"), "stop_reason": status,
        "timed_out": True if timed_out else None,
        "steps": steps, "usage": _usage(rows, tools),
        "tool_results": [{"call_id": t["tool_call_id"], "name": t["tool_name"], "is_error": t["is_error"],
                          "error_class": t["error_class"], "step": t["index"]} for t in tools],
        "final_text": latest("final_text", default=next(
            (s["text"] for s in reversed(steps) if s["kind"] == "assistant_message" and s["text"]), "")),
        "errors": [r["error"] for r in rows if r.get("error")],
        "lineage": {"domain_scope": None},
        "kernel_protection": {
            "harness_config_sha256": fingerprint if re.fullmatch("[0-9a-fA-F]{64}", fingerprint) else "",
            "harness_config_summary": summary if isinstance(summary, dict) else {},
            "tool_error_classes": dict(counts),
        },
    })
    if not status:
        record["stop_reason"] = None  # The native normalizer defaults absent status to completed.
    return record


def import_trajectories(source: Path, target: Path, fmt: str = "auto") -> str:
    if fmt not in ("auto", "otel", "jsonl"):
        raise ValueError("Expected auto, otel or jsonl format")
    source, target = checked_external_path(source), checked_external_path(target)
    if not source.is_file() or target == source:
        raise ValueError("Expected an input file and a distinct output path")
    raw = source.read_text(encoding="utf-8")
    if fmt in ("auto", "otel"):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            if fmt == "otel":
                raise ValueError("Invalid OTel JSON") from None
            fmt = "jsonl"
        else:
            if fmt == "auto":
                fmt = "otel" if isinstance(data, list) or isinstance(data, dict) and _looks_like_span(data) else "jsonl"
    groups = _otel_groups(data) if fmt == "otel" else _jsonl_groups(raw)
    missing = Counter()
    lines = []
    for group in groups:
        record = _record(group, fmt)
        for prefix, fields in {
            "": ("session_id", "task_id", "turn_id", "engine_type", "model_id", "provider", "snapshot_version",
                 "stop_reason", "final_text"),
            "usage": ("input_tokens", "output_tokens", "total_tokens", "duration_s", "estimated_cost",
                      "cached_input_tokens", "reasoning_tokens"),
            "kernel_protection": ("harness_config_sha256", "harness_config_summary"),
        }.items():
            for key in fields:
                if (record[prefix] if prefix else record)[key] in (None, "", {}):
                    missing[f"{prefix}.{key}" if prefix else key] += 1
        missing["error_class (unknown)"] += record["kernel_protection"]["tool_error_classes"].get("unknown", 0)
        lines.append(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    if not lines:
        raise ValueError("No trajectory records found")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        output = Path(tmp) / "trajectory.jsonl"
        output.write_text("".join(lines), encoding="utf-8")
        output.replace(target)
    gaps = ", ".join(f"{k} ({v})" for k, v in missing.items() if v)
    return (f"Imported {len(lines)} StandardTrajectory 2.1 records ({fmt}).\n"
            "Mapping: trace/session → session_id, model → model_id, spans/events → steps, "
            "tokens/time → usage, tool failures → kernel_protection.tool_error_classes.\n"
            f"Unmapped or missing (empty unless noted): {gaps or 'none'}.")
