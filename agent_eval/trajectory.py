"""多引擎统一轨迹协议 (StandardTrajectory 2.0 / 2.1)。

将 Pi (`--mode json`)、DeepSeek Harness (`session.jsonl`) 与 Codex (`codex exec --json`)
的事件流统一归一化为清爽、紧凑、可并排对比的 `StandardTrajectory` 结构。
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .common import redact
from .dsh_trajectory import load_session_trajectories, parse_session_jsonl
from .openharness_bundle import MAX_BUNDLES_PER_LIBRARY, MAX_INHERITANCE_DEPTH, _sensitive


MAX_TOOL_OUTPUT_CHARS = 6000
MAX_THOUGHT_CHARS = 3000
HOOK_TELEMETRY = {
    "lifecycle_hooks_registered": list, "hooks_triggered": list, "hook_scopes_triggered": list,
    "hook_pre_tool_blocks": int, "hook_post_tool_warnings": int, "hook_before_finish_vetoes": int,
    "hook_runtime_errors": int, "hook_veto_exhausted": bool,
}
TEST_CMD_RE = re.compile(r"\b(pytest|py\.test|unittest|tox|runtests)\b")


ROUTING_TELEMETRY = {
    "routed_bundle_sha256": str, "inheritance_chain_sha256s": list, "route_reason": str,
    "ood_fallback_to_base": bool, "quarantined_skipped_sha256s": list,
}


def checked_external_path(path: Path) -> Path:
    """Reject credential paths before opening external inputs, including symlink targets."""
    def check(candidate: Path) -> None:
        parts = {part.lower() for part in candidate.parts}
        if (_sensitive(candidate.as_posix()) or parts & {".pi", ".ssh", ".aws", ".gnupg", "credentials.json"}
                or any(p.startswith(".credentials") or (p.startswith("auth.") and p.endswith(".json"))
                       for p in parts)):
            raise ValueError("Refusing a sensitive file path")

    check(path)
    resolved = path.expanduser().resolve()
    check(resolved)
    return resolved


def _check_routing(row: dict, snapshot: dict) -> tuple[str, str | None]:
    trace = row.get("routing")
    if not isinstance(trace, dict) or trace != snapshot.get("routing"):
        raise ValueError("Inconsistent OpenHarness routing")
    kernels = (row["kernel_protection"], snapshot["kernel_protection"])
    for key, kind in ROUTING_TELEMETRY.items():
        if any(type(obj.get(key)) is not kind or obj[key] != trace.get(key)
               for obj in (trace, snapshot["routing"], *kernels)):
            raise ValueError(f"Inconsistent OpenHarness {key}")
    chain, skipped = trace["inheritance_chain_sha256s"], trace["quarantined_skipped_sha256s"]
    if (not 1 <= len(chain) <= MAX_INHERITANCE_DEPTH + 1 or len(chain) + len(skipped) > MAX_BUNDLES_PER_LIBRARY
            or any(not isinstance(s, str) or not re.fullmatch("[0-9a-f]{64}", s) for s in chain + skipped)
            or len(set(chain + skipped)) != len(chain + skipped) or trace["routed_bundle_sha256"] != chain[-1]):
        raise ValueError("Invalid OpenHarness routing ancestry")
    parent = chain[-2] if len(chain) > 1 else None
    scope = row["lineage"].get("domain_scope")
    if (trace.get("effective_domain_scope") != scope or any(
            obj.get("active_bundle_sha256") != chain[-1] or obj.get("parent_sha256") != parent
            or obj.get("domain_scope") != scope for obj in kernels)):
        raise ValueError("Inconsistent OpenHarness routed lineage")
    reason = trace["route_reason"]
    if parent is None:
        expected = "quarantine_fallback_to_base" if skipped else "ood_fallback_to_base"
        valid_reason = scope == "global" and reason == expected
    else:
        valid_reason = reason == "matched_subclass" or (skipped and reason == "quarantine_fallback_to_ancestor")
    if not valid_reason or trace["ood_fallback_to_base"] != (reason == "ood_fallback_to_base"):
        raise ValueError("Invalid OpenHarness routing fallback")
    return chain[-1], parent


def read_stateful_turn(path: Path, snapshot: dict, *, session_id: str, active_sha: str | None,
                       parent_sha: str | None, domain_scope: str, allow_routed: bool = False) -> dict:
    """Cross-check durable 2.0 or 2.1 evidence against the sidecar before grading a native episode."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing OpenHarness trajectory")
    last = ""
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                last = line
    row = json.loads(last)
    if (row.get("schema_version") not in ("2.0", "2.1") or row.get("engine_type") != "openharness"
            or row.get("session_id") != session_id or row.get("turn_id") != snapshot["turn_id"]):
        raise ValueError("Unexpected OpenHarness trajectory identity")
    lineage = row["lineage"]
    if allow_routed:
        active, parent = _check_routing(row, snapshot)
        if (active_sha is not None or parent_sha is not None) and (active, parent) != (active_sha, parent_sha):
            raise ValueError("Unexpected routed bundle or parent")
        active_sha, parent_sha = active, parent
    if (lineage.get("active_bundle_sha256") != active_sha or lineage.get("parent_sha256") != parent_sha
            or lineage.get("domain_scope") != domain_scope):
        raise ValueError("Unexpected OpenHarness trajectory lineage")
    watchdog, kernel = row["watchdog"], row["kernel_protection"]
    if (watchdog != snapshot["watchdog"] or type(watchdog.get("degradation_detected")) is not bool
            or watchdog.get("recommended_rollback_sha256") != (parent_sha if watchdog["degradation_detected"] else None)):
        raise ValueError("Inconsistent OpenHarness watchdog")
    if not re.fullmatch("[0-9a-f]{64}", kernel.get("tools_sha256") or ""):
        raise ValueError("Missing OpenHarness tool fingerprint")
    for key in ("tools_sha256", "synthesized_tools_registered", "synthesized_tools_invoked",
                "synthesized_tool_scopes_invoked", "custom_tool_failures", "recalled_experiences"):
        if kernel.get(key) != snapshot["kernel_protection"].get(key):
            raise ValueError(f"Inconsistent OpenHarness {key}")
    for key, kind in HOOK_TELEMETRY.items():
        actual = kernel.get(key, kind())
        reported = snapshot["kernel_protection"].get(key, kind())
        if (type(actual) is not kind or type(reported) is not kind or actual != reported
                or (kind is int and not 0 <= actual < 2**64)
                or (kind is list and any(not isinstance(item, str) for item in actual))):
            raise ValueError(f"Inconsistent OpenHarness {key}")
    exhausted = kernel.get("hook_veto_exhausted", False)
    if (exhausted != (row.get("stop_reason") == "hook_veto_exhausted")
            or ("stop_reason" in snapshot and exhausted != (snapshot["stop_reason"] == "hook_veto_exhausted"))):
        raise ValueError("Inconsistent OpenHarness hook stop reason")
    lineage.setdefault("recalled_experiences", kernel.get("recalled_experiences", []))
    return standard_trajectory(row)


def standard_trajectory(data: dict) -> dict:
    """Normalize required 2.0 fields, preserve 2.1 extensions and redact the whole event."""
    usage = data["usage"]
    usage.setdefault("cached_input_tokens", usage.get("cache_read_tokens", 0))
    usage.setdefault("reasoning_tokens", 0)
    if data.get("stop_reason") not in {
        "completed", "step_budget_exhausted", "output_truncated",
        "closeout_artifacts_missing", "cancelled", "failed", "hook_veto_exhausted",
    }:
        data["stop_reason"] = "failed" if data.get("errors") or data.get("stop_reason") else "completed"
    lineage = data.setdefault("lineage", {})
    lineage.setdefault("active_bundle_sha256", None)
    lineage.setdefault("parent_sha256", None)
    lineage.setdefault("domain_scope", "global")
    lineage.setdefault("recalled_experiences", [])
    return redact(data)


def _truncate_middle(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    omitted = len(text) - limit
    return f"{text[:head]}\n... [中间省略 {omitted} 字符] ...\n{text[-tail:]}"


def _extract_pi_result_text(result_obj: Any) -> str:
    if isinstance(result_obj, str):
        return result_obj
    if isinstance(result_obj, dict):
        sc = result_obj.get("structuredContent")
        if isinstance(sc, dict) and isinstance(sc.get("output"), str) and sc["output"]:
            return sc["output"]
        content = result_obj.get("content")
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text") or ""))
                elif isinstance(block, str):
                    parts.append(block)
            if parts:
                return "\n".join(parts)
    return json.dumps(result_obj, ensure_ascii=False) if result_obj is not None else ""


def parse_pi_jsonl_to_standard_trajectory(
    raw_jsonl: str,
    *,
    model_id: str = "",
    snapshot_version: str = "",
    task_id: str = "",
    duration_s: float = 0.0,
) -> dict[str, Any]:
    """解析 Pi `--print --mode json` 事件流为统一 StandardTrajectory。"""
    steps: list[dict[str, Any]] = []
    pending_tool_steps: dict[str, dict[str, Any]] = {}
    tool_counts: dict[str, int] = {}
    plugin_triggers: dict[str, int] = {}
    plugin_actions: list[dict[str, Any]] = []
    plugin_saved_chars = 0
    commands: list[str] = []
    errors: list[str] = []
    final_text = ""

    input_tokens = 0
    output_tokens = 0
    cache_read_tokens = 0
    cache_write_tokens = 0
    total_tokens = 0
    estimated_cost = 0.0
    turns = 0
    current_attempt = 1

    for raw_line in (raw_jsonl or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        ev_type = str(ev.get("type") or "")

        if ev_type == "attempt_marker":
            current_attempt = int(ev.get("attempt") or (current_attempt + 1))
            if current_attempt > 1:
                steps.append(
                    {
                        "index": len(steps) + 1,
                        "attempt": current_attempt,
                        "turn": turns,
                        "kind": "attempt_retry",
                        "tool_name": None,
                        "arguments": {},
                        "output": "",
                        "is_error": False,
                        "duration_ms": None,
                        "text": f"进入第 {current_attempt} 次尝试（提交前自检触发自动修补）",
                    }
                )
            continue

        # 跳过流式碎片（message_update / tool_execution_update），只保留完整消息与工具调用闭环
        if ev_type in {"message_update", "tool_execution_update"}:
            continue

        if ev_type == "entry_appended":
            entry = ev.get("entry")
            if isinstance(entry, dict) and entry.get("type") in {"custom_message", "custom"}:
                custom_type = str(entry.get("customType") or "")
                details = entry.get("details") if isinstance(entry.get("details"), dict) else {}
                plugin_name = str(details.get("ae_plugin") or custom_type.removeprefix("ae_") or "extension")
                action_name = str(details.get("ae_action") or custom_type or "hook")
                raw_c = entry.get("content")
                if isinstance(raw_c, str):
                    c_text = raw_c
                elif isinstance(raw_c, list):
                    c_text = "\n".join(str(b.get("text") or "") for b in raw_c if isinstance(b, dict))
                else:
                    c_text = ""
                plugin_triggers[plugin_name] = plugin_triggers.get(plugin_name, 0) + 1
                plugin_actions.append({"plugin": plugin_name, "action": action_name, "turn": turns})
                steps.append(
                    {
                        "index": len(steps) + 1,
                        "attempt": current_attempt,
                        "turn": turns,
                        "kind": "plugin_hook",
                        "tool_name": plugin_name,
                        "arguments": redact(details),
                        "output": "",
                        "is_error": False,
                        "duration_ms": None,
                        "text": _truncate_middle(redact(c_text), MAX_THOUGHT_CHARS),
                    }
                )
            continue

        if ev_type == "message_end":
            msg = ev.get("message")
            if not isinstance(msg, dict):
                continue
            if msg.get("role") == "custom":
                custom_type = str(msg.get("customType") or "")
                details = msg.get("details") if isinstance(msg.get("details"), dict) else {}
                plugin_name = str(details.get("ae_plugin") or custom_type.removeprefix("ae_") or "extension")
                action_name = str(details.get("ae_action") or custom_type or "hook")
                raw_c = msg.get("content")
                if isinstance(raw_c, str):
                    c_text = raw_c
                elif isinstance(raw_c, list):
                    c_text = "\n".join(str(b.get("text") or "") for b in raw_c if isinstance(b, dict))
                else:
                    c_text = ""
                plugin_triggers[plugin_name] = plugin_triggers.get(plugin_name, 0) + 1
                plugin_actions.append({"plugin": plugin_name, "action": action_name, "turn": turns})
                steps.append(
                    {
                        "index": len(steps) + 1,
                        "attempt": current_attempt,
                        "turn": turns,
                        "kind": "plugin_hook",
                        "tool_name": plugin_name,
                        "arguments": redact(details),
                        "output": "",
                        "is_error": False,
                        "duration_ms": None,
                        "text": _truncate_middle(redact(c_text), MAX_THOUGHT_CHARS),
                    }
                )
                continue
            if msg.get("role") != "assistant":
                continue
            turns += 1
            usage = msg.get("usage") if isinstance(msg.get("usage"), dict) else {}
            t_in = int(usage.get("input") or 0)
            t_out = int(usage.get("output") or 0)
            t_cr = int(usage.get("cacheRead") or 0)
            t_cw = int(usage.get("cacheWrite") or 0)
            t_tot = int(usage.get("totalTokens") or (t_in + t_out + t_cr + t_cw))
            input_tokens += t_in
            output_tokens += t_out
            cache_read_tokens += t_cr
            cache_write_tokens += t_cw
            total_tokens += t_tot
            cost_obj = usage.get("cost")
            if isinstance(cost_obj, dict):
                estimated_cost += float(cost_obj.get("total") or 0.0)
            elif isinstance(cost_obj, (int, float)):
                estimated_cost += float(cost_obj)

            turn_usage = {
                "input_tokens": t_in,
                "output_tokens": t_out,
                "cache_read_tokens": t_cr,
                "total_tokens": t_tot,
            }

            thought_parts: list[str] = []
            text_parts: list[str] = []
            for block in msg.get("content") or []:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "thinking":
                    th = str(block.get("thinking") or "").strip()
                    if th:
                        thought_parts.append(th)
                elif btype == "text":
                    tx = str(block.get("text") or "").strip()
                    if tx:
                        text_parts.append(tx)
                elif btype in {"toolCall", "tool_call"}:
                    call_id = str(block.get("id") or block.get("toolCallId") or f"call-{len(steps) + 1}")
                    tname = str(block.get("name") or block.get("toolName") or "tool")
                    tool_counts[tname] = tool_counts.get(tname, 0) + 1
                    args = block.get("arguments") if "arguments" in block else block.get("input")
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {"raw": args}
                    if not isinstance(args, dict):
                        args = {"value": args} if args is not None else {}
                    cmd_str = args.get("command") or args.get("cmd")
                    if isinstance(cmd_str, str) and cmd_str.strip():
                        commands.append(cmd_str.strip())

                    if thought_parts:
                        steps.append(
                            {
                                "index": len(steps) + 1,
                                "attempt": current_attempt,
                                "turn": turns,
                                "kind": "assistant_thought",
                                "tool_name": None,
                                "arguments": {},
                                "output": "",
                                "is_error": False,
                                "duration_ms": None,
                                "text": _truncate_middle("\n".join(thought_parts), MAX_THOUGHT_CHARS),
                                "usage": turn_usage,
                            }
                        )
                        thought_parts = []

                    tool_step: dict[str, Any] = {
                        "index": len(steps) + 1,
                        "attempt": current_attempt,
                        "turn": turns,
                        "kind": "tool_call",
                        "tool_call_id": call_id,
                        "tool_name": tname,
                        "arguments": redact(args),
                        "output": "",
                        "is_error": False,
                        "duration_ms": None,
                        "text": "",
                        "usage": turn_usage,
                    }
                    steps.append(tool_step)
                    pending_tool_steps[call_id] = tool_step

            if thought_parts:
                steps.append(
                    {
                        "index": len(steps) + 1,
                        "attempt": current_attempt,
                        "turn": turns,
                        "kind": "assistant_thought",
                        "tool_name": None,
                        "arguments": {},
                        "output": "",
                        "is_error": False,
                        "duration_ms": None,
                        "text": _truncate_middle("\n".join(thought_parts), MAX_THOUGHT_CHARS),
                        "usage": turn_usage,
                    }
                )

            if text_parts:
                joined_text = "\n".join(text_parts)
                final_text = joined_text
                steps.append(
                    {
                        "index": len(steps) + 1,
                        "attempt": current_attempt,
                        "turn": turns,
                        "kind": "assistant_message",
                        "tool_name": None,
                        "arguments": {},
                        "output": "",
                        "is_error": False,
                        "duration_ms": None,
                        "text": _truncate_middle(joined_text, MAX_THOUGHT_CHARS),
                        "usage": turn_usage,
                    }
                )

            if msg.get("stopReason") == "error":
                err_msg = str(msg.get("errorMessage") or msg.get("error") or "模型响应错误")
                errors.append(err_msg)

        elif ev_type == "tool_execution_end":
            call_id = str(ev.get("toolCallId") or "")
            tname = str(ev.get("toolName") or "tool")
            res_obj = ev.get("result")
            raw_res_text = _extract_pi_result_text(res_obj)
            out_text = _truncate_middle(raw_res_text, MAX_TOOL_OUTPUT_CHARS)
            is_err = bool(ev.get("isError", False))
            dur_ms = ev.get("durationMs")

            res_details = res_obj.get("details") if isinstance(res_obj, dict) and isinstance(res_obj.get("details"), dict) else {}
            ae_plug = str(res_details.get("ae_plugin") or "").strip()
            if ae_plug:
                plugin_triggers[ae_plug] = plugin_triggers.get(ae_plug, 0) + 1
                saved_c = int(res_details.get("saved_chars") or 0)
                if saved_c > 0:
                    plugin_saved_chars += saved_c
                plugin_actions.append(
                    {
                        "plugin": ae_plug,
                        "action": str(res_details.get("ae_action") or tname),
                        "turn": turns,
                        "saved_chars": saved_c,
                    }
                )
            else:
                for m in re.finditer(r"\[AE:([a-zA-Z0-9_]+):([a-zA-Z0-9_+]+)\]", raw_res_text):
                    p_name, act_name = m.group(1), m.group(2)
                    plugin_triggers[p_name] = plugin_triggers.get(p_name, 0) + 1
                    plugin_actions.append({"plugin": p_name, "action": act_name, "turn": turns})

            target_step = pending_tool_steps.get(call_id)
            if target_step is not None:
                target_step["output"] = redact(out_text)
                target_step["is_error"] = is_err
                target_step["duration_ms"] = int(dur_ms) if isinstance(dur_ms, (int, float)) else None
                if ae_plug:
                    target_step["ae_plugin"] = ae_plug
            else:
                steps.append(
                    {
                        "index": len(steps) + 1,
                        "attempt": current_attempt,
                        "turn": turns,
                        "kind": "tool_call",
                        "tool_call_id": call_id,
                        "tool_name": tname,
                        "arguments": {},
                        "output": redact(out_text),
                        "is_error": is_err,
                        "duration_ms": int(dur_ms) if isinstance(dur_ms, (int, float)) else None,
                        "text": "",
                    }
                )

    ran_tests = any(bool(TEST_CMD_RE.search(c)) for c in commands)
    return standard_trajectory({
        "schema_version": "2.0",
        "engine_type": "pi",
        "model_id": model_id,
        "snapshot_version": snapshot_version,
        "task_id": task_id,
        "steps": steps,
        "final_text": final_text[:1500],
        "ran_tests": ran_tests,
        "commands": commands[-40:],
        "plugin_triggers": plugin_triggers,
        "plugin_actions": plugin_actions[:60],
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_tokens": cache_read_tokens,
            "cache_write_tokens": cache_write_tokens,
            "total_tokens": total_tokens,
            "estimated_cost": round(estimated_cost, 6),
            "duration_s": duration_s,
            "turns": turns,
            "attempts": current_attempt,
            "tool_calls": sum(tool_counts.values()),
            "tool_counts": tool_counts,
            "plugin_triggers": plugin_triggers,
            "plugin_saved_chars": plugin_saved_chars,
        },
        "errors": errors[:10],
    })


def parse_dsh_sessions_to_standard_trajectory(
    session_root_or_file: Path,
    *,
    model_id: str = "",
    snapshot_version: str = "",
    task_id: str = "",
    duration_s: float = 0.0,
) -> dict[str, Any]:
    """复用本仓 dsh_trajectory.py 将 DeepSeek Harness session.jsonl 映射为统一 StandardTrajectory。"""
    if session_root_or_file.is_file():
        trajectories = [parse_session_jsonl(session_root_or_file)]
    elif session_root_or_file.is_dir():
        trajectories = load_session_trajectories(session_root_or_file)
    else:
        trajectories = []

    steps: list[dict[str, Any]] = []
    pending_calls: dict[str, dict[str, Any]] = {}
    tool_counts: dict[str, int] = {}
    commands: list[str] = []
    input_tokens = 0
    output_tokens = 0
    turns = 0
    final_text = ""

    for traj in trajectories:
        u = traj.get("usage") or {}
        input_tokens += int(u.get("input_tokens") or 0)
        output_tokens += int(u.get("output_tokens") or 0)
        turns += int(u.get("steps") or 0)
        fo = (traj.get("final_output") or {}).get("content")
        if fo:
            final_text = str(fo)

        for ev in traj.get("events") or []:
            etype = ev.get("event_type")
            payload = ev.get("payload") or {}
            if etype == "tool_call":
                cid = str(payload.get("call_id") or f"dsh-{len(steps) + 1}")
                tname = str(payload.get("name") or "tool")
                tool_counts[tname] = tool_counts.get(tname, 0) + 1
                args = payload.get("arguments") if isinstance(payload.get("arguments"), dict) else {"raw": payload.get("arguments")}
                cmd = args.get("command") or args.get("cmd")
                if isinstance(cmd, str):
                    commands.append(cmd)
                step_item = {
                    "index": len(steps) + 1,
                    "attempt": 1,
                    "turn": int(payload.get("step") or len(steps) + 1) if str(payload.get("step") or "").isdigit() else 1,
                    "kind": "tool_call",
                    "tool_call_id": cid,
                    "tool_name": tname,
                    "arguments": redact(args),
                    "output": "",
                    "is_error": False,
                    "duration_ms": None,
                    "text": "",
                }
                steps.append(step_item)
                pending_calls[cid] = step_item
            elif etype == "tool_result":
                cid = str(payload.get("call_id") or "")
                res_val = payload.get("result")
                res_text = res_val if isinstance(res_val, str) else json.dumps(res_val, ensure_ascii=False)
                is_err = bool(payload.get("error"))
                if cid in pending_calls:
                    pending_calls[cid]["output"] = _truncate_middle(redact(res_text), MAX_TOOL_OUTPUT_CHARS)
                    pending_calls[cid]["is_error"] = is_err
            elif etype == "model_response":
                txt = str(payload.get("text") or "").strip()
                if txt:
                    final_text = txt
                    steps.append(
                        {
                            "index": len(steps) + 1,
                            "attempt": 1,
                            "turn": max(1, turns),
                            "kind": "assistant_message",
                            "tool_name": None,
                            "arguments": {},
                            "output": "",
                            "is_error": False,
                            "duration_ms": None,
                            "text": _truncate_middle(txt, MAX_THOUGHT_CHARS),
                        }
                    )

    total_tokens = input_tokens + output_tokens
    return standard_trajectory({
        "schema_version": "2.0",
        "engine_type": "dsh",
        "model_id": model_id,
        "snapshot_version": snapshot_version,
        "task_id": task_id,
        "steps": steps,
        "final_text": final_text[:1500],
        "ran_tests": any(bool(TEST_CMD_RE.search(c)) for c in commands),
        "commands": commands[-40:],
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
            "total_tokens": total_tokens,
            "estimated_cost": 0.0,
            "duration_s": duration_s,
            "turns": max(turns, 1 if steps else 0),
            "attempts": 1,
            "tool_calls": sum(tool_counts.values()),
            "tool_counts": tool_counts,
        },
        "errors": [],
    })


def parse_codex_jsonl_to_standard_trajectory(
    raw_jsonl: str,
    *,
    model_id: str = "",
    snapshot_version: str = "",
    task_id: str = "",
    duration_s: float = 0.0,
) -> dict[str, Any]:
    """将 Codex CLI `codex exec --json` 事件流映射为统一 StandardTrajectory。"""
    steps: list[dict[str, Any]] = []
    tool_counts: dict[str, int] = {}
    commands: list[str] = []
    errors: list[str] = []
    input_tokens = 0
    output_tokens = 0
    cache_read_tokens = 0
    turns = 0
    final_text = ""

    for raw_line in (raw_jsonl or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        ev_type = str(ev.get("type") or "")
        if ev_type == "turn.started":
            turns += 1
        elif ev_type == "turn.completed":
            u = ev.get("usage") if isinstance(ev.get("usage"), dict) else {}
            input_tokens += int(u.get("input_tokens") or 0)
            output_tokens += int(u.get("output_tokens") or 0)
            cache_read_tokens += int(u.get("cached_input_tokens") or 0)
        elif ev_type == "item.completed":
            item = ev.get("item") if isinstance(ev.get("item"), dict) else {}
            itype = str(item.get("type") or "")
            if itype == "command_execution":
                cmd = str(item.get("command") or "")
                if cmd:
                    commands.append(cmd)
                tool_counts["bash"] = tool_counts.get("bash", 0) + 1
                out = str(item.get("aggregated_output") or item.get("output") or "")
                exit_code = item.get("exit_code")
                steps.append(
                    {
                        "index": len(steps) + 1,
                        "attempt": 1,
                        "turn": max(1, turns),
                        "kind": "tool_call",
                        "tool_call_id": str(item.get("id") or f"codex-{len(steps) + 1}"),
                        "tool_name": "bash",
                        "arguments": {"command": redact(cmd)},
                        "output": _truncate_middle(redact(out), MAX_TOOL_OUTPUT_CHARS),
                        "is_error": bool(exit_code not in (None, 0)),
                        "duration_ms": None,
                        "text": "",
                    }
                )
            elif itype == "file_change":
                tool_counts["edit"] = tool_counts.get("edit", 0) + 1
                changes = item.get("changes") or []
                steps.append(
                    {
                        "index": len(steps) + 1,
                        "attempt": 1,
                        "turn": max(1, turns),
                        "kind": "tool_call",
                        "tool_call_id": str(item.get("id") or f"codex-edit-{len(steps) + 1}"),
                        "tool_name": "edit",
                        "arguments": {"changes": redact(changes)},
                        "output": str(item.get("status") or "applied"),
                        "is_error": False,
                        "duration_ms": None,
                        "text": "",
                    }
                )
            elif itype in {"agent_message", "message"}:
                txt = str(item.get("text") or "").strip()
                if txt:
                    final_text = txt
                    steps.append(
                        {
                            "index": len(steps) + 1,
                            "attempt": 1,
                            "turn": max(1, turns),
                            "kind": "assistant_message",
                            "tool_name": None,
                            "arguments": {},
                            "output": "",
                            "is_error": False,
                            "duration_ms": None,
                            "text": _truncate_middle(txt, MAX_THOUGHT_CHARS),
                        }
                    )
            elif itype == "reasoning":
                txt = str(item.get("text") or "").strip()
                if txt:
                    steps.append(
                        {
                            "index": len(steps) + 1,
                            "attempt": 1,
                            "turn": max(1, turns),
                            "kind": "assistant_thought",
                            "tool_name": None,
                            "arguments": {},
                            "output": "",
                            "is_error": False,
                            "duration_ms": None,
                            "text": _truncate_middle(txt, MAX_THOUGHT_CHARS),
                        }
                    )
        elif ev_type == "error":
            errors.append(str(ev.get("message") or ev))

    total_tokens = input_tokens + output_tokens + cache_read_tokens
    return standard_trajectory({
        "schema_version": "2.0",
        "engine_type": "codex",
        "model_id": model_id,
        "snapshot_version": snapshot_version,
        "task_id": task_id,
        "steps": steps,
        "final_text": final_text[:1500],
        "ran_tests": any(bool(TEST_CMD_RE.search(c)) for c in commands),
        "commands": commands[-40:],
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_tokens": cache_read_tokens,
            "cache_write_tokens": 0,
            "total_tokens": total_tokens,
            "estimated_cost": 0.0,
            "duration_s": duration_s,
            "turns": max(turns, 1 if steps else 0),
            "attempts": 1,
            "tool_calls": sum(tool_counts.values()),
            "tool_counts": tool_counts,
        },
        "errors": errors[:10],
    })
