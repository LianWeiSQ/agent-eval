"""One JSON request per isolated Git checkout. Only the outer verifier grades patches."""
from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from ..common import redact
from ..sandbox import export_pristine_base_commit, extract_git_diff_head, resolve_task_git_dir
from ..trajectory import checked_external_path
from ..verifier import CONTEXT_TOKEN_LIMIT, CONTEXT_TURN_LIMIT


def script_command(agent: str) -> list[str]:
    raw = agent.removeprefix("script:")
    if not raw.strip():
        raise ValueError("Expected script:<path> with a nonempty runner path")
    path = checked_external_path(Path(raw))
    if not path.is_file():
        raise ValueError("Runner script not found or not a regular file")
    if os.access(path, os.X_OK):
        return [str(path)]
    if path.suffix == ".py":
        return [sys.executable, str(path)]
    raise ValueError("Runner script must be executable or a .py file")


def script_snapshot(ref: str) -> dict:
    # External runners can use opaque configuration names as well as JSON files.
    path = checked_external_path(Path(ref))
    if not ref.strip():
        raise ValueError("Empty runner configuration")
    if not path.is_file():
        return {"config_path": ref}
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError):
        if path.suffix.lower() == ".json":
            raise ValueError("Invalid runner configuration JSON") from None
        return {"config_path": ref}
    if not isinstance(config, dict):
        raise ValueError("Expected a runner configuration object")
    json.dumps(config, allow_nan=False)
    summary = config.get("harness_config_summary")
    if summary is not None and not isinstance(summary, dict):
        raise ValueError("Expected a harness_config_summary object")
    return {"config_path": ref, "config": config, "harness_config_summary": summary}


def script_budget(snapshot: dict, task: dict) -> dict:
    config = snapshot.get("config", {})
    if not all(isinstance(item.get("budget", {}), dict) for item in (config, task)):
        raise ValueError("Expected a runner budget object")
    limits = {**config.get("budget", {}), **task.get("budget", {})}
    steps = limits.get("max_steps", CONTEXT_TURN_LIMIT)
    tokens = limits.get("max_tokens", CONTEXT_TOKEN_LIMIT)
    timeout = limits.get("timeout_sec", limits.get("timeout_s", 240))
    if any(type(v) is not int or v < 1 for v in (steps, tokens)):
        raise ValueError("Expected positive integer max_steps and max_tokens")
    if type(timeout) not in (float, int) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Expected positive finite timeout_sec")
    return {"max_steps": steps, "max_tokens": tokens, "timeout_sec": timeout,
            "estimated_tokens": limits.get("estimated_tokens", tokens)}


def _invoke(command: list[str], request: dict, workspace: Path) -> tuple[dict, int | None]:
    env = {k: os.environ[k] for k in ("PATH", "SystemRoot") if k in os.environ}
    env.update(HOME=str(workspace.parent), TMPDIR=str(workspace.parent), PYTHONUTF8="1")
    with subprocess.Popen(
        command, cwd=workspace, env=env, start_new_session=os.name == "posix",
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    ) as proc:
        try:
            stdout, _ = proc.communicate(
                (json.dumps(request, ensure_ascii=False) + "\n").encode(),
                timeout=request["budget"]["timeout_sec"],
            )
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                proc.kill()
            return {"status": "timeout", "error": "Runner exceeded timeout_sec"}, None

    try:
        text = stdout.decode("utf-8").strip()
        try:
            result = json.loads(text)
        except json.JSONDecodeError:
            result = json.loads(text.rpartition("\n")[2])
        if not isinstance(result, dict) or result.get("status") not in ("completed", "failed", "timeout", "error"):
            raise ValueError
        json.dumps(result, allow_nan=False, ensure_ascii=False).encode()
    except (ValueError, RecursionError):
        result = {"status": "error", "error": "Invalid runner JSON or status"}
    if proc.returncode:
        result.update(status="error", error=f"Runner exited with code {proc.returncode}")
    return result, proc.returncode


def _read_turns(workspace: Path, name: str) -> list[dict]:
    path = checked_external_path(workspace / name)
    roots = [workspace, Path(tempfile.gettempdir()).resolve(), Path("/tmp").resolve()]
    if not any(path.is_relative_to(root) for root in roots) or not path.is_file():
        raise ValueError("Expected a local trajectory in the workspace or temporary directory")
    raw = path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = [json.loads(line) for line in raw.splitlines() if line.strip()]
    turns = data.get("turns", [data]) if isinstance(data, dict) else data
    if not isinstance(turns, list) or not turns or not all(isinstance(t, dict) for t in turns):
        raise ValueError("Invalid trajectory")
    json.dumps(turns, allow_nan=False, ensure_ascii=False).encode()
    return turns


def _evidence(result: dict, workspace: Path, elapsed: float) -> tuple[dict, float]:
    turns = _read_turns(workspace, result["trajectory_path"]) if result.get("trajectory_path") else []
    summary = None
    usages = []
    for turn in turns:
        kernel = turn.get("kernel_protection") or turn.get("metadata", {}).get("openharness_kernel", {})
        value = kernel.get("harness_config_summary")
        if value is not None:
            if not isinstance(value, dict) or (summary is not None and value != summary):
                raise ValueError("Invalid or inconsistent runner summary")
            summary = value
        usages.append(turn.get("usage") or {})

    tokens = result.get("tokens")
    if tokens is None:
        tokens = sum(u["total_tokens"] if u.get("total_tokens") is not None else
                     (u.get("input_tokens") or 0) + (u.get("output_tokens") or 0) for u in usages)
    costs = [u.get("cost", u.get("estimated_cost")) for u in usages]
    cost = result.get("cost", sum(costs) if costs and None not in costs else None)
    durations = [u.get("duration_s", t.get("duration_s", t.get("duration_sec"))) for u, t in zip(usages, turns)]
    duration = result.get("duration_sec", sum(durations) if durations and None not in durations else elapsed)
    if type(tokens) is not int or tokens < 0 or not math.isfinite(tokens):
        raise ValueError("Invalid token count")
    if any(type(v) not in (int, float) or v < 0 or not math.isfinite(v)
           for v in (duration, cost if cost is not None else 0)):
        raise ValueError("Invalid cost or duration")
    return {
        "turns": turns, "usage": {"total_tokens": tokens, "cost": cost},
        "kernel_protection": {"harness_config_summary": summary},
    }, duration


def run_script(snapshot: dict, task: dict, arm: str, data_dir: Path) -> dict:
    source = resolve_task_git_dir(task, data_dir)
    with tempfile.TemporaryDirectory(prefix="ae-script-") as tmp:
        work = export_pristine_base_commit(
            git_repo_path=source, base_commit=task["base_commit"], dest_dir=Path(tmp).resolve() / "work",
            init_single_commit_git=True,
        )
        budget = script_budget(snapshot, task)
        del budget["estimated_tokens"]
        request = {
            "task_id": task["id"], "workspace": str(work), "description": task["problem_statement"],
            "budget": budget, "arm": arm, "config_path": snapshot["config_path"],
        }
        if "config" in snapshot:
            request["config"] = snapshot["config"]
        start = time.monotonic()
        try:
            result, code = _invoke(snapshot["command"], request, work)
        except OSError:
            result, code = {"status": "error", "error": "Failed to start runner"}, None
        elapsed = time.monotonic() - start
        timed_out = result["status"] == "timeout"
        try:
            trajectory, duration = _evidence(result, work, elapsed)
        except (OSError, ValueError, TypeError, AttributeError, OverflowError, RuntimeError):
            trajectory, duration = _evidence({}, work, elapsed)
            result.update(status="timeout" if timed_out else "error", error="Invalid runner trajectory or usage")
        if timed_out:
            # Merge with a reported terminal timeout. AE-3 deduplicates summary and
            # per-call evidence within the same turn.
            if not trajectory["turns"]:
                trajectory["turns"].append({})
            last = trajectory["turns"][-1]
            kernel = last.get("kernel_protection") or last.get("metadata", {}).get("openharness_kernel", {})
            counts = kernel.get("tool_error_classes")
            counts = dict(counts) if isinstance(counts, dict) else {}
            if type(counts.get("env.timeout")) is not int or counts["env.timeout"] < 1:
                counts["env.timeout"] = 1
            last.update(status="timeout", kernel_protection={**kernel, "tool_error_classes": counts})
        patch = extract_git_diff_head(work) or result.get("patch") or result.get("model_patch") or ""
        error = result.get("error")
        return {
            "model_patch": patch if isinstance(patch, str) else "", "trajectory": trajectory,
            "duration_s": duration, "timed_out": timed_out, "runner_status": result["status"],
            "runner_exit_code": code, "runner_error": redact(error)[:500] if isinstance(error, str) else None,
        }
