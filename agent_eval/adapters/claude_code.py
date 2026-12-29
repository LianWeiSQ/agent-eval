"""Claude Code print-mode adapter. Pair stream-json tool results by tool_use_id."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections import Counter
from pathlib import Path

from ..trajectory import TEST_CMD_RE, standard_trajectory
from .base import JsonCliAdapter


class ClaudeCodeAdapter(JsonCliAdapter):
    engine_type = "claude-code"
    provider_keys = ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "CLAUDE_CONFIG_DIR")

    def config_dir(self) -> Path:
        return Path(os.getenv("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")

    def _binary(self, snapshot: dict | None = None) -> str:
        config = (snapshot or {}).get("extra_config") or {}
        return shutil.which(config.get("binary_path") or os.getenv("CLAUDE_BIN") or "claude") or ""

    def probe_health(self) -> dict:
        binary = self._binary()
        version = ""
        if binary:
            try:
                version = subprocess.check_output([binary, "--version"], text=True, timeout=6).strip()[:80]
            except (OSError, subprocess.SubprocessError):
                pass
        return {"engine_type": self.engine_type, "binary_path": binary, "ready": bool(version),
                "version": version, "message": version or "Claude Code CLI 不可用"}

    def build_cli_command(self, binary: str, model_id: str, prompt: str, workdir: Path) -> list[str]:
        cmd = [binary, "--print", "--output-format", "stream-json", "--verbose", "--no-session-persistence"]
        if model_id and model_id != "default":
            cmd.extend(["--model", model_id.removeprefix("anthropic/")])
        return [*cmd, "--", prompt]

    def parse_trajectory(self, stdout: str, *, model_id: str, snapshot_version: str,
                         task_id: str, duration_s: float = 0) -> dict:
        steps, commands, errors = [], [], []
        calls, totals, counts = {}, Counter(), Counter()
        turns = 0
        final = ""
        result = {}
        for line in stdout.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("type") == "result":
                result = event
                if result.get("is_error"):
                    errors.append(str(result.get("result") or result.get("subtype")))
                continue
            message = event.get("message") or {}
            if event.get("type") == "assistant":
                turns += 1
                totals.update({k: v for k, v in message.get("usage", {}).items() if isinstance(v, int)})
            for block in message.get("content") or []:
                if not isinstance(block, dict):
                    continue
                if block["type"] == "tool_result":
                    call = calls.get(block["tool_use_id"])
                    if call:
                        call.update(output=str(block.get("content", "")), is_error=bool(block.get("is_error")))
                    continue
                if event.get("type") != "assistant":
                    continue
                step = {"index": len(steps) + 1, "turn": turns, "attempt": 1,
                        "output": "", "text": "", "arguments": {}, "is_error": False}
                if block["type"] == "tool_use":
                    name, args = block["name"], block["input"]
                    counts[name] += 1
                    step.update(kind="tool_call", tool_name=name, arguments=args, tool_call_id=block["id"])
                    calls[block["id"]] = step
                    if isinstance(args.get("command"), str):
                        commands.append(args["command"])
                elif block["type"] == "text":
                    final = block["text"]
                    step.update(kind="assistant_message", text=final)
                else:
                    continue
                steps.append(step)
        if not result:
            errors.append("Missing Claude Code result event")
        usage = result.get("usage") or totals
        read, write = usage.get("cache_read_input_tokens", 0), usage.get("cache_creation_input_tokens", 0)
        inputs, outputs = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        return standard_trajectory({
            "schema_version": "2.0", "engine_type": self.engine_type, "model_id": model_id,
            "task_id": task_id, "snapshot_version": snapshot_version, "steps": steps,
            "commands": commands, "ran_tests": any(TEST_CMD_RE.search(c) for c in commands),
            "final_text": result.get("result", final), "errors": errors,
            "usage": {"input_tokens": inputs, "output_tokens": outputs, "cache_read_tokens": read,
                      "cache_write_tokens": write, "total_tokens": inputs + outputs + read + write,
                      "turns": result.get("num_turns", turns), "tool_calls": sum(counts.values()),
                      "tool_counts": dict(counts), "attempts": 1, "duration_s": duration_s,
                      "estimated_cost": result.get("total_cost_usd", 0)},
        })
