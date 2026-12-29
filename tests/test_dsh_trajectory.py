from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_eval.adapters import DeepSeekHarnessHeadlessAdapter, _normalise_structured_output, _render_dsh_instruction
from agent_eval.dsh_trajectory import parse_session_jsonl
from agent_eval.trajectory import parse_dsh_sessions_to_standard_trajectory


class DshTrajectoryTest(unittest.TestCase):
    def test_dsh_windows_batch_shim_receives_one_line_instruction(self) -> None:
        instruction = "Follow the format.\n\nFix bug in calculator.py"
        self.assertEqual(
            _render_dsh_instruction(instruction, r"C:\\Users\\name\\AppData\\Roaming\\npm\\pnpm.cmd"),
            "Follow the format. Fix bug in calculator.py",
        )
        self.assertEqual(_render_dsh_instruction(instruction, "dsh"), instruction)

    def test_dsh_healthcheck_runs_in_snapshot_working_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch("agent_eval.legacy_adapters.subprocess.run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = "dsh test"
            result = DeepSeekHarnessHeadlessAdapter().healthcheck(
                {"command": ["dsh"], "health_command": ["dsh", "--version"], "working_directory": directory}
            )
        self.assertTrue(result["ok"])
        self.assertEqual(Path(run.call_args.kwargs["cwd"]), Path(directory))
        self.assertEqual(run.call_args.kwargs["encoding"], "utf-8")
        self.assertEqual(run.call_args.kwargs["errors"], "replace")

    def test_dsh_schema_tasks_parse_plain_or_fenced_json_only(self) -> None:
        task = {"graders": [{"type": "schema"}]}
        expected = {"status": "ok", "answer": 42}
        self.assertEqual(
            _normalise_structured_output(task, {"type": "text", "content": '{"status":"ok","answer":42}'}),
            expected,
        )
        self.assertEqual(
            _normalise_structured_output(task, {"type": "text", "content": '```json\n{"status":"ok","answer":42}\n```'}),
            expected,
        )
        original = {"type": "text", "content": "answer: 42"}
        self.assertIs(_normalise_structured_output(task, original), original)
        self.assertIs(_normalise_structured_output({"graders": [{"type": "rule"}]}, original), original)

    def test_session_jsonl_preserves_agent_steps_tools_and_maps_to_standard_trajectory(self) -> None:
        rows = [
            {"type": "session", "id": "sess-1"},
            {"type": "turn/start", "time": 1_700_000_000_000, "data": {"turnId": "turn-1"}},
            {"type": "step/start", "time": 1_700_000_000_100, "data": {"stepId": "step-1"}},
            {"type": "request/header", "data": {"model": "deepseek"}},
            {"type": "tool/call", "data": {"callId": "call-1", "name": "bash", "rawArguments": '{"command":"pytest -q"}'}},
            {"type": "tool/result", "data": {"callId": "call-1", "content": "1 passed"}},
            {"type": "assistant/message", "data": {"content": [{"type": "text", "text": "DONE"}], "usage": {"inputTokens": 10, "outputTokens": 2}}},
            {"type": "step/end", "data": {"stepId": "step-1"}},
            {"type": "turn/end", "data": {"turnId": "turn-1"}},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            trajectory = parse_session_jsonl(path)
            std = parse_dsh_sessions_to_standard_trajectory(
                Path(directory),
                model_id="deepseek/deepseek-chat",
                snapshot_version="v0",
                task_id="custom__demo",
                duration_s=1.5,
            )

        self.assertEqual(trajectory["session_id"], "sess-1")
        self.assertEqual(trajectory["final_output"]["content"], "DONE")
        self.assertEqual(trajectory["usage"], {"input_tokens": 10, "output_tokens": 2, "tool_calls": 1, "steps": 1})
        self.assertEqual(std["engine_type"], "dsh")
        self.assertTrue(std["ran_tests"])
        self.assertEqual(std["usage"]["total_tokens"], 12)
        self.assertEqual(std["steps"][0]["tool_name"], "bash")
        self.assertEqual(std["steps"][0]["output"], "1 passed")


if __name__ == "__main__":
    unittest.main()
