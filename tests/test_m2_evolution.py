"""Dev 轨迹归因与 Dev / Holdout 双阶段门禁测试。"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from agent_eval.evolver import FailureAttributor, evaluate_dev_gate, evaluate_holdout_gate
from agent_eval.storage import EvalStorage


class M2AttributorAndGatesTest(unittest.TestCase):
    def test_failure_attributor_enforces_dev_only_and_classifies_five_causes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            st = EvalStorage(Path(tmp))
            with self.assertRaises(PermissionError):
                FailureAttributor.attribute_trials(
                    st,
                    [{"id": "t-hold", "task_id": "psf__requests-2148", "split": "hard_holdout", "resolved": False}],
                )

            # 构造 5 条不同典型失败特征的 Dev 轨迹做归因验证
            cases = [
                (
                    "tr1",
                    "task_lost",
                    "",
                    {"f2p_failed": ["test_a"], "p2p_failed": []},
                    6,
                    40_000,
                    [{"kind": "tool_call", "turn": 1, "tool_name": "grep", "arguments": {"pattern": "foo"}, "output": "x"}],
                    "symbol_callchain_lost",
                ),
                (
                    "tr2",
                    "task_loop",
                    "diff --git a/a.py b/a.py\n+x\n",
                    {"f2p_failed": ["test_a"], "p2p_failed": [], "apply_ok": True},
                    8,
                    70_000,
                    [
                        {"kind": "tool_call", "turn": 2, "tool_name": "bash", "arguments": {"command": "pytest -q test_a.py"}, "output": "F", "is_error": True},
                        {"kind": "tool_call", "turn": 3, "tool_name": "bash", "arguments": {"command": "pytest -q test_a.py"}, "output": "F", "is_error": True},
                    ],
                    "long_output_or_repeat_loop",
                ),
                (
                    "tr3",
                    "task_unverified",
                    "diff --git a/a.py b/a.py\n+x\n",
                    {"f2p_failed": ["test_a"], "p2p_failed": ["test_old"], "apply_ok": True},
                    5,
                    35_000,
                    [{"kind": "tool_call", "turn": 4, "tool_name": "edit", "arguments": {"path": "a.py"}, "output": "ok"}],
                    "unverified_edit_or_p2p_regression",
                ),
                (
                    "tr4",
                    "task_dirty",
                    "diff --git a/a.py b/a.py\n+x\n",
                    {"f2p_failed": ["test_a"], "p2p_failed": [], "apply_ok": True},
                    19,
                    210_000,
                    [
                        {"kind": "tool_call", "turn": 2, "tool_name": "edit", "arguments": {"path": "a.py"}, "output": "ok"},
                        {"kind": "tool_call", "turn": 5, "tool_name": "bash", "arguments": {"command": "pytest -q"}, "output": "fail"},
                    ],
                    "dirty_context_or_turn_exhaustion",
                ),
                (
                    "tr5",
                    "task_boundary",
                    "diff --git a/a.py b/a.py\n+x\n",
                    {"f2p_failed": ["test_edge"], "p2p_failed": [], "apply_ok": True},
                    6,
                    45_000,
                    [
                        {"kind": "tool_call", "turn": 2, "tool_name": "edit", "arguments": {"path": "a.py"}, "output": "ok"},
                        {"kind": "tool_call", "turn": 3, "tool_name": "bash", "arguments": {"command": "pytest -q"}, "output": "1 passed"},
                    ],
                    "patch_boundary_logic_miss",
                ),
            ]
            trials_input: list[dict[str, Any]] = []
            for tid, task_id, patch_txt, verdict, turns, toks, steps, _expected in cases:
                rel = st.save_trajectory_file("run-unit", tid, {"steps": steps})
                trials_input.append(
                    {
                        "id": tid,
                        "task_id": task_id,
                        "split": "dev",
                        "resolved": False,
                        "turns": turns,
                        "total_tokens": toks,
                        "apply_ok": bool(patch_txt),
                        "model_patch": patch_txt,
                        "verdict": verdict,
                        "trajectory_relpath": rel,
                    }
                )

            report = FailureAttributor.attribute_trials(st, trials_input)
            self.assertEqual(report["diagnosed_count"], 5)
            by_task = {ev["task_id"]: ev["category"] for ev in report["evidences"]}
            for _tid, task_id, *_rest, expected_cat in cases:
                self.assertEqual(by_task[task_id], expected_cat)

    def test_dev_and_holdout_promotion_rollback_gates(self) -> None:
        inc_dev = {"pass_at_1": 0.50, "resolved_trials": 4, "total_tasks": 8, "tokens_per_solved": 100_000, "p2p_failed_tests": 0}
        # 1) 解决率净提升 + 零误伤 -> 通过
        self.assertTrue(
            evaluate_dev_gate(
                incumbent_metrics=inc_dev,
                candidate_metrics={"pass_at_1": 0.625, "resolved_trials": 5, "total_tasks": 8, "tokens_per_solved": 110_000, "p2p_failed_tests": 0},
            )["passed"]
        )
        # 2) 解决率持平 + 单题 Token 下降 20% (>=15%) -> 通过
        self.assertTrue(
            evaluate_dev_gate(
                incumbent_metrics=inc_dev,
                candidate_metrics={"pass_at_1": 0.50, "resolved_trials": 4, "total_tasks": 8, "tokens_per_solved": 80_000, "p2p_failed_tests": 0},
            )["passed"]
        )
        # 3) 解决率持平但 Token 仅降 5% -> 回滚
        self.assertFalse(
            evaluate_dev_gate(
                incumbent_metrics=inc_dev,
                candidate_metrics={"pass_at_1": 0.50, "resolved_trials": 4, "total_tasks": 8, "tokens_per_solved": 95_000, "p2p_failed_tests": 0},
            )["passed"]
        )
        # 4) 解决率提升但新增 1 项 P2P 老测误伤 -> 一票否决回滚
        self.assertFalse(
            evaluate_dev_gate(
                incumbent_metrics=inc_dev,
                candidate_metrics={"pass_at_1": 0.75, "resolved_trials": 6, "total_tasks": 8, "tokens_per_solved": 70_000, "p2p_failed_tests": 1},
            )["passed"]
        )
        # 5) Holdout 盲测退化 -> 回滚；不退化 -> 正式晋级
        inc_hold = {"pass_at_1": 0.50, "resolved_trials": 6, "total_tasks": 12, "tokens_per_solved": 90_000, "p2p_failed_tests": 0}
        self.assertFalse(
            evaluate_holdout_gate(
                incumbent_holdout=inc_hold,
                candidate_holdout={"pass_at_1": 0.4167, "resolved_trials": 5, "total_tasks": 12, "tokens_per_solved": 85_000, "p2p_failed_tests": 0},
            )["passed"]
        )
        self.assertTrue(
            evaluate_holdout_gate(
                incumbent_holdout=inc_hold,
                candidate_holdout={"pass_at_1": 0.5833, "resolved_trials": 7, "total_tasks": 12, "tokens_per_solved": 92_000, "p2p_failed_tests": 0},
            )["passed"]
        )


if __name__ == "__main__":
    unittest.main()
