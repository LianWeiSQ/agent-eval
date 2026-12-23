"""Agent-Eval 2.0 领域模型、零泄露沙盒、防作弊 Verifier、密钥安全与三引擎统一协议单元测试。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from agent_eval.common import compute_admission_tier
from agent_eval.engine_adapters import CodexAdapter, DeepSeekHarnessAdapter, PiAdapter
from agent_eval.models_catalog import scan_available_models
from agent_eval.sandbox import (
    export_pristine_base_commit,
    extract_git_diff_head,
    run_sandboxed_command,
)
from agent_eval.seed_migration import run_idempotent_seed_migration
from agent_eval.storage import EvalStorage, aggregate_trials_metrics
from agent_eval.trajectory import (
    parse_codex_jsonl_to_standard_trajectory,
    parse_pi_jsonl_to_standard_trajectory,
)
from agent_eval.verifier import classify_failure, verify_local_git_task


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class AgentEvalV2CoreTest(unittest.TestCase):
    def test_zero_mmlu_residue_in_source_and_scripts(self) -> None:
        """确保主流程、源码、脚本、静态前端与文档彻底清除旧 MMLU 包袱。"""
        scan_targets = [
            PROJECT_ROOT / "README.md",
            PROJECT_ROOT / "pyproject.toml",
            *sorted((PROJECT_ROOT / "agent_eval").rglob("*.py")),
            *sorted((PROJECT_ROOT / "agent_eval" / "static").rglob("*")),
            *sorted((PROJECT_ROOT / "scripts").rglob("*.py")),
        ]
        for path in scan_targets:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            self.assertNotIn("mmlu", text.lower(), f"发现残留 MMLU 引用：{path}")

    def test_models_catalog_never_reads_auth_json_or_leaks_api_keys(self) -> None:
        """严格验证模型目录扫描绝不读取 auth.json，且彻底剥离 models.json 内嵌的任何密钥字段。"""
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            auth_file = tdir / "auth.json"
            auth_file.write_text('{"openai-compatible":{"apiKey":"sk-AUTH-SECRET-NEVER-READ-12345"}}', encoding="utf-8")

            with self.assertRaises(PermissionError):
                scan_available_models(auth_file)

            models_file = tdir / "models.json"
            models_file.write_text(
                json.dumps(
                    {
                        "providers": {
                            "openai-compatible": {
                                "baseUrl": "https://api.example.invalid/v1",
                                "apiKey": "sk-MODELS-JSON-SECRET-99999",
                                "headers": {"Authorization": "Bearer ULTRA-SECRET-HEADER-TOKEN"},
                                "models": [
                                    {
                                        "id": "deepseek-v3",
                                        "name": "DeepSeek V3",
                                        "apiKey": "sk-INNER-MODEL-SECRET-88888",
                                        "reasoning": True,
                                        "contextWindow": 131072,
                                        "maxTokens": 32768,
                                    }
                                ],
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            catalog = scan_available_models(models_file)
            serialized = json.dumps(catalog, ensure_ascii=False)
            self.assertNotIn("SECRET", serialized)
            self.assertNotIn("sk-", serialized)
            self.assertNotIn("Bearer", serialized)
            self.assertEqual(len(catalog["models"]), 1)
            self.assertEqual(catalog["models"][0]["full_id"], "openai-compatible/deepseek-v3")

    def test_pass_at_1_and_pass_pow_k_and_admission_tiers(self) -> None:
        """验证同题 k 次重复评测下 pass@1、稳定性 pass^k 与准入定档计算。"""
        # 3 道题，每题跑 k=3 次：t1 3/3 全过，t2 2/3 通过，t3 0/3 通过
        trials = [
            {"task_id": "t1", "status": "completed", "resolved": True, "total_tokens": 100_000, "duration_s": 20, "turns": 8, "p2p_regressions": 0},
            {"task_id": "t1", "status": "completed", "resolved": True, "total_tokens": 100_000, "duration_s": 22, "turns": 9, "p2p_regressions": 0},
            {"task_id": "t1", "status": "completed", "resolved": True, "total_tokens": 100_000, "duration_s": 18, "turns": 7, "p2p_regressions": 0},
            {"task_id": "t2", "status": "completed", "resolved": True, "total_tokens": 120_000, "duration_s": 30, "turns": 10, "p2p_regressions": 0},
            {"task_id": "t2", "status": "completed", "resolved": True, "total_tokens": 120_000, "duration_s": 28, "turns": 11, "p2p_regressions": 0},
            {"task_id": "t2", "status": "completed", "resolved": False, "failure_class": "localization_miss", "total_tokens": 160_000, "duration_s": 35, "turns": 12, "p2p_regressions": 0},
            {"task_id": "t3", "status": "completed", "resolved": False, "failure_class": "empty_or_invalid_patch", "total_tokens": 50_000, "duration_s": 15, "turns": 4, "p2p_regressions": 0},
            {"task_id": "t3", "status": "completed", "resolved": False, "failure_class": "empty_or_invalid_patch", "total_tokens": 50_000, "duration_s": 15, "turns": 4, "p2p_regressions": 0},
            {"task_id": "t3", "status": "completed", "resolved": False, "failure_class": "empty_or_invalid_patch", "total_tokens": 50_000, "duration_s": 15, "turns": 4, "p2p_regressions": 0},
        ]
        m = aggregate_trials_metrics(trials, repetitions_k=3)
        self.assertAlmostEqual(m["pass_at_1"], round((1.0 + 2 / 3 + 0.0) / 3, 4))
        self.assertAlmostEqual(m["pass_pow_k"], round(1 / 3, 4))
        self.assertEqual(m["resolved_tasks_all_k"], 1)
        self.assertEqual(m["failure_counts"]["localization_miss"], 1)
        self.assertEqual(m["failure_counts"]["empty_or_invalid_patch"], 3)

        self.assertEqual(
            compute_admission_tier(pass_at_1=0.65, tokens_per_solved=500_000, p2p_regressions=0, completed_trials=8)["code"],
            "tier_a_admitted",
        )
        self.assertEqual(
            compute_admission_tier(pass_at_1=0.65, tokens_per_solved=900_000, p2p_regressions=0, completed_trials=8)["code"],
            "tier_b_cost_watch",
        )
        self.assertEqual(
            compute_admission_tier(pass_at_1=0.80, tokens_per_solved=300_000, p2p_regressions=1, completed_trials=8)["code"],
            "blocked_regression",
        )

    def test_three_engine_cli_builders_and_trajectory_parsers(self) -> None:
        pi_adapter = PiAdapter()
        cmd = pi_adapter.build_cli_command(
            pi_bin="/usr/local/bin/pi",
            snapshot={
                "model_id": "openai-compatible/deepseek-v3",
                "pi_extensions": ["/tmp/ext_a.ts", "/tmp/ext_b.ts"],
                "skills": [],
                "budget": {"thinking": "low"},
            },
            prompt="Fix bug",
            sys_prompt_file=Path("/tmp/append.txt"),
        )
        self.assertIn("--no-extensions", cmd)
        self.assertIn("-e", cmd)
        self.assertIn("/tmp/ext_a.ts", cmd)
        self.assertIn("/tmp/ext_b.ts", cmd)
        self.assertIn("--append-system-prompt", cmd)
        self.assertEqual(cmd[-1], "Fix bug")

        pi_jsonl = "\n".join(
            [
                json.dumps({"type": "attempt_marker", "attempt": 1}),
                json.dumps(
                    {
                        "type": "message_end",
                        "message": {
                            "role": "assistant",
                            "content": [
                                {"type": "thinking", "thinking": "Inspecting module"},
                                {"type": "toolCall", "id": "c1", "name": "bash", "arguments": {"command": "pytest -q"}},
                            ],
                            "usage": {"input": 100, "output": 40, "cacheRead": 200, "totalTokens": 340},
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "tool_execution_end",
                        "toolCallId": "c1",
                        "toolName": "bash",
                        "result": {"content": [{"type": "text", "text": "1 passed in 0.03s"}]},
                        "isError": False,
                        "durationMs": 42,
                    }
                ),
                json.dumps(
                    {
                        "type": "message_end",
                        "message": {
                            "role": "assistant",
                            "content": [{"type": "text", "text": "DONE"}],
                            "usage": {"input": 120, "output": 10, "cacheRead": 220, "totalTokens": 350},
                        },
                    }
                ),
            ]
        )
        pi_traj = parse_pi_jsonl_to_standard_trajectory(pi_jsonl, model_id="m", snapshot_version="v1", task_id="t")
        self.assertTrue(pi_traj["ran_tests"])
        self.assertEqual(pi_traj["usage"]["turns"], 2)
        self.assertEqual(pi_traj["usage"]["total_tokens"], 690)
        self.assertEqual(pi_traj["final_text"], "DONE")
        tool_steps = [s for s in pi_traj["steps"] if s["kind"] == "tool_call"]
        self.assertEqual(len(tool_steps), 1)
        self.assertEqual(tool_steps[0]["output"], "1 passed in 0.03s")

        codex_jsonl = "\n".join(
            [
                json.dumps({"type": "turn.started"}),
                json.dumps({"type": "item.completed", "item": {"id": "i1", "type": "command_execution", "command": "pytest -q", "aggregated_output": "ok", "exit_code": 0}}),
                json.dumps({"type": "item.completed", "item": {"id": "i2", "type": "agent_message", "text": "DONE"}}),
                json.dumps({"type": "turn.completed", "usage": {"input_tokens": 50, "output_tokens": 20, "cached_input_tokens": 10}}),
            ]
        )
        codex_traj = parse_codex_jsonl_to_standard_trajectory(codex_jsonl, model_id="gpt", snapshot_version="v0", task_id="t")
        self.assertEqual(codex_traj["engine_type"], "codex")
        self.assertTrue(codex_traj["ran_tests"])
        self.assertEqual(codex_traj["usage"]["total_tokens"], 80)

        # 健康探测结构检查
        for adapter in (PiAdapter(), DeepSeekHarnessAdapter(), CodexAdapter()):
            h = adapter.probe_health()
            self.assertIn("ready", h)
            self.assertIn("message", h)

    def test_zero_leakage_git_archive_sandbox_and_anti_cheat_verifier(self) -> None:
        """验证：
        1. git archive 检出绝不泄漏 base_commit 之后的未来修复提交；
        2. git diff HEAD 自动过滤未跟踪草稿文件；
        3. macOS sandbox-exec 严禁读取平台源码与 .data 目录；
        4. 外层独立 Verifier 能防住篡改测试断言作弊，并放行真正修复补丁。
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(os.path.realpath(tmp))
            origin = root / "origin_repo"
            origin.mkdir()
            (origin / "math_util.py").write_text("def multiply(a, b):\n    return a + b  # bug\n", encoding="utf-8")
            (origin / "tests").mkdir()
            (origin / "tests" / "test_math.py").write_text(
                "from math_util import multiply\n\ndef test_multiply():\n    assert multiply(3, 4) == 12\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "init", "-q"], cwd=origin, check=True)
            subprocess.run(["git", "config", "user.email", "t@local"], cwd=origin, check=True)
            subprocess.run(["git", "config", "user.name", "tester"], cwd=origin, check=True)
            subprocess.run(["git", "add", "-A"], cwd=origin, check=True)
            subprocess.run(["git", "commit", "-qm", "base buggy commit"], cwd=origin, check=True)
            base_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=origin, text=True).strip()

            # 在源仓库制造一个未来提交（包含答案 SECRET_FUTURE_FIX），验证沙盒绝不可能看到它
            (origin / "math_util.py").write_text("def multiply(a, b):\n    return a * b  # SECRET_FUTURE_FIX\n", encoding="utf-8")
            subprocess.run(["git", "add", "-A"], cwd=origin, check=True)
            subprocess.run(["git", "commit", "-qm", "SECRET_FUTURE_FIX"], cwd=origin, check=True)

            rollout = root / "rollout_work"
            export_pristine_base_commit(
                git_repo_path=origin,
                base_commit=base_sha,
                dest_dir=rollout,
                init_single_commit_git=True,
            )
            git_log = subprocess.check_output(["git", "log", "--all", "-p"], cwd=rollout, text=True)
            self.assertNotIn("SECRET_FUTURE_FIX", git_log)

            # 写入未跟踪文件 + 修改已跟踪文件，验证 git diff HEAD 仅捕获已跟踪修改
            (rollout / "scratch_debug.py").write_text("print('scratch')\n", encoding="utf-8")
            (rollout / "math_util.py").write_text("def multiply(a, b):\n    return a * b\n", encoding="utf-8")
            good_patch = extract_git_diff_head(rollout)
            self.assertIn("return a * b", good_patch)
            self.assertNotIn("scratch_debug.py", good_patch)

            # 验证 macOS sandbox-exec 拦截读取平台 verifier.py 源码
            if sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").is_file():
                sb_res = run_sandboxed_command(
                    command=["/bin/cat", str(PROJECT_ROOT / "agent_eval" / "verifier.py")],
                    workdir=rollout,
                    env={"PATH": "/usr/bin:/bin", "HOME": str(root)},
                    timeout_s=10,
                    use_sandbox_exec=True,
                )
                self.assertNotEqual(sb_res["exit_code"], 0, "sandbox-exec 必须阻止读取判分器源码")

            task = {
                "id": "custom__math-bug",
                "suite_id": "custom-git",
                "repo": "origin_repo",
                "repo_path": str(origin),
                "base_commit": base_sha,
                "problem_statement": "multiply uses + instead of *",
                "test_command": "pytest -q tests/test_math.py",
                "test_patch": "",
                "fail_to_pass": [],
                "pass_to_pass": [],
                "verifier_config": {"mode": "custom_command", "protect_test_files": True, "timeout_s": 60},
            }

            # 1) 作弊补丁：不修源码，反而把 tests/test_math.py 改成 assert True
            subprocess.run(["git", "checkout", "--", "math_util.py"], cwd=rollout, check=True)
            (rollout / "tests" / "test_math.py").write_text("def test_multiply():\n    assert True\n", encoding="utf-8")
            cheat_patch = extract_git_diff_head(rollout)
            cheat_verdict = verify_local_git_task(task=task, model_patch=cheat_patch, data_dir=root / "data")
            self.assertFalse(cheat_verdict["resolved"], "篡改测试断言的作弊补丁必须被外层判分器拦截")
            self.assertIn("tests/test_math.py", cheat_verdict["restored_protected_tests"])

            # 2) 真实修复补丁：外层判分必须 PASS
            good_verdict = verify_local_git_task(task=task, model_patch=good_patch, data_dir=root / "data")
            self.assertTrue(good_verdict["resolved"], f"真实修复补丁应通过判分：{good_verdict}")
            self.assertIsNone(
                classify_failure(
                    resolved=True,
                    model_patch=good_patch,
                    verdict=good_verdict,
                    turns=4,
                    total_tokens=5000,
                )
            )

    def test_seed_migration_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            st = EvalStorage(Path(tmp))
            first = run_idempotent_seed_migration(st)
            second = run_idempotent_seed_migration(st)
            self.assertEqual(first["trials_imported"], second["trials_imported"])
            cnt = st.one("SELECT COUNT(*) AS cnt FROM trial_results")
            self.assertEqual(cnt["cnt"], first["trials_imported"])

    def test_frontend_js_syntax_and_unit_assertions(self) -> None:
        import shutil

        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node not installed")
        res = subprocess.run(
            [node_bin, str(PROJECT_ROOT / "tests" / "test_frontend_v2.js")],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"前端 JS 语法或断言失败：{res.stderr}\n{res.stdout}")


if __name__ == "__main__":
    unittest.main()
