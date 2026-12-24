"""M2-B 五维消融实验引擎 (`ablation_runner.py`)、Hard-Holdout 三重门禁与 `/api/rsi/*` 集成测试。"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from agent_eval.ablation_runner import (
    RECOMMENDED_RSI_POLICY,
    build_ablation_matrix,
    evaluate_promotion_gates,
    load_rsi_workspace_overview,
    render_ablation_markdown_report,
    run_ablation_suite,
    summarize_experiment_arm,
)
from agent_eval.api import ApiV2Handler, EvaluationHTTPServer
from agent_eval.eval_engine import AgentEvalPlatform


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLEAN_PATCH = """\
diff --git a/requests/utils.py b/requests/utils.py
--- a/requests/utils.py
+++ b/requests/utils.py
@@ -360,3 +360,3 @@ def stream_decode_response_unicode(iterator, r):
-    if r.encoding is None:
+    encoding = r.encoding or 'utf-8'
"""


def _make_synthetic_trial(
    task_id: str,
    *,
    resolved: bool,
    steps: int,
    input_tokens: int,
    cached_input_tokens: int,
    output_tokens: int = 4_000,
    duration_s: float = 18.0,
    recalled: bool = False,
    recalled_ids: list[str] | None = None,
    p2p_regressions: int = 0,
    clean_process: bool = True,
) -> dict:
    traj_steps = (
        [
            {"kind": "tool_call", "tool_name": "read", "arguments": {"path": "requests/utils.py"}},
            {
                "kind": "tool_call",
                "tool_name": "bash",
                "arguments": {"command": "pytest -q tests/test_requests.py"},
                "is_error": True,
            },
            {"kind": "tool_call", "tool_name": "edit", "arguments": {"path": "requests/utils.py"}},
            {
                "kind": "tool_call",
                "tool_name": "bash",
                "arguments": {"command": "pytest -q tests/test_requests.py"},
                "output": "12 passed in 0.20s",
                "is_error": False,
            },
        ]
        if clean_process
        else [
            {"kind": "tool_call", "tool_name": "edit", "arguments": {"path": "requests/utils.py"}},
        ]
    )
    return {
        "id": f"trial-{task_id}",
        "task_id": task_id,
        "resolved": resolved,
        "turns": steps,
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "duration_s": duration_s,
        "p2p_regressions": p2p_regressions,
        "experience_recalled": recalled,
        "recalled_experience_ids": list(recalled_ids or (["exp-repro-verify-01"] if recalled else [])),
        "model_patch": CLEAN_PATCH if task_id == "psf__requests-3362" else (
            "diff --git a/app.py b/app.py\n--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-x=1\n+x=2\n"
        ),
        "trajectory": {
            "task_id": task_id,
            "steps": traj_steps,
            "usage": {
                "input_tokens": input_tokens,
                "cached_input_tokens": cached_input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
                "turns": steps,
                "duration_s": duration_s,
            },
        },
    }


def _valid_dev_experience_cards() -> list[dict]:
    return [
        {
            "id": "exp-dev-01",
            "trigger": "函数参数边界或编码回退缺失导致的运行时异常",
            "strategy": "首次修改代码前先定位目标模块并运行最小关联单测复现报错；完成最小补丁后再次运行单测确认通过且未破坏存量用例，再结束任务。",
            "diagnostic_tags": ["blind_edit_without_repro", "unverified_final_patch"],
            "source_trace_ids": ["trace-dev-psf__requests-3362-v0", "trace-dev-psf__requests-3362-v1"],
        },
        {
            "id": "exp-dev-02",
            "trigger": "只读检索超过 6 步仍未锁定修改点",
            "strategy": "避免以相同参数重复读取同一文件切片；先通过符号定义搜索缩小至单个业务文件，控制变更集中在最小函数范围。",
            "diagnostic_tags": ["redundant_tool_loop", "excessive_blast_radius"],
            "source_trace_ids": ["trace-dev-pallets__flask-4045-v0", "trace-dev-mwaskom__seaborn-2848-v1"],
        },
    ]


class AblationRunnerUnitTest(unittest.TestCase):
    def setUp(self) -> None:
        self._env_patch = mock.patch.dict(
            os.environ,
            {"LANGFUSE_BASE_URL": "", "LANGFUSE_HOST": "", "LANGFUSE_PROJECT_ID": ""},
            clear=False,
        )
        self._env_patch.start()

    def tearDown(self) -> None:
        self._env_patch.stop()

    def test_five_factor_ablation_matrix_generation(self) -> None:
        matrix = build_ablation_matrix(experience_pack_path="/tmp/exp-pack")
        self.assertEqual(
            matrix["core_arm_ids"],
            ["G0_bare_loop", "G1_hard_guard", "G2_naive_rag", "G2_rsi_recommended"],
        )
        self.assertEqual(matrix["total_arms"], 11)

        arms_by_id = matrix["arms_by_id"]
        rec = arms_by_id["G2_rsi_recommended"]
        self.assertEqual(rec["profile"], "G2")
        self.assertEqual(rec["threshold"], 0.60)
        self.assertEqual(rec["top_k"], 1)
        self.assertEqual(rec["placement"], "user_tail_guarded")
        self.assertEqual(rec["max_chars_per_item"], 200)
        self.assertTrue(rec["include_guardrail"])
        self.assertEqual(rec["experience_pack_path"], "/tmp/exp-pack")

        # G0 / G1 以及 top_k=0 变体绝不挂载经验包路径
        self.assertEqual(arms_by_id["G0_bare_loop"]["experience_pack_path"], "")
        self.assertEqual(arms_by_id["G1_hard_guard"]["experience_pack_path"], "")
        self.assertEqual(arms_by_id["A2_topk_0"]["experience_pack_path"], "")

        factors = matrix["factors"]
        self.assertEqual(
            set(factors.keys()),
            {"threshold", "top_k", "placement", "max_chars_per_item", "include_guardrail"},
        )
        self.assertEqual(factors["threshold"]["values"], [0.40, 0.60, 0.80])
        self.assertEqual(factors["top_k"]["values"], [0, 1, 3])
        self.assertEqual(factors["placement"]["values"], ["user_tail_guarded", "system_head"])
        self.assertEqual(factors["max_chars_per_item"]["values"], [200, 1000])
        self.assertEqual(factors["include_guardrail"]["values"], [True, False])

        # 验证每个单因子消融变体仅改变唯一对应的目标因子，其余因子严格保持推荐默认值
        policy_keys = ("threshold", "top_k", "placement", "max_chars_per_item", "include_guardrail")
        for arm in matrix["arms"]:
            if arm["group"] != "ablation":
                continue
            f_key = arm["ablation_factor"]
            self.assertIn(f_key, policy_keys)
            for pk in policy_keys:
                if pk == f_key:
                    self.assertNotEqual(arm[pk], RECOMMENDED_RSI_POLICY[pk], arm["arm_id"])
                else:
                    self.assertEqual(arm[pk], RECOMMENDED_RSI_POLICY[pk], f"{arm['arm_id']} leaked {pk}")

    def test_bucketed_recalled_vs_silent_metrics_and_cache_rate(self) -> None:
        # 构造 4 道题的 G1 基线 vs G2 候选（前 2 题命中经验且 Token/步数显著下降；后 2 题静默未命中且保持 0 退化）
        g1_trials = [
            _make_synthetic_trial("psf__requests-3362", resolved=True, steps=20, input_tokens=200_000, cached_input_tokens=150_000, output_tokens=20_000, duration_s=30.0, recalled=False, clean_process=False),
            _make_synthetic_trial("custom__bug-2", resolved=False, steps=24, input_tokens=240_000, cached_input_tokens=180_000, output_tokens=20_000, duration_s=35.0, recalled=False, clean_process=False),
            _make_synthetic_trial("custom__silent-1", resolved=True, steps=10, input_tokens=100_000, cached_input_tokens=80_000, output_tokens=10_000, duration_s=12.0, recalled=False, clean_process=True),
            _make_synthetic_trial("custom__silent-2", resolved=False, steps=12, input_tokens=100_000, cached_input_tokens=80_000, output_tokens=10_000, duration_s=15.0, recalled=False, clean_process=True),
        ]

        g2_trials = [
            _make_synthetic_trial("psf__requests-3362", resolved=True, steps=12, input_tokens=120_000, cached_input_tokens=96_000, output_tokens=12_000, duration_s=18.0, recalled=True, clean_process=True),
            _make_synthetic_trial("custom__bug-2", resolved=True, steps=14, input_tokens=140_000, cached_input_tokens=112_000, output_tokens=14_000, duration_s=20.0, recalled=True, clean_process=True),
            _make_synthetic_trial("custom__silent-1", resolved=True, steps=10, input_tokens=100_000, cached_input_tokens=80_000, output_tokens=10_000, duration_s=12.0, recalled=False, clean_process=True),
            _make_synthetic_trial("custom__silent-2", resolved=False, steps=12, input_tokens=100_000, cached_input_tokens=80_000, output_tokens=10_000, duration_s=15.0, recalled=False, clean_process=True),
        ]

        summary = summarize_experiment_arm(
            g2_trials,
            arm_id="G2_rsi_recommended",
            split="dev",
            baseline_trials=g1_trials,
        )

        self.assertEqual(summary["task_count"], 4)
        self.assertEqual(summary["resolved_count"], 3)
        self.assertAlmostEqual(summary["pass_at_1"], 0.75)
        self.assertEqual(summary["p2p_regressions"], 0)
        self.assertEqual(summary["avg_process_score"], 100.0)
        # 已解决 3 题步数：(12 + 14 + 10) / 3 = 12.0
        self.assertAlmostEqual(summary["avg_steps_per_solved"], 12.0)
        # 已解决 3 题总 Token：(132k + 154k + 110k) / 3 = 132000.0
        self.assertAlmostEqual(summary["avg_tokens_per_solved"], 132_000.0)
        # Prefix 缓存命中率：(96k + 112k + 80k + 80k) / (120k + 140k + 100k + 100k) = 368k / 460k = 0.80
        self.assertAlmostEqual(summary["cache_hit_rate"], 0.80)

        recalled_b = summary["buckets"]["recalled"]
        silent_b = summary["buckets"]["silent"]
        self.assertEqual(recalled_b["task_count"], 2)
        self.assertAlmostEqual(recalled_b["pass_at_1"], 1.0)
        self.assertAlmostEqual(recalled_b["net_gain_vs_baseline"]["pass_rate_delta"], 0.50)
        self.assertEqual(recalled_b["net_gain_vs_baseline"]["improved_tasks"], ["custom__bug-2"])

        self.assertEqual(silent_b["task_count"], 2)
        self.assertAlmostEqual(silent_b["pass_at_1"], 0.50)
        self.assertAlmostEqual(silent_b["net_gain_vs_baseline"]["pass_rate_delta"], 0.0)
        self.assertEqual(silent_b["net_gain_vs_baseline"]["regressed_tasks"], [])
        self.assertTrue(silent_b["net_gain_vs_baseline"]["zero_noise_degradation"])

    def test_gate_case_1_compliant_28pct_token_drop_and_zero_holdout_regression_promotes(self) -> None:
        """晋级测试 ①：合规经验包 + Dev Token 下降 28% + Hard-Holdout 零退化 -> 3/3 门禁 PASS 晋级。"""
        dev_ids = [
            "psf__requests-3362",
            "pallets__flask-4045",
            "mwaskom__seaborn-2848",
            "pytest-dev__pytest-8365",
            "pytest-dev__pytest-7490",
            "sphinx-doc__sphinx-7738",
            "sphinx-doc__sphinx-8713",
            "sphinx-doc__sphinx-11445",
        ]
        hold_ids = [
            "pylint-dev__pylint-7228",
            "pylint-dev__pylint-5859",
            "pylint-dev__pylint-6506",
            "pylint-dev__pylint-7993",
            "sphinx-doc__sphinx-10325",
            "pytest-dev__pytest-5103",
            "pytest-dev__pytest-7373",
            "pytest-dev__pytest-5692",
            "pytest-dev__pytest-9359",
            "pytest-dev__pytest-11148",
            "pytest-dev__pytest-5221",
            "pytest-dev__pytest-5413",
        ]

        # G1 Dev: 5/8 通过，单题解决 Token = 250,000，步数 = 20
        base_dev = [
            _make_synthetic_trial(tid, resolved=(i < 5), steps=20, input_tokens=230_000, cached_input_tokens=160_000, output_tokens=20_000)
            for i, tid in enumerate(dev_ids)
        ]
        # G2 Dev: 同样 5/8 通过（0 退化），单题解决 Token = 180,000 (-28.0%)，步数 = 15 (-25.0%)
        cand_dev = [
            _make_synthetic_trial(tid, resolved=(i < 5), steps=15, input_tokens=165_000, cached_input_tokens=132_000, output_tokens=15_000, recalled=(i < 4))
            for i, tid in enumerate(dev_ids)
        ]
        # Hard-Holdout: G1 10/12 通过 -> G2 10/12 通过（0 退化，0 P2P 误伤）
        base_hold = [
            _make_synthetic_trial(tid, resolved=(i < 10), steps=18, input_tokens=210_000, cached_input_tokens=150_000, output_tokens=18_000)
            for i, tid in enumerate(hold_ids)
        ]
        cand_hold = [
            _make_synthetic_trial(tid, resolved=(i < 10), steps=14, input_tokens=175_000, cached_input_tokens=140_000, output_tokens=15_000, recalled=(i < 5))
            for i, tid in enumerate(hold_ids)
        ]

        matrix = build_ablation_matrix()
        verdict = evaluate_promotion_gates(
            experience_cards=_valid_dev_experience_cards(),
            baseline_dev=base_dev,
            candidate_dev=cand_dev,
            baseline_holdout=base_hold,
            candidate_holdout=cand_hold,
            candidate_arm=matrix["arms_by_id"]["G2_rsi_recommended"],
        )

        self.assertTrue(verdict["promoted"])
        self.assertEqual(verdict["decision"], "PROMOTED")
        self.assertEqual(verdict["passed_gates_count"], 3)
        self.assertTrue(verdict["gates"]["gate_1"]["passed"])
        self.assertTrue(verdict["gates"]["gate_2"]["passed"])
        self.assertTrue(verdict["gates"]["gate_3"]["passed"])
        self.assertAlmostEqual(verdict["gates"]["gate_2"]["token_reduction_pct"], 0.28, places=3)

    def test_gate_case_2_loose_topk3_gains_on_dev_but_regresses_on_holdout_rejected_overfit(self) -> None:
        """晋级测试 ②：top_k=3 / threshold=0.40 在 Dev 涨分但在 Hard-Holdout 发生退化 -> Gate 3 拦截 REJECTED_OVERFIT。"""
        dev_ids = [f"custom__dev-{i}" for i in range(8)]
        hold_ids = [f"custom__hold-{i}" for i in range(12)]

        base_dev = [
            _make_synthetic_trial(tid, resolved=(i < 5), steps=18, input_tokens=200_000, cached_input_tokens=140_000)
            for i, tid in enumerate(dev_ids)
        ]
        # Dev 看似涨分：5/8 (62.5%) -> 6/8 (75.0%)
        cand_dev = [
            _make_synthetic_trial(tid, resolved=(i < 6), steps=17, input_tokens=195_000, cached_input_tokens=110_000, recalled=True)
            for i, tid in enumerate(dev_ids)
        ]
        # Hard-Holdout 发生负迁移退化：10/12 (83.3%) -> 8/12 (66.7%)
        base_hold = [
            _make_synthetic_trial(tid, resolved=(i < 10), steps=18, input_tokens=200_000, cached_input_tokens=140_000)
            for i, tid in enumerate(hold_ids)
        ]
        cand_hold = [
            _make_synthetic_trial(tid, resolved=(i < 8), steps=21, input_tokens=230_000, cached_input_tokens=120_000, recalled=True)
            for i, tid in enumerate(hold_ids)
        ]

        verdict = evaluate_promotion_gates(
            experience_cards=_valid_dev_experience_cards(),
            baseline_dev=base_dev,
            candidate_dev=cand_dev,
            baseline_holdout=base_hold,
            candidate_holdout=cand_hold,
            candidate_arm={"arm_id": "G2_naive_rag", "threshold": 0.40, "top_k": 3},
        )

        self.assertFalse(verdict["promoted"])
        self.assertEqual(verdict["decision"], "REJECTED_OVERFIT")
        self.assertTrue(verdict["gates"]["gate_1"]["passed"])
        self.assertTrue(verdict["gates"]["gate_2"]["passed"])
        self.assertFalse(verdict["gates"]["gate_3"]["passed"])
        self.assertEqual(
            verdict["gates"]["gate_3"]["regressed_tasks"],
            ["custom__hold-8", "custom__hold-9"],
        )
        self.assertIn("REJECTED_OVERFIT", verdict["reason_zh"])

    def test_gate_case_3_pass_to_pass_regression_triggers_one_vote_veto(self) -> None:
        """晋级测试 ③：发生 PASS_TO_PASS 老测试误伤被一票否决。"""
        base_dev = [_make_synthetic_trial("custom__d1", resolved=True, steps=20, input_tokens=200_000, cached_input_tokens=140_000)]
        cand_dev = [_make_synthetic_trial("custom__d1", resolved=True, steps=14, input_tokens=140_000, cached_input_tokens=110_000)]
        base_hold = [_make_synthetic_trial("custom__h1", resolved=True, steps=18, input_tokens=180_000, cached_input_tokens=120_000)]
        cand_hold = [
            _make_synthetic_trial(
                "custom__h1",
                resolved=True,
                steps=14,
                input_tokens=140_000,
                cached_input_tokens=110_000,
                p2p_regressions=1,
            )
        ]

        verdict = evaluate_promotion_gates(
            experience_cards=_valid_dev_experience_cards(),
            baseline_dev=base_dev,
            candidate_dev=cand_dev,
            baseline_holdout=base_hold,
            candidate_holdout=cand_hold,
        )
        self.assertFalse(verdict["promoted"])
        self.assertTrue(verdict["p2p_vetoed"])
        self.assertEqual(verdict["decision"], "REJECTED_P2P_REGRESSION")

    def test_gate_case_4_holdout_trace_contamination_and_strategy_compliance_blocked_by_gate1(self) -> None:
        """晋级测试 ④：source_trace_ids 混入 Holdout ID（及字数超限/仓库专有名背题）被 Gate 1 物理拦截。"""
        base_dev = [_make_synthetic_trial("psf__requests-3362", resolved=True, steps=20, input_tokens=250_000, cached_input_tokens=150_000)]
        cand_dev = [_make_synthetic_trial("psf__requests-3362", resolved=True, steps=14, input_tokens=170_000, cached_input_tokens=130_000)]
        base_hold = [_make_synthetic_trial("pylint-dev__pylint-7228", resolved=True, steps=18, input_tokens=200_000, cached_input_tokens=140_000)]
        cand_hold = [_make_synthetic_trial("pylint-dev__pylint-7228", resolved=True, steps=15, input_tokens=175_000, cached_input_tokens=135_000)]

        contaminated_cards = [
            {
                "id": "exp-contaminated-01",
                "strategy": "定位配置解析模块并在修改后运行关联单测验证。",
                # pylint-dev__pylint-7228 属于内置 Hard-Holdout 题目，严禁出现在经验卡溯源中
                "source_trace_ids": ["trace-dev-psf__requests-3362", "trace-pylint-dev__pylint-7228"],
            },
            {
                "id": "exp-memorized-02",
                "strategy": "直接打开 requests/utils.py 修改 stream_decode_response_unicode 函数。" + ("补充冗长细节" * 35),
                "source_trace_ids": ["trace-dev-psf__requests-3362"],
            },
        ]

        verdict = evaluate_promotion_gates(
            experience_cards=contaminated_cards,
            baseline_dev=base_dev,
            candidate_dev=cand_dev,
            baseline_holdout=base_hold,
            candidate_holdout=cand_hold,
        )
        self.assertFalse(verdict["promoted"])
        self.assertEqual(verdict["decision"], "REJECTED_GATE1_COMPLIANCE")
        g1 = verdict["gates"]["gate_1"]
        self.assertFalse(g1["passed"])
        self.assertEqual(len(g1["contaminated_traces"]), 1)
        self.assertEqual(g1["contaminated_traces"][0]["card_id"], "exp-contaminated-01")
        self.assertEqual(len(g1["length_violations"]), 1)
        self.assertEqual(len(g1["leakage_violations"]), 1)

    def test_gate2_no_pareto_gain_and_gate1_dev_task_regression_swap(self) -> None:
        # 1. Dev 解决率持平但 Token 仅下降 4% (< 15%)、步数仅下降 5% (< 15%) -> Gate 2 拦截
        base_dev = [_make_synthetic_trial("custom__d1", resolved=True, steps=20, input_tokens=240_000, cached_input_tokens=160_000, output_tokens=10_000)]
        cand_dev_small = [_make_synthetic_trial("custom__d1", resolved=True, steps=19, input_tokens=230_000, cached_input_tokens=160_000, output_tokens=10_000)]
        base_hold = [_make_synthetic_trial("custom__h1", resolved=True, steps=18, input_tokens=200_000, cached_input_tokens=140_000)]
        verdict_g2 = evaluate_promotion_gates(
            experience_cards=_valid_dev_experience_cards(),
            baseline_dev=base_dev,
            candidate_dev=cand_dev_small,
            baseline_holdout=base_hold,
            candidate_holdout=base_hold,
        )
        self.assertFalse(verdict_g2["promoted"])
        self.assertEqual(verdict_g2["decision"], "REJECTED_GATE2_NO_PARETO_GAIN")
        self.assertTrue(verdict_g2["gates"]["gate_1"]["passed"])
        self.assertFalse(verdict_g2["gates"]["gate_2"]["passed"])

        # 2. Dev 总解决数虽不变 (1/2 -> 1/2)，但原本通过的 d1 退化为未通过 -> Gate 1 拦截原通过题退化
        base_swap = [
            _make_synthetic_trial("custom__d1", resolved=True, steps=20, input_tokens=250_000, cached_input_tokens=150_000),
            _make_synthetic_trial("custom__d2", resolved=False, steps=20, input_tokens=250_000, cached_input_tokens=150_000),
        ]
        cand_swap = [
            _make_synthetic_trial("custom__d1", resolved=False, steps=12, input_tokens=120_000, cached_input_tokens=90_000),
            _make_synthetic_trial("custom__d2", resolved=True, steps=12, input_tokens=120_000, cached_input_tokens=90_000),
        ]
        verdict_swap = evaluate_promotion_gates(
            experience_cards=_valid_dev_experience_cards(),
            baseline_dev=base_swap,
            candidate_dev=cand_swap,
            baseline_holdout=base_hold,
            candidate_holdout=base_hold,
        )
        self.assertFalse(verdict_swap["promoted"])
        self.assertEqual(verdict_swap["decision"], "REJECTED_GATE1_COMPLIANCE")
        self.assertEqual(verdict_swap["gates"]["gate_1"]["dev_regressed_tasks"], ["custom__d1"])

    def test_duck_typed_openharness_experiences_jsonl_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            pack_jsonl = data_dir / "rsi" / "experience_pack" / ".openharness" / "experiences.jsonl"
            pack_jsonl.parent.mkdir(parents=True, exist_ok=True)
            cards = _valid_dev_experience_cards()
            pack_jsonl.write_text(
                "\n".join(json.dumps(c, ensure_ascii=False) for c in cards) + "\n",
                encoding="utf-8",
            )
            ov = load_rsi_workspace_overview(data_dir, langfuse_base_url="http://127.0.0.1:3000")
            self.assertFalse(ov["has_archived_runs"])
            self.assertTrue(ov["has_experience_cards"])
            self.assertEqual(len(ov["experience_cards"]), 2)
            self.assertEqual(
                ov["experience_cards"][0]["source_trace_links"][0]["url"],
                "http://127.0.0.1:3000/trace/trace-dev-psf__requests-3362-v0",
            )

    def test_run_ablation_suite_with_injected_runner_and_markdown_export(self) -> None:
        matrix = build_ablation_matrix()
        arms = [matrix["arms_by_id"][k] for k in ("G0_bare_loop", "G1_hard_guard", "G2_rsi_recommended", "A3_placement_system_head")]
        dev_tasks = [{"id": "psf__requests-3362"}, {"id": "pallets__flask-4045"}]
        hold_tasks = [{"id": "pylint-dev__pylint-7228"}, {"id": "pytest-dev__pytest-5692"}]

        def fake_runner(arm: dict, task: dict, split: str) -> dict:
            aid = arm["arm_id"]
            if aid == "G0_bare_loop":
                return _make_synthetic_trial(task["id"], resolved=(task["id"] == "psf__requests-3362"), steps=26, input_tokens=300_000, cached_input_tokens=210_000)
            if aid == "G1_hard_guard":
                return _make_synthetic_trial(task["id"], resolved=True, steps=20, input_tokens=240_000, cached_input_tokens=192_000)
            if aid == "A3_placement_system_head":
                # 头部改写 System Prompt 导致缓存命中率显著下降
                return _make_synthetic_trial(task["id"], resolved=True, steps=15, input_tokens=180_000, cached_input_tokens=54_000, recalled=True)
            return _make_synthetic_trial(task["id"], resolved=True, steps=15, input_tokens=180_000, cached_input_tokens=153_000, recalled=True)

        suite_report = run_ablation_suite(
            dev_tasks=dev_tasks,
            holdout_tasks=hold_tasks,
            runner_fn=fake_runner,
            experience_cards=_valid_dev_experience_cards(),
            arms=arms,
            candidate_arm_id="G2_rsi_recommended",
        )
        self.assertTrue(suite_report["gate_verdict"]["promoted"])
        self.assertGreater(
            suite_report["dev_summaries"]["G2_rsi_recommended"]["cache_hit_rate"],
            suite_report["dev_summaries"]["A3_placement_system_head"]["cache_hit_rate"],
        )
        md = render_ablation_markdown_report(suite_report)
        self.assertIn("`G0_bare_loop`", md)
        self.assertIn("`G1_hard_guard`", md)
        self.assertIn("`G2_rsi_recommended`", md)
        self.assertIn("`PROMOTED`", md)
        self.assertIn("exp-dev-01", md)

    def test_frontend_rsi_flywheel_renderers_in_node_vm(self) -> None:
        node_script = """
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const appCode = fs.readFileSync("agent_eval/static/app.js", "utf8");
const context = {
  window: { addEventListener: () => {} },
  document: {
    documentElement: { setAttribute: () => {}, getAttribute: () => "light" },
    getElementById: () => ({ textContent: "", classList: { add: () => {}, remove: () => {}, toggle: () => {} } }),
    querySelectorAll: () => [],
  },
  localStorage: { getItem: () => "light", setItem: () => {} },
  fetch: async () => ({ ok: true, json: async () => ({ ok: true, data: {} }) }),
  setTimeout, clearTimeout, setInterval, clearInterval, URLSearchParams,
};
vm.createContext(context);
vm.runInContext(appCode, context);

const emptyBanner = context.renderRsiGateVerdictHtml({
  has_archived_runs: false,
  empty_state_message_zh: "待导入/待运行实测批次，零虚假模拟数据",
  langfuse: { online: true, version: "3.182.0" },
  openharness_engine: { ready: false }
});
assert.ok(emptyBanner.includes("零虚假模拟数据"));
assert.ok(emptyBanner.includes("3.182.0"));

const cardsHtml = context.renderRsiExperienceCardsHtml([{
  id: "exp-dev-01",
  trigger: "参数边界异常",
  strategy: "先复现再最小改码并复测。",
  char_count: 13,
  within_200_chars: true,
  diagnostic_tags: ["blind_edit_without_repro"],
  source_trace_ids: ["tr-dev-101"]
}], "http://127.0.0.1:3000");
assert.ok(cardsHtml.includes("http://127.0.0.1:3000/trace/tr-dev-101"));
assert.ok(cardsHtml.includes("exp-dev-01"));
"""
        proc = subprocess.run(
            ["node", "-e", node_script],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)


class AblationRunnerHttpApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._env_patch = mock.patch.dict(
            os.environ,
            {"LANGFUSE_BASE_URL": "", "LANGFUSE_HOST": "", "LANGFUSE_PROJECT_ID": ""},
            clear=False,
        )
        cls._env_patch.start()
        cls.temp = tempfile.TemporaryDirectory()
        cls.platform = AgentEvalPlatform(Path(cls.temp.name), auto_seed=True)
        handler = type(
            "TestRsiApiHandler",
            (ApiV2Handler,),
            {"platform": cls.platform, "log_message": lambda *args: None},
        )
        cls.server = EvaluationHTTPServer(("127.0.0.1", 0), handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)
        cls.platform.close()
        cls.temp.cleanup()
        cls._env_patch.stop()

    def _get(self, path: str) -> dict:
        with urllib.request.urlopen(self.base_url + path, timeout=15) as resp:
            self.assertEqual(resp.status, 200)
            payload = json.loads(resp.read().decode("utf-8"))
        self.assertTrue(payload["ok"])
        return payload["data"]

    def _post(self, path: str, body: dict, expected_status: int = 200) -> dict:
        req = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            self.assertEqual(resp.status, expected_status)
            payload = json.loads(resp.read().decode("utf-8"))
        self.assertTrue(payload["ok"])
        return payload["data"]

    def test_rsi_overview_reports_honest_empty_state_before_runs_and_loads_persisted_archive(self) -> None:
        # 1. 初始 .data/ 下无已归档消融批次：必须诚实返回空数组与提示文案，绝不伪造模拟跑分
        initial = self._get("/api/rsi/overview")
        self.assertFalse(initial["has_archived_runs"])
        self.assertFalse(initial["has_experience_cards"])
        self.assertEqual(initial["progressive_comparison"], [])
        self.assertEqual(initial["experience_cards"], [])
        self.assertIsNone(initial["promotion_verdict"])
        self.assertIn("零虚假模拟数据", initial["empty_state_message_zh"])
        self.assertEqual(initial["ablation_matrix_spec"]["total_arms"], 11)
        self.assertIn("online", initial["langfuse"])

        matrix = self._get("/api/rsi/matrix")
        self.assertEqual(matrix["total_arms"], 11)
        self.assertEqual(len(matrix["factors"]), 5)

        # 2. POST /api/rsi/evaluate-promotion 校验缺失参数返回 400
        bad_req = urllib.request.Request(
            self.base_url + "/api/rsi/evaluate-promotion",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx400:
            urllib.request.urlopen(bad_req, timeout=10)
        self.assertEqual(ctx400.exception.code, 400)

        # 3. POST /api/rsi/evaluate-promotion (persist=True) 执行三重门禁并归档后，overview 真实反映归档结果
        eval_res = self._post(
            "/api/rsi/evaluate-promotion",
            {
                "candidate_arm_id": "G2_rsi_recommended",
                "experience_cards": _valid_dev_experience_cards(),
                "baseline_dev": [
                    _make_synthetic_trial("psf__requests-3362", resolved=True, steps=20, input_tokens=250_000, cached_input_tokens=150_000),
                ],
                "candidate_dev": [
                    _make_synthetic_trial("psf__requests-3362", resolved=True, steps=14, input_tokens=175_000, cached_input_tokens=140_000, recalled=True),
                ],
                "baseline_holdout": [
                    _make_synthetic_trial("pylint-dev__pylint-7228", resolved=True, steps=18, input_tokens=200_000, cached_input_tokens=140_000),
                ],
                "candidate_holdout": [
                    _make_synthetic_trial("pylint-dev__pylint-7228", resolved=True, steps=15, input_tokens=175_000, cached_input_tokens=140_000, recalled=True),
                ],
                "persist": True,
            },
        )
        self.assertTrue(eval_res["gate_verdict"]["promoted"])
        self.assertEqual(eval_res["gate_verdict"]["decision"], "PROMOTED")
        self.assertIn("# OpenHarness × Agent-Eval", eval_res["markdown_report"])

        after = self._get("/api/v2/rsi/overview")
        self.assertTrue(after["has_archived_runs"])
        self.assertTrue(after["has_experience_cards"])
        self.assertEqual(after["promotion_verdict"]["decision"], "PROMOTED")
        self.assertEqual(len(after["experience_cards"]), 2)
        self.assertEqual(
            after["experience_cards"][0]["source_trace_links"][0]["url"],
            "http://127.0.0.1:3000/trace/trace-dev-psf__requests-3362-v0",
        )


if __name__ == "__main__":
    unittest.main()
