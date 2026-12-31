"""Dev 集失败归因和 Dev / Holdout 两阶段门禁。"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

from .storage import EvalStorage


M2_ATTRIBUTION_META: dict[str, dict[str, str]] = {
    "symbol_callchain_lost": {
        "label": "符号与调用链定位迷航",
        "description": "反复 grep/read 翻阅大文件仍未命中真实定义位置，或耗时耗尽未产出有效补丁",
    },
    "long_output_or_repeat_loop": {
        "label": "超长输出淹没 / 重复报错死循环",
        "description": "单次工具输出过长淹没关键报错，或对同一失败命令/补丁连续原地重试",
    },
    "unverified_edit_or_p2p_regression": {
        "label": "改后未自检 / 老测试回归误伤",
        "description": "修改源码后未跑测试便提前结束、遗留语法错误，或破坏存量 PASS_TO_PASS 用例",
    },
    "dirty_context_or_turn_exhaustion": {
        "label": "脏上下文累积 / 超轮次未收敛",
        "description": "多轮试错报错堆积在上下文中导致推理发散、轮次与 Token 超限",
    },
    "patch_boundary_logic_miss": {
        "label": "补丁边界逻辑偏差",
        "description": "已命中目标模块并跑过局部测试，但遗漏边界分支或异常输入处理",
    },
}


class FailureAttributor:
    """分析 Dev 集失败或高成本轨迹，严禁读取任何 Holdout / Hard-Holdout 数据。"""

    HIGH_COST_TOKENS = 180_000
    HIGH_TURNS = 16

    @classmethod
    def assert_dev_only(cls, trials: list[dict[str, Any]]) -> None:
        non_dev = [
            f"{t.get('task_id')}[{t.get('split')}]"
            for t in trials
            if str(t.get("split") or "").lower() != "dev"
        ]
        if non_dev:
            raise PermissionError(
                f"安全围栏拒绝访问非 Dev 集轨迹（禁止向归因器暴露留出集）：{non_dev[:5]}"
            )

    @classmethod
    def attribute_trials(
        cls,
        storage: EvalStorage,
        trials: list[dict[str, Any]],
    ) -> dict[str, Any]:
        cls.assert_dev_only(trials)

        counts: dict[str, int] = {k: 0 for k in M2_ATTRIBUTION_META}
        evidences: list[dict[str, Any]] = []
        resolved_count = 0

        for t in trials:
            resolved = bool(t.get("resolved"))
            if resolved:
                resolved_count += 1

            total_tokens = int(t.get("total_tokens") or 0)
            turns = int(t.get("turns") or 0)
            is_high_cost = resolved and (total_tokens >= cls.HIGH_COST_TOKENS or turns >= cls.HIGH_TURNS + 4)
            if resolved and not is_high_cost:
                continue

            traj = storage.load_trajectory_file(str(t.get("trajectory_relpath") or "")) or {}
            steps = traj.get("steps") or []
            verdict = t.get("verdict") if isinstance(t.get("verdict"), dict) else {}
            if not verdict:
                full_t = storage.get_trial_detail(t["id"])
                verdict = full_t.get("verdict") or {}
                if not steps:
                    steps = (full_t.get("trajectory") or {}).get("steps") or []
                patch_text = str(full_t.get("model_patch") or "")
            else:
                patch_text = str(t.get("model_patch") or "")

            evidence = cls._analyze_single_trajectory(
                trial=t,
                steps=steps,
                verdict=verdict,
                patch_text=patch_text,
                is_high_cost_pass=is_high_cost,
            )
            cat = evidence["category"]
            counts[cat] = counts.get(cat, 0) + 1
            evidences.append(evidence)

        ranked = sorted(
            (
                {
                    "category": cat,
                    "label": M2_ATTRIBUTION_META[cat]["label"],
                    "count": cnt,
                }
                for cat, cnt in counts.items()
                if cnt > 0
            ),
            key=lambda x: (-x["count"], x["category"]),
        )

        return {
            "dev_total": len(trials),
            "dev_resolved": resolved_count,
            "diagnosed_count": len(evidences),
            "category_counts": counts,
            "dominant_categories": ranked,
            "evidences": evidences,
        }

    @classmethod
    def _analyze_single_trajectory(
        cls,
        *,
        trial: dict[str, Any],
        steps: list[dict[str, Any]],
        verdict: dict[str, Any],
        patch_text: str,
        is_high_cost_pass: bool,
    ) -> dict[str, Any]:
        commands_seen: list[str] = []
        error_turns: list[int] = []
        oversized_outputs = 0
        last_edit_turn = -1
        last_test_turn = -1
        peak_turn_tokens = 0
        explore_calls = 0

        for s in steps:
            turn_no = int(s.get("turn") or 1)
            u = s.get("usage") if isinstance(s.get("usage"), dict) else {}
            peak_turn_tokens = max(peak_turn_tokens, int(u.get("total_tokens") or 0))
            if s.get("kind") != "tool_call":
                continue
            tname = str(s.get("tool_name") or "")
            args = s.get("arguments") if isinstance(s.get("arguments"), dict) else {}
            out = str(s.get("output") or "")
            if len(out) >= 4000 or out.count("\n") >= 85:
                oversized_outputs += 1
            if s.get("is_error"):
                error_turns.append(turn_no)
            if tname in {"edit", "write"} and not s.get("is_error"):
                last_edit_turn = turn_no
            elif tname == "bash":
                cmd = str(args.get("command") or args.get("cmd") or "").strip()
                if cmd:
                    commands_seen.append(re.sub(r"\s+", " ", cmd)[:140])
                if re.search(r"\b(pytest|py\.test|unittest|tox|py_compile)\b", cmd):
                    last_test_turn = turn_no
                else:
                    explore_calls += 1
            elif tname in {"read", "grep", "find", "ls"}:
                explore_calls += 1

        cmd_counter = Counter(commands_seen)
        repeated_cmds = [{"command": c, "count": n} for c, n in cmd_counter.most_common(3) if n >= 2]
        unverified_edit = last_edit_turn > 0 and last_test_turn < last_edit_turn
        p2p_failed = list(verdict.get("p2p_failed") or [])
        f2p_failed = list(verdict.get("f2p_failed") or [])
        turns = int(trial.get("turns") or 0)
        total_tokens = int(trial.get("total_tokens") or 0)
        has_patch = bool(patch_text.strip()) and bool(trial.get("apply_ok", verdict.get("apply_ok", True)))

        # 归因优先级判定
        if p2p_failed or (not trial.get("resolved") and has_patch and unverified_edit):
            category = "unverified_edit_or_p2p_regression"
            reason = (
                f"误伤 {len(p2p_failed)} 项存量 PASS_TO_PASS 用例"
                if p2p_failed
                else f"在第 {last_edit_turn} 轮修改代码后未运行任何测试即提前结束"
            )
        elif repeated_cmds or (oversized_outputs >= 2 and len(error_turns) >= 2):
            category = "long_output_or_repeat_loop"
            top_rep = repeated_cmds[0] if repeated_cmds else {"command": "长输出命令", "count": oversized_outputs}
            reason = f"出现重复命令/超长输出淹没（`{top_rep['command'][:60]}` 重复 {top_rep['count']} 次，超长输出 {oversized_outputs} 次）"
        elif not has_patch:
            if turns >= cls.HIGH_TURNS or len(error_turns) >= 4:
                category = "dirty_context_or_turn_exhaustion"
                reason = f"探索 {turns} 轮、累计报错 {len(error_turns)} 次仍未收敛产出有效补丁"
            else:
                category = "symbol_callchain_lost"
                reason = f"执行 {explore_calls} 次文件检索/读取后迷失目标符号位置，工作区无有效补丁"
        elif turns >= cls.HIGH_TURNS or total_tokens >= cls.HIGH_COST_TOKENS or len(error_turns) >= 4:
            category = "dirty_context_or_turn_exhaustion"
            reason = (
                f"{'高成本通过' if is_high_cost_pass else '超轮次未收敛'}：{turns} 轮消耗 {total_tokens:,} Tokens，"
                f"累计工具报错 {len(error_turns)} 次（单轮峰值 {peak_turn_tokens:,} Tokens）"
            )
        elif trial.get("failure_class") == "localization_miss" and explore_calls >= 6:
            category = "symbol_callchain_lost"
            reason = f"修改位置偏离真实根因定义点（探索 {explore_calls} 次，未通过用例 {len(f2p_failed)} 项）"
        else:
            category = "patch_boundary_logic_miss"
            reason = f"已修改源码并执行测试，但遗漏边界条件导致 {len(f2p_failed)} 项验收用例未过"

        return {
            "task_id": trial["task_id"],
            "trial_id": trial["id"],
            "resolved": bool(trial.get("resolved")),
            "is_high_cost_pass": is_high_cost_pass,
            "category": category,
            "category_label": M2_ATTRIBUTION_META[category]["label"],
            "reason": reason,
            "turns": turns,
            "total_tokens": total_tokens,
            "peak_turn_tokens": peak_turn_tokens,
            "error_turns": error_turns[:10],
            "oversized_outputs": oversized_outputs,
            "repeated_commands": repeated_cmds,
            "unverified_edit": unverified_edit,
            "p2p_failed": p2p_failed[:5],
            "f2p_failed": f2p_failed[:5],
        }


def evaluate_dev_gate(
    *,
    incumbent_metrics: dict[str, Any],
    candidate_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Stage-1 Dev 门禁判定：
    1. PASS_TO_PASS 老测试误伤数不得新增（必须 == 0 或 <= incumbent）；
    2. pass@1 净提升，或者 pass@1 持平且单题解决 Token (tokens_per_solved) 下降 >= 15%。
    """
    inc_p1 = float(incumbent_metrics.get("pass_at_1") or 0.0)
    cand_p1 = float(candidate_metrics.get("pass_at_1") or 0.0)
    inc_res = int(incumbent_metrics.get("resolved_trials") or 0)
    cand_res = int(candidate_metrics.get("resolved_trials") or 0)
    tot = int(candidate_metrics.get("total_tasks") or 0)
    inc_tps = incumbent_metrics.get("tokens_per_solved")
    cand_tps = candidate_metrics.get("tokens_per_solved")
    inc_p2p = int(incumbent_metrics.get("p2p_failed_tests") or 0)
    cand_p2p = int(candidate_metrics.get("p2p_failed_tests") or 0)

    if cand_p2p > inc_p2p or cand_p2p > 0:
        return {
            "passed": False,
            "reason": f"Dev 门禁拦截回滚：新增 {cand_p2p} 项存量 PASS_TO_PASS 老测试误伤",
        }

    if cand_p1 > inc_p1 + 1e-6:
        cost_note = ""
        if inc_tps and cand_tps:
            pct = ((float(cand_tps) - float(inc_tps)) / float(inc_tps)) * 100.0
            cost_note = f"，单题解决 Token {pct:+.1f}%"
        return {
            "passed": True,
            "reason": f"通过 Dev 门禁：解决率净提升 {inc_p1 * 100:.1f}% → {cand_p1 * 100:.1f}% ({inc_res}/{tot} → {cand_res}/{tot}){cost_note}",
        }

    if abs(cand_p1 - inc_p1) <= 1e-6 and inc_tps and cand_tps:
        drop_ratio = (float(inc_tps) - float(cand_tps)) / float(inc_tps)
        if drop_ratio >= 0.15:
            return {
                "passed": True,
                "reason": f"通过 Dev 门禁：解决率保持 {cand_p1 * 100:.1f}% ({cand_res}/{tot})，单题解决 Token 下降 {drop_ratio * 100:.1f}% (≥15%)",
            }
        pct_change = -drop_ratio * 100.0
        return {
            "passed": False,
            "reason": f"Dev 门禁拦截回滚：解决率持平 ({cand_res}/{tot}={cand_p1 * 100:.1f}%)，但单题解决 Token 变化 {pct_change:+.1f}%（未达 ≥15% 降本门槛）",
        }

    return {
        "passed": False,
        "reason": f"Dev 门禁拦截回滚：候选解决率 {cand_p1 * 100:.1f}% ({cand_res}/{tot}) 低于当前在位版 {inc_p1 * 100:.1f}% ({inc_res}/{tot})",
    }


def evaluate_holdout_gate(
    *,
    incumbent_holdout: dict[str, Any],
    candidate_holdout: dict[str, Any],
    holdout_label: str = "Hard-Holdout",
) -> dict[str, Any]:
    """Stage-2 隔离留出集盲测门禁：解决率不退化、老测试零误伤、无异常成本暴涨（<= 1.8x）。"""
    inc_p1 = float(incumbent_holdout.get("pass_at_1") or 0.0)
    cand_p1 = float(candidate_holdout.get("pass_at_1") or 0.0)
    inc_res = int(incumbent_holdout.get("resolved_trials") or 0)
    cand_res = int(candidate_holdout.get("resolved_trials") or 0)
    tot = int(candidate_holdout.get("total_tasks") or 0)
    cand_p2p = int(candidate_holdout.get("p2p_failed_tests") or 0)
    inc_tps = incumbent_holdout.get("tokens_per_solved")
    cand_tps = candidate_holdout.get("tokens_per_solved")

    if cand_p2p > 0:
        return {
            "passed": False,
            "reason": f"{holdout_label} 盲测门禁回滚：留出集出现 {cand_p2p} 项 PASS_TO_PASS 老测试误伤",
        }
    if cand_p1 + 1e-6 < inc_p1:
        return {
            "passed": False,
            "reason": f"{holdout_label} 盲测门禁回滚：盲测解决率发生退化 {inc_p1 * 100:.1f}% → {cand_p1 * 100:.1f}% ({inc_res}/{tot} → {cand_res}/{tot})",
        }
    if abs(cand_p1 - inc_p1) <= 1e-6 and inc_tps and cand_tps and float(cand_tps) > float(inc_tps) * 1.8:
        pct = ((float(cand_tps) - float(inc_tps)) / float(inc_tps)) * 100.0
        return {
            "passed": False,
            "reason": f"{holdout_label} 盲测门禁回滚：盲测解决率未变但单题 Token 暴涨 +{pct:.1f}%",
        }
    return {
        "passed": True,
        "reason": f"通过 {holdout_label} 盲测门禁正式晋级：盲测解决率 {inc_p1 * 100:.1f}% → {cand_p1 * 100:.1f}% ({inc_res}/{tot} → {cand_res}/{tot})，老测零误伤",
    }
