"""五维消融实验矩阵编排与 Hard-Holdout 三重晋级门禁引擎 (M2-B)。

核心职责（零侵入对接 OpenHarnessAdapter / ExperienceMiner / ProcessRubric）：
1. `build_ablation_matrix`：生成核心递进对照配置（`G0_bare_loop`、`G1_hard_guard`、`G2_naive_rag`、`G2_rsi_recommended`）
   以及五维单因子消融变体（阈值 `0.40/0.60/0.80`、条数 `0/1/3`、注入位置 `user_tail_guarded/system_head`、
   单条字数 `200/1000`、反误导护栏 `True/False`）。
2. `summarize_experiment_arm`：结合 `process_rubric.py` 聚合计算 `pass@1`、`PASS_TO_PASS` 误伤数、
   过程 Rubric 四维均分、单题解决平均步数、单题解决平均总 Token、Prefix 缓存命中率（`cached_input_tokens / input_tokens`）、
   平均耗时，以及「经验命中子集 (Recalled Bucket) vs 未命中静默子集 (Silent Bucket)」分桶净收益。
3. `evaluate_promotion_gates`：执行 Hard-Holdout 三重准入硬门禁：
   - Gate 1（溯源与静态合规）：`source_trace_ids` 零接触 `holdout / hard_holdout`、`strategy <= 200` 字且无仓库专有名背题泄漏、
     `Dev` 原本通过题零退化；
   - Gate 2（`Dev` 帕累托效率增益）：相对 `G1_hard_guard`，`Dev pass@1` 不降，且满足 `pass@1` 净提升、
     单题解决 Token 下降 `>= 15%` 或单题解决步数下降 `>= 15%` 至少一项；
   - Gate 3（物理隔离 `Hard-Holdout` 盲测终审）：`PASS_TO_PASS` 误伤 `== 0` 且 `Hard-Holdout pass@1 >= G1_holdout_pass@1`，
     自动识别并拦截 `Dev` 涨分但盲测退化的过拟合候选（`REJECTED_OVERFIT`）。
4. `render_ablation_markdown_report`：导出完整的 Markdown + JSON 消融与门禁审计报告。
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from .common import utc_now
from .process_rubric import (
    DEFAULT_LANGFUSE_BASE_URL,
    DIMENSION_KEYS,
    evaluate_trajectory,
    load_rubrics_bundle,
    resolve_langfuse_trace_url,
)


HARD_HOLDOUT_MANIFEST_PATH = Path(__file__).resolve().parent / "hard_holdout_manifest.json"

RECOMMENDED_RSI_POLICY: dict[str, Any] = {
    "enabled": True,
    "threshold": 0.60,
    "top_k": 1,
    "placement": "user_tail_guarded",
    "max_chars_per_item": 200,
    "include_guardrail": True,
}

DISABLED_RSI_POLICY: dict[str, Any] = {
    "enabled": False,
    "threshold": 0.0,
    "top_k": 0,
    "placement": "none",
    "max_chars_per_item": 0,
    "include_guardrail": False,
}

NAIVE_RAG_POLICY: dict[str, Any] = {
    "enabled": True,
    "threshold": 0.40,
    "top_k": 3,
    "placement": "system_head",
    "max_chars_per_item": 1000,
    "include_guardrail": False,
}

_SWE_INSTANCE_ID_RE = re.compile(r"\b[a-z0-9-]+__[a-z0-9-]+-\d+\b", re.IGNORECASE)
_GIT_DIFF_LEAK_RE = re.compile(r"diff --git a/|\b[0-9a-f]{16,40}\b")
_HOLDOUT_TOKEN_RE = re.compile(r"(?:^|[^a-z0-9])(holdout|hard_holdout|hard-holdout)(?:$|[^a-z0-9])", re.IGNORECASE)


def _make_arm(
    *,
    arm_id: str,
    label_zh: str,
    description_zh: str,
    profile: str,
    group: str,
    policy: dict[str, Any],
    ablation_factor: str | None = None,
    experience_pack_path: str = "",
) -> dict[str, Any]:
    pol = copy.deepcopy(policy)
    pack_path = experience_pack_path if (profile == "G2" and pol.get("enabled") and int(pol.get("top_k", 0)) > 0) else ""
    return {
        "arm_id": arm_id,
        "label_zh": label_zh,
        "description_zh": description_zh,
        "group": group,
        "ablation_factor": ablation_factor,
        "profile": profile,
        "experience_pack_path": pack_path,
        "enabled": bool(pol["enabled"]),
        "threshold": float(pol["threshold"]),
        "top_k": int(pol["top_k"]),
        "placement": str(pol["placement"]),
        "max_chars_per_item": int(pol["max_chars_per_item"]),
        "include_guardrail": bool(pol["include_guardrail"]),
        "retrieval_policy": pol,
    }


def build_ablation_matrix(
    *,
    experience_pack_path: str = "",
    include_single_factor_ablations: bool = True,
) -> dict[str, Any]:
    """生成核心四组递进基线对照（G0 / G1 / G2 粗放对照 / G2 推荐）与五维单因子消融配置矩阵。"""
    rec = dict(RECOMMENDED_RSI_POLICY)
    arms: list[dict[str, Any]] = [
        _make_arm(
            arm_id="G0_bare_loop",
            label_zh="G0 · 裸循环基线",
            description_zh="关闭输出折叠、重复调用护栏与经验包检索，观测模型原生工具循环表现。",
            profile="G0",
            group="core",
            policy=DISABLED_RSI_POLICY,
        ),
        _make_arm(
            arm_id="G1_hard_guard",
            label_zh="G1 · 内核硬护栏基线",
            description_zh="启用 OpenHarness 内核长输出折叠、死循环告警与步数预算提示，不挂载经验包。",
            profile="G1",
            group="core",
            policy=DISABLED_RSI_POLICY,
        ),
        _make_arm(
            arm_id="G2_naive_rag",
            label_zh="G2-Naive · 未裁剪多条置顶对照",
            description_zh="宽阈值 (0.40) + Top-3 + 系统提示词头部注入 + 1000 字长摘要 + 无参考护栏的粗放检索对照。",
            profile="G2",
            group="core",
            policy=NAIVE_RAG_POLICY,
            experience_pack_path=experience_pack_path,
        ),
        _make_arm(
            arm_id="G2_rsi_recommended",
            label_zh="G2 · RSI 推荐经验配置",
            description_zh="阈值 0.60 + Top-1 + 用户消息尾部带护栏注入（保护 Prefix Cache）+ 200 字高信噪比策略。",
            profile="G2",
            group="core",
            policy=rec,
            experience_pack_path=experience_pack_path,
        ),
    ]

    if include_single_factor_ablations:
        arms.extend(
            [
                # 1. 阈值消融：0.40 vs 0.60 vs 0.80
                _make_arm(
                    arm_id="A1_threshold_040",
                    label_zh="阈值消融 · 0.40 宽召回",
                    description_zh="降低相似度阈值至 0.40，检验宽召回引入弱相关经验的噪声风险。",
                    profile="G2",
                    group="ablation",
                    ablation_factor="threshold",
                    policy={**rec, "threshold": 0.40},
                    experience_pack_path=experience_pack_path,
                ),
                _make_arm(
                    arm_id="A1_threshold_080",
                    label_zh="阈值消融 · 0.80 严苛阈值",
                    description_zh="提高相似度阈值至 0.80，检验严苛阈值导致的漏召回损耗。",
                    profile="G2",
                    group="ablation",
                    ablation_factor="threshold",
                    policy={**rec, "threshold": 0.80},
                    experience_pack_path=experience_pack_path,
                ),
                # 2. 条数消融：top_k = 0 vs 1 vs 3
                _make_arm(
                    arm_id="A2_topk_0",
                    label_zh="条数消融 · Top-0 静默",
                    description_zh="在 G2 管线下将 top_k 设为 0（零注入），验证管线零额外开销与基线等价性。",
                    profile="G2",
                    group="ablation",
                    ablation_factor="top_k",
                    policy={**rec, "enabled": False, "top_k": 0},
                    experience_pack_path="",
                ),
                _make_arm(
                    arm_id="A2_topk_3",
                    label_zh="条数消融 · Top-3 多条注入",
                    description_zh="单次注入最多 3 条历史经验，检验多条策略叠加带来的注意力稀释与上下文成本。",
                    profile="G2",
                    group="ablation",
                    ablation_factor="top_k",
                    policy={**rec, "top_k": 3},
                    experience_pack_path=experience_pack_path,
                ),
                # 3. 位置消融：user_tail_guarded vs system_head
                _make_arm(
                    arm_id="A3_placement_system_head",
                    label_zh="位置消融 · System 头部注入",
                    description_zh="动态改写 System Prompt 头部注入经验，对照观测 Prefix Cache 命中率下降幅度。",
                    profile="G2",
                    group="ablation",
                    ablation_factor="placement",
                    policy={**rec, "placement": "system_head"},
                    experience_pack_path=experience_pack_path,
                ),
                # 4. 瘦身消融：max_chars_per_item = 200 vs 1000
                _make_arm(
                    arm_id="A4_max_chars_1000",
                    label_zh="瘦身消融 · 1000 字未压缩",
                    description_zh="放宽单条经验至 1000 字长文本，对比 200 字精炼规则的信噪比与 Token 开销。",
                    profile="G2",
                    group="ablation",
                    ablation_factor="max_chars_per_item",
                    policy={**rec, "max_chars_per_item": 1000},
                    experience_pack_path=experience_pack_path,
                ),
                # 5. 护栏消融：include_guardrail = True vs False
                _make_arm(
                    arm_id="A5_guardrail_off",
                    label_zh="护栏消融 · 关闭参考护栏",
                    description_zh="移除“仅作历史参考、须以当前仓库实测为准”提示护栏，检验近邻反例误导抗性。",
                    profile="G2",
                    group="ablation",
                    ablation_factor="include_guardrail",
                    policy={**rec, "include_guardrail": False},
                    experience_pack_path=experience_pack_path,
                ),
            ]
        )

    arms_by_id = {a["arm_id"]: a for a in arms}
    factors = {
        "threshold": {
            "factor_key": "threshold",
            "label_zh": "相似度阈值 (threshold)",
            "question_zh": "阈值过低是否引入误导噪声，过高是否漏召回？",
            "values": [0.40, 0.60, 0.80],
            "arm_ids": [aid for aid in ("A1_threshold_040", "G2_rsi_recommended", "A1_threshold_080") if aid in arms_by_id],
        },
        "top_k": {
            "factor_key": "top_k",
            "label_zh": "注入条数 (top_k)",
            "question_zh": "单条最高相关经验是否优于多条堆砌（注意力稀释）？",
            "values": [0, 1, 3],
            "arm_ids": [aid for aid in ("A2_topk_0", "G2_rsi_recommended", "A2_topk_3") if aid in arms_by_id],
        },
        "placement": {
            "factor_key": "placement",
            "label_zh": "注入位置 (placement)",
            "question_zh": "用户消息尾部注入相比改写 System 头部能否保护 Prefix Cache 命中率？",
            "values": ["user_tail_guarded", "system_head"],
            "arm_ids": [aid for aid in ("G2_rsi_recommended", "A3_placement_system_head") if aid in arms_by_id],
        },
        "max_chars_per_item": {
            "factor_key": "max_chars_per_item",
            "label_zh": "单条字数上限 (max_chars_per_item)",
            "question_zh": "≤200 字可执行策略相比 1000 字长摘要是否更高信噪比？",
            "values": [200, 1000],
            "arm_ids": [aid for aid in ("G2_rsi_recommended", "A4_max_chars_1000") if aid in arms_by_id],
        },
        "include_guardrail": {
            "factor_key": "include_guardrail",
            "label_zh": "反误导参考护栏 (include_guardrail)",
            "question_zh": "声明“仅作历史参考、以当前代码实测为准”能否防止相似题负迁移？",
            "values": [True, False],
            "arm_ids": [aid for aid in ("G2_rsi_recommended", "A5_guardrail_off") if aid in arms_by_id],
        },
    }

    return {
        "schema_version": "1.0",
        "bare_baseline_arm_id": "G0_bare_loop",
        "baseline_guard_arm_id": "G1_hard_guard",
        "naive_rag_arm_id": "G2_naive_rag",
        "recommended_arm_id": "G2_rsi_recommended",
        "recommended_defaults": copy.deepcopy(RECOMMENDED_RSI_POLICY),
        "core_arm_ids": ["G0_bare_loop", "G1_hard_guard", "G2_naive_rag", "G2_rsi_recommended"],
        "factors": factors,
        "total_arms": len(arms),
        "arms": arms,
        "arms_by_id": arms_by_id,
    }


def _extract_recall_info(trial: dict[str, Any]) -> tuple[bool, list[str]]:
    meta = trial.get("meta") if isinstance(trial.get("meta"), dict) else (
        trial.get("metadata") if isinstance(trial.get("metadata"), dict) else {}
    )
    traj = trial.get("trajectory") if isinstance(trial.get("trajectory"), dict) else {}
    traj_meta = traj.get("metadata") if isinstance(traj.get("metadata"), dict) else {}
    kernel = (
        meta.get("openharness_kernel")
        if isinstance(meta.get("openharness_kernel"), dict)
        else (traj_meta.get("openharness_kernel") if isinstance(traj_meta.get("openharness_kernel"), dict) else {})
    )

    recalled_ids: list[str] = []
    explicit_bool: bool | None = None

    for src in (trial, meta, traj_meta, kernel, traj.get("lineage")):
        if not isinstance(src, dict):
            continue
        for bool_key in ("experience_recalled", "recalled", "experience_hit"):
            if bool_key in src and src[bool_key] is not None:
                explicit_bool = bool(src[bool_key])
        for list_key in ("recalled_experience_ids", "recalled_ids", "injected_experience_ids", "matched_experience_ids"):
            val = src.get(list_key)
            if isinstance(val, list):
                for item in val:
                    s = str(item.get("id") if isinstance(item, dict) else item).strip()
                    if s and s not in recalled_ids:
                        recalled_ids.append(s)
        for obj_list_key in ("injected_experiences", "matched_experiences", "recalled_experiences"):
            val = src.get(obj_list_key)
            if isinstance(val, list):
                for idx, item in enumerate(val, 1):
                    if isinstance(item, dict):
                        cid = str(item.get("exp_id") or item.get("id") or item.get("experience_id") or f"exp-{idx}").strip()
                    else:
                        cid = str(item).strip()
                    if cid and cid not in recalled_ids:
                        recalled_ids.append(cid)
        retrieval = src.get("experience_retrieval")
        if isinstance(retrieval, dict):
            if "recalled" in retrieval and retrieval["recalled"] is not None:
                explicit_bool = bool(retrieval["recalled"])
            elif "hit" in retrieval and retrieval["hit"] is not None:
                explicit_bool = bool(retrieval["hit"])
            for r_item in retrieval.get("recalled_ids") or retrieval.get("items") or []:
                cid = str(r_item.get("id") if isinstance(r_item, dict) else r_item).strip()
                if cid and cid not in recalled_ids:
                    recalled_ids.append(cid)
        for cnt_key in ("recalled_count", "experience_injected_count"):
            if int(src.get(cnt_key) or 0) > 0 and explicit_bool is None:
                explicit_bool = True

    if explicit_bool is not None:
        return explicit_bool or len(recalled_ids) > 0, recalled_ids
    return len(recalled_ids) > 0, recalled_ids


def _normalize_single_trial(trial: dict[str, Any]) -> dict[str, Any]:
    traj = trial.get("trajectory") if isinstance(trial.get("trajectory"), dict) else {}
    usage = traj.get("usage") if isinstance(traj.get("usage"), dict) else {}
    meta = trial.get("meta") if isinstance(trial.get("meta"), dict) else (
        trial.get("metadata") if isinstance(trial.get("metadata"), dict) else {}
    )
    verdict = trial.get("verdict") if isinstance(trial.get("verdict"), dict) else {}
    traj_meta = traj.get("metadata") if isinstance(traj.get("metadata"), dict) else {}
    kernel = (
        meta.get("openharness_kernel")
        if isinstance(meta.get("openharness_kernel"), dict)
        else (traj_meta.get("openharness_kernel") if isinstance(traj_meta.get("openharness_kernel"), dict) else {})
    )

    task_id = str(
        trial.get("task_id")
        or traj.get("task_id")
        or verdict.get("instance_id")
        or trial.get("id")
        or "unknown-task"
    ).strip()

    resolved = bool(
        trial["resolved"]
        if "resolved" in trial and trial["resolved"] is not None
        else verdict.get("resolved", False)
    )

    input_tokens = int(
        trial["input_tokens"]
        if trial.get("input_tokens") is not None
        else (usage.get("input_tokens") or 0)
    )
    output_tokens = int(
        trial["output_tokens"]
        if trial.get("output_tokens") is not None
        else (usage.get("output_tokens") or 0)
    )
    if trial.get("cached_input_tokens") is not None:
        cached_input_tokens = int(trial["cached_input_tokens"])
    elif usage.get("cached_input_tokens") is not None:
        cached_input_tokens = int(usage["cached_input_tokens"])
    elif trial.get("cache_read_tokens") is not None:
        cached_input_tokens = int(trial["cache_read_tokens"])
    else:
        cached_input_tokens = int(usage.get("cache_read_tokens") or 0)

    total_tokens = int(
        trial["total_tokens"]
        if trial.get("total_tokens") is not None
        else (usage.get("total_tokens") or (input_tokens + output_tokens))
    )

    raw_steps = (
        trial.get("steps_count")
        if trial.get("steps_count") is not None
        else (
            trial.get("turns")
            if trial.get("turns") is not None
            else (
                usage.get("turns")
                if usage.get("turns") is not None
                else (
                    kernel.get("steps")
                    if kernel.get("steps") is not None
                    else (trial.get("tool_calls_count") or usage.get("tool_calls") or len(traj.get("steps") or []))
                )
            )
        )
    )
    steps_count = int(raw_steps or 0)

    duration_s = float(
        trial["duration_s"]
        if trial.get("duration_s") is not None
        else (usage.get("duration_s") or 0.0)
    )

    if trial.get("p2p_regressions") is not None:
        p2p_regressions = int(trial["p2p_regressions"])
    elif isinstance(verdict.get("p2p_failed"), list):
        p2p_regressions = len(verdict["p2p_failed"])
    else:
        p2p_regressions = 0

    existing_dual = trial.get("dual_eval")
    if isinstance(existing_dual, dict) and "process_score" in existing_dual:
        dual_eval = copy.deepcopy(existing_dual)
    else:
        eval_meta = dict(meta)
        eval_meta.setdefault("total_tokens", total_tokens)
        eval_meta.setdefault("turns", steps_count)
        eval_meta.setdefault("p2p_regressions", p2p_regressions)
        dual_eval = evaluate_trajectory(
            traj if traj else (trial.get("steps") if isinstance(trial.get("steps"), list) else []),
            task_id=task_id,
            resolved=resolved,
            model_patch=str(trial.get("model_patch") or trial.get("patch") or ""),
            verdict=verdict,
            metadata=eval_meta,
            trial_id=str(trial.get("id") or trial.get("trial_id") or ""),
        ).to_dict()

    recalled, recalled_ids = _extract_recall_info(trial)
    return {
        "task_id": task_id,
        "trial_id": str(trial.get("id") or trial.get("trial_id") or ""),
        "resolved": resolved,
        "p2p_regressions": p2p_regressions,
        "steps": steps_count,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cached_input_tokens": cached_input_tokens,
        "total_tokens": total_tokens,
        "duration_s": duration_s,
        "process_score": float(dual_eval.get("process_score") or 0.0),
        "item_scores": dict(dual_eval.get("item_scores") or {}),
        "diagnostic_tags": list(dual_eval.get("diagnostic_tags") or []),
        "quadrant": str(dual_eval.get("quadrant") or ""),
        "langfuse_trace_url": str(dual_eval.get("langfuse_trace_url") or ""),
        "experience_recalled": recalled,
        "recalled_experience_ids": recalled_ids,
    }


def _compute_cache_hit_rate(cached_tokens: int, input_tokens: int) -> float:
    if cached_tokens <= 0 or input_tokens <= 0:
        return 0.0
    if cached_tokens <= input_tokens:
        return round(cached_tokens / float(input_tokens), 4)
    return round(cached_tokens / float(input_tokens + cached_tokens), 4)


def _aggregate_normalized_subset(items: list[dict[str, Any]]) -> dict[str, Any]:
    by_task: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        by_task.setdefault(it["task_id"], []).append(it)

    total_trials = len(items)
    task_count = len(by_task)
    pass_sum = 0.0
    solved_task_ids: list[str] = []
    for tid, t_items in sorted(by_task.items()):
        c = sum(1 for x in t_items if x["resolved"])
        rate = c / float(len(t_items))
        pass_sum += rate
        if c > 0:
            solved_task_ids.append(tid)

    pass_at_1 = round(pass_sum / float(task_count), 4) if task_count > 0 else 0.0
    solved_items = [x for x in items if x["resolved"]]
    resolved_count = len(solved_items)

    p2p_regressions = sum(x["p2p_regressions"] for x in items)
    p2p_regression_tasks = len({x["task_id"] for x in items if x["p2p_regressions"] > 0})

    input_tokens_total = sum(x["input_tokens"] for x in items)
    output_tokens_total = sum(x["output_tokens"] for x in items)
    cached_input_tokens_total = sum(x["cached_input_tokens"] for x in items)
    tokens_total = sum(x["total_tokens"] for x in items)
    cache_hit_rate = _compute_cache_hit_rate(cached_input_tokens_total, input_tokens_total)

    avg_process_score = (
        round(math.fsum(x["process_score"] for x in items) / float(total_trials), 1)
        if total_trials > 0
        else 0.0
    )
    avg_item_scores = {
        k: (
            round(math.fsum(float(x["item_scores"].get(k, 0.0)) for x in items) / float(total_trials), 1)
            if total_trials > 0
            else 0.0
        )
        for k in DIMENSION_KEYS
    }
    tag_counts: dict[str, int] = {}
    for x in items:
        for tg in x["diagnostic_tags"]:
            tag_counts[tg] = tag_counts.get(tg, 0) + 1

    avg_steps_all = round(sum(x["steps"] for x in items) / float(total_trials), 2) if total_trials > 0 else 0.0
    avg_tokens_all = round(tokens_total / float(total_trials), 1) if total_trials > 0 else 0.0
    avg_duration_s = round(math.fsum(x["duration_s"] for x in items) / float(total_trials), 2) if total_trials > 0 else 0.0

    avg_steps_per_solved = (
        round(sum(x["steps"] for x in solved_items) / float(resolved_count), 2)
        if resolved_count > 0
        else None
    )
    avg_tokens_per_solved = (
        round(sum(x["total_tokens"] for x in solved_items) / float(resolved_count), 1)
        if resolved_count > 0
        else None
    )
    amortized_tokens_per_solved = (
        round(tokens_total / float(resolved_count), 1)
        if resolved_count > 0
        else None
    )

    return {
        "task_count": task_count,
        "trial_count": total_trials,
        "task_ids": sorted(by_task.keys()),
        "solved_task_ids": solved_task_ids,
        "resolved_count": resolved_count,
        "pass_at_1": pass_at_1,
        "p2p_regressions": p2p_regressions,
        "p2p_regression_tasks": p2p_regression_tasks,
        "avg_process_score": avg_process_score,
        "avg_item_scores": avg_item_scores,
        "diagnostic_tag_counts": tag_counts,
        "avg_steps": avg_steps_all,
        "avg_steps_per_solved": avg_steps_per_solved,
        "avg_tokens": avg_tokens_all,
        "avg_tokens_per_solved": avg_tokens_per_solved,
        "tokens_per_solved": avg_tokens_per_solved,
        "amortized_tokens_per_solved": amortized_tokens_per_solved,
        "tokens_total": tokens_total,
        "input_tokens_total": input_tokens_total,
        "output_tokens_total": output_tokens_total,
        "cached_input_tokens_total": cached_input_tokens_total,
        "cache_hit_rate": cache_hit_rate,
        "avg_duration_s": avg_duration_s,
    }


def _compute_bucket_net_gain(
    bucket_items: list[dict[str, Any]],
    baseline_by_task: dict[str, list[dict[str, Any]]],
) -> dict[str, Any] | None:
    if not baseline_by_task:
        return None
    bucket_task_ids = sorted({x["task_id"] for x in bucket_items})
    matched_ids = [tid for tid in bucket_task_ids if tid in baseline_by_task]
    if not matched_ids:
        return {
            "matched_task_count": 0,
            "pass_rate_delta": 0.0,
            "resolved_delta": 0,
            "improved_tasks": [],
            "regressed_tasks": [],
            "process_score_delta": 0.0,
            "tokens_per_solved_delta_pct": None,
            "steps_per_solved_delta_pct": None,
            "cache_hit_rate_delta": 0.0,
            "zero_noise_degradation": True,
        }

    cand_matched = [x for x in bucket_items if x["task_id"] in set(matched_ids)]
    base_matched = [x for tid in matched_ids for x in baseline_by_task[tid]]

    cand_sub = _aggregate_normalized_subset(cand_matched)
    base_sub = _aggregate_normalized_subset(base_matched)

    cand_solved_set = set(cand_sub["solved_task_ids"])
    base_solved_set = set(base_sub["solved_task_ids"])
    improved_tasks = sorted(cand_solved_set - base_solved_set)
    regressed_tasks = sorted(base_solved_set - cand_solved_set)

    tok_delta_pct: float | None = None
    if base_sub["avg_tokens_per_solved"] and cand_sub["avg_tokens_per_solved"]:
        tok_delta_pct = round(
            (cand_sub["avg_tokens_per_solved"] - base_sub["avg_tokens_per_solved"])
            / float(base_sub["avg_tokens_per_solved"]),
            4,
        )

    step_delta_pct: float | None = None
    if base_sub["avg_steps_per_solved"] and cand_sub["avg_steps_per_solved"]:
        step_delta_pct = round(
            (cand_sub["avg_steps_per_solved"] - base_sub["avg_steps_per_solved"])
            / float(base_sub["avg_steps_per_solved"]),
            4,
        )

    pass_delta = round(cand_sub["pass_at_1"] - base_sub["pass_at_1"], 4)
    return {
        "matched_task_count": len(matched_ids),
        "baseline_pass_at_1": base_sub["pass_at_1"],
        "candidate_pass_at_1": cand_sub["pass_at_1"],
        "pass_rate_delta": pass_delta,
        "resolved_delta": cand_sub["resolved_count"] - base_sub["resolved_count"],
        "improved_tasks": improved_tasks,
        "regressed_tasks": regressed_tasks,
        "process_score_delta": round(cand_sub["avg_process_score"] - base_sub["avg_process_score"], 1),
        "tokens_per_solved_delta_pct": tok_delta_pct,
        "steps_per_solved_delta_pct": step_delta_pct,
        "cache_hit_rate_delta": round(cand_sub["cache_hit_rate"] - base_sub["cache_hit_rate"], 4),
        "zero_noise_degradation": bool(
            len(regressed_tasks) == 0
            and cand_sub["p2p_regressions"] == 0
            and pass_delta >= -1e-9
        ),
    }


def summarize_experiment_arm(
    trials: list[dict[str, Any]],
    *,
    arm_id: str = "",
    arm_config: dict[str, Any] | None = None,
    split: str = "",
    baseline_trials: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """聚合单实验组的解决率、过程 Rubric 均分、单题成本、缓存命中率及「命中 vs 静默」分桶净收益。"""
    normalized = [_normalize_single_trial(t) for t in (trials or []) if isinstance(t, dict)]
    overall = _aggregate_normalized_subset(normalized)

    recalled_items = [x for x in normalized if x["experience_recalled"]]
    silent_items = [x for x in normalized if not x["experience_recalled"]]
    recalled_summary = _aggregate_normalized_subset(recalled_items)
    silent_summary = _aggregate_normalized_subset(silent_items)

    baseline_by_task: dict[str, list[dict[str, Any]]] = {}
    if baseline_trials:
        for bt in baseline_trials:
            if isinstance(bt, dict):
                nb = _normalize_single_trial(bt)
                baseline_by_task.setdefault(nb["task_id"], []).append(nb)

    recalled_gain = _compute_bucket_net_gain(recalled_items, baseline_by_task)
    silent_gain = _compute_bucket_net_gain(silent_items, baseline_by_task)
    overall_gain = _compute_bucket_net_gain(normalized, baseline_by_task)

    recalled_summary["net_gain_vs_baseline"] = recalled_gain
    silent_summary["net_gain_vs_baseline"] = silent_gain

    cfg = copy.deepcopy(arm_config) if isinstance(arm_config, dict) else {}
    resolved_arm_id = arm_id or str(cfg.get("arm_id") or "arm")
    recall_rate = round(len(recalled_items) / float(len(normalized)), 4) if normalized else 0.0

    return {
        "arm_id": resolved_arm_id,
        "label_zh": str(cfg.get("label_zh") or resolved_arm_id),
        "profile": str(cfg.get("profile") or ""),
        "split": split,
        "arm_config": cfg,
        "recall_rate": recall_rate,
        "recalled_trial_count": len(recalled_items),
        "silent_trial_count": len(silent_items),
        **overall,
        "net_gain_vs_baseline": overall_gain,
        "buckets": {
            "recalled": recalled_summary,
            "silent": silent_summary,
        },
        "trials_digest": normalized,
    }


def _collect_builtin_holdout_ids() -> set[str]:
    holdout_ids: set[str] = set()
    try:
        bundle = load_rubrics_bundle()
        for tid, r in (bundle.get("tasks") or {}).items():
            if str(r.get("split") or "") in {"holdout", "hard_holdout"}:
                holdout_ids.add(str(tid))
    except Exception:
        pass
    if HARD_HOLDOUT_MANIFEST_PATH.is_file():
        try:
            manifest = json.loads(HARD_HOLDOUT_MANIFEST_PATH.read_text(encoding="utf-8"))
            for tid in manifest.get("instance_ids") or []:
                holdout_ids.add(str(tid))
        except Exception:
            pass
    return holdout_ids


def _collect_repo_memorization_markers(extra_forbidden_terms: list[str] | None = None) -> list[str]:
    markers: set[str] = {
        "psf/requests",
        "pallets/flask",
        "mwaskom/seaborn",
        "pytest-dev/pytest",
        "sphinx-doc/sphinx",
        "pylint-dev/pylint",
        "src/_pytest/",
        "src/flask/",
        "sphinx/ext/",
        "pylint/checkers/",
        "pylint/config/",
        "pylint/reporters/",
        "seaborn/_oldcore",
        "seaborn/_stats",
        "seaborn/axisgrid",
        "requests/utils.py",
        "requests/models.py",
        "stream_decode_response_unicode",
        "napoleon_use_param",
        "viewcode_enable_epub",
    }
    try:
        bundle = load_rubrics_bundle()
        for r in (bundle.get("tasks") or {}).values():
            repo = str(r.get("repo") or "").strip()
            if repo:
                markers.add(repo)
            for pref in (r.get("target_module_prefixes") or []) + (r.get("recommended_test_targets") or []):
                clean = str(pref or "").strip()
                if clean and "/" in clean:
                    markers.add(clean.rstrip("/"))
    except Exception:
        pass
    for term in extra_forbidden_terms or []:
        t = str(term or "").strip()
        if t:
            markers.add(t)
    return sorted(markers, key=lambda s: (-len(s), s))


def _ensure_arm_summary(
    trials_or_summary: list[dict[str, Any]] | dict[str, Any],
    *,
    arm_id: str,
    split: str,
    baseline_trials: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if isinstance(trials_or_summary, dict) and "pass_at_1" in trials_or_summary:
        out = copy.deepcopy(trials_or_summary)
        out.setdefault("arm_id", arm_id)
        out.setdefault("split", split)
        out.setdefault("p2p_regressions", 0)
        out.setdefault("solved_task_ids", [])
        out.setdefault("avg_tokens_per_solved", out.get("tokens_per_solved"))
        out.setdefault("avg_steps_per_solved", out.get("avg_steps"))
        return out
    if isinstance(trials_or_summary, list):
        return summarize_experiment_arm(
            trials_or_summary,
            arm_id=arm_id,
            split=split,
            baseline_trials=baseline_trials,
        )
    raise ValueError(f"无效的实验结果输入 ({arm_id} / {split})：需传入单题结果数组或聚合摘要字典")


def evaluate_promotion_gates(
    *,
    experience_cards: list[dict[str, Any]] | None,
    baseline_dev: list[dict[str, Any]] | dict[str, Any],
    candidate_dev: list[dict[str, Any]] | dict[str, Any],
    baseline_holdout: list[dict[str, Any]] | dict[str, Any],
    candidate_holdout: list[dict[str, Any]] | dict[str, Any],
    candidate_arm: dict[str, Any] | None = None,
    holdout_task_ids: set[str] | list[str] | None = None,
    holdout_trace_ids: set[str] | list[str] | None = None,
    max_strategy_chars: int = 200,
    min_efficiency_gain_pct: float = 0.15,
    extra_forbidden_repo_terms: list[str] | None = None,
) -> dict[str, Any]:
    """执行经验包晋级的三重硬门禁裁判（Gate 1 静态合规 → Gate 2 Dev 帕累托 → Gate 3 Hard-Holdout 盲测）。"""
    base_dev_raw_list = baseline_dev if isinstance(baseline_dev, list) else None
    base_hold_raw_list = baseline_holdout if isinstance(baseline_holdout, list) else None

    b_dev = _ensure_arm_summary(baseline_dev, arm_id="G1_hard_guard", split="dev")
    c_dev = _ensure_arm_summary(
        candidate_dev,
        arm_id=str((candidate_arm or {}).get("arm_id") or "G2_candidate"),
        split="dev",
        baseline_trials=base_dev_raw_list,
    )
    b_hold = _ensure_arm_summary(baseline_holdout, arm_id="G1_hard_guard", split="hard_holdout")
    c_hold = _ensure_arm_summary(
        candidate_holdout,
        arm_id=str((candidate_arm or {}).get("arm_id") or "G2_candidate"),
        split="hard_holdout",
        baseline_trials=base_hold_raw_list,
    )

    cards = [c for c in (experience_cards or []) if isinstance(c, dict)]

    # ---------- Gate 1：溯源零留出集污染 + 策略字数/去专有名合规 + Dev 已通过题零退化 ----------
    forbidden_holdout_tasks = _collect_builtin_holdout_ids()
    for extra_id in holdout_task_ids or []:
        if str(extra_id).strip():
            forbidden_holdout_tasks.add(str(extra_id).strip())
    for tid in (b_hold.get("task_ids") or []) + (c_hold.get("task_ids") or []):
        if str(tid).strip():
            forbidden_holdout_tasks.add(str(tid).strip())

    forbidden_trace_set = {str(x).strip() for x in (holdout_trace_ids or []) if str(x).strip()}
    for digest_row in (b_hold.get("trials_digest") or []) + (c_hold.get("trials_digest") or []):
        if isinstance(digest_row, dict) and digest_row.get("trial_id"):
            forbidden_trace_set.add(str(digest_row["trial_id"]))

    repo_markers = _collect_repo_memorization_markers(extra_forbidden_repo_terms)

    contaminated_traces: list[dict[str, str]] = []
    missing_provenance_cards: list[str] = []
    length_violations: list[dict[str, Any]] = []
    leakage_violations: list[dict[str, str]] = []

    for idx, card in enumerate(cards, 1):
        cid = str(card.get("id") or card.get("experience_id") or f"card-{idx}").strip()
        raw_traces = (
            card.get("source_trace_ids")
            if "source_trace_ids" in card
            else (card.get("source_trial_ids") or card.get("trace_ids") or [])
        )
        if isinstance(raw_traces, str):
            trace_list = [raw_traces.strip()] if raw_traces.strip() else []
        elif isinstance(raw_traces, list):
            trace_list = [str(x).strip() for x in raw_traces if str(x).strip()]
        else:
            trace_list = []

        extra_src_tasks = card.get("source_task_ids") or ([card["task_id"]] if card.get("task_id") else [])
        all_prov_refs = trace_list + [str(x).strip() for x in extra_src_tasks if str(x).strip()]

        if not trace_list:
            missing_provenance_cards.append(cid)

        for ref in all_prov_refs:
            ref_low = ref.lower()
            matched_reason = ""
            if ref in forbidden_trace_set or ref in forbidden_holdout_tasks:
                matched_reason = f"命中留出集 ID ({ref})"
            elif _HOLDOUT_TOKEN_RE.search(ref_low):
                matched_reason = f"包含留出集标记 ({ref})"
            else:
                for h_tid in forbidden_holdout_tasks:
                    if h_tid and h_tid.lower() in ref_low:
                        matched_reason = f"关联留出集题目 {h_tid} ({ref})"
                        break
            if matched_reason:
                contaminated_traces.append({"card_id": cid, "trace_id": ref, "reason": matched_reason})

        strategy_text = str(
            card.get("strategy")
            or card.get("strategy_zh")
            or card.get("actionable_strategy")
            or card.get("content")
            or ""
        ).strip()
        if not strategy_text:
            length_violations.append({"card_id": cid, "length": 0, "reason": "策略文本为空"})
        elif len(strategy_text) > max_strategy_chars:
            length_violations.append(
                {
                    "card_id": cid,
                    "length": len(strategy_text),
                    "limit": max_strategy_chars,
                    "reason": f"策略字数 {len(strategy_text)} 超过 {max_strategy_chars} 字上限",
                }
            )

        if strategy_text:
            leaked_marker = ""
            m_inst = _SWE_INSTANCE_ID_RE.search(strategy_text)
            if m_inst:
                leaked_marker = m_inst.group(0)
            elif _GIT_DIFF_LEAK_RE.search(strategy_text):
                leaked_marker = "git diff / commit 哈希片段"
            else:
                s_low = strategy_text.lower()
                for marker in repo_markers:
                    if marker.lower() in s_low:
                        leaked_marker = marker
                        break
            if leaked_marker:
                leakage_violations.append({"card_id": cid, "marker": leaked_marker})

    base_dev_solved = set(b_dev.get("solved_task_ids") or [])
    cand_dev_solved = set(c_dev.get("solved_task_ids") or [])
    if base_dev_solved:
        dev_regressed_tasks = sorted(base_dev_solved - cand_dev_solved)
    else:
        dev_regressed_tasks = list(c_dev.get("regressed_tasks") or [])

    gate1_reasons: list[str] = []
    if contaminated_traces:
        samples = ", ".join(f"{x['card_id']}:{x['trace_id']}" for x in contaminated_traces[:3])
        gate1_reasons.append(f"source_trace_ids 混入留出集轨迹（{samples}）")
    if missing_provenance_cards:
        gate1_reasons.append(f"经验卡缺少 source_trace_ids 溯源字段（{', '.join(missing_provenance_cards[:3])}）")
    if length_violations:
        samples = ", ".join(f"{x['card_id']}({x['length']}字)" for x in length_violations[:3])
        gate1_reasons.append(f"单条策略超出 {max_strategy_chars} 字上限或为空（{samples}）")
    if leakage_violations:
        samples = ", ".join(f"{x['card_id']}->{x['marker']}" for x in leakage_violations[:3])
        gate1_reasons.append(f"策略含仓库专有路径或题号背题泄漏（{samples}）")
    if dev_regressed_tasks:
        gate1_reasons.append(f"Dev 集原本通过题发生退化（{', '.join(dev_regressed_tasks)}）")

    gate1_passed = len(gate1_reasons) == 0
    gate_1 = {
        "gate_id": "gate_1_compliance",
        "title_zh": "Gate 1 · 溯源零污染与静态合规门禁",
        "passed": gate1_passed,
        "cards_checked": len(cards),
        "contaminated_traces": contaminated_traces,
        "missing_provenance_cards": missing_provenance_cards,
        "length_violations": length_violations,
        "leakage_violations": leakage_violations,
        "dev_regressed_tasks": dev_regressed_tasks,
        "reason_zh": (
            f"已核验 {len(cards)} 条经验卡：零留出集接触、全部 ≤ {max_strategy_chars} 字且无专有名泄漏，Dev 原通过题 0 退化。"
            if gate1_passed
            else "；".join(gate1_reasons) + "。"
        ),
    }

    # ---------- Gate 2：Dev 帕累托效率增益门禁（相对 G1_hard_guard） ----------
    dev_pass_delta = round(float(c_dev["pass_at_1"]) - float(b_dev["pass_at_1"]), 4)
    dev_p2p = int(c_dev.get("p2p_regressions") or 0)

    b_tok = b_dev.get("avg_tokens_per_solved")
    c_tok = c_dev.get("avg_tokens_per_solved")
    token_reduction_pct = (
        round((float(b_tok) - float(c_tok)) / float(b_tok), 4)
        if (b_tok and c_tok and float(b_tok) > 0)
        else 0.0
    )

    b_step = b_dev.get("avg_steps_per_solved")
    c_step = c_dev.get("avg_steps_per_solved")
    step_reduction_pct = (
        round((float(b_step) - float(c_step)) / float(b_step), 4)
        if (b_step and c_step and float(b_step) > 0)
        else 0.0
    )

    pass_non_decreasing = dev_pass_delta >= -1e-9
    pass_improved = dev_pass_delta > 1e-6
    tok_gain_ok = token_reduction_pct >= (min_efficiency_gain_pct - 1e-9)
    step_gain_ok = step_reduction_pct >= (min_efficiency_gain_pct - 1e-9)
    pareto_gain_ok = pass_improved or tok_gain_ok or step_gain_ok
    gate2_passed = pass_non_decreasing and (dev_p2p == 0) and pareto_gain_ok

    if gate2_passed:
        gain_parts: list[str] = []
        if pass_improved:
            gain_parts.append(f"pass@1 净提升 +{dev_pass_delta * 100:.1f}%")
        if tok_gain_ok:
            gain_parts.append(f"单题解决 Token 下降 {token_reduction_pct * 100:.1f}%")
        if step_gain_ok:
            gain_parts.append(f"单题解决步数下降 {step_reduction_pct * 100:.1f}%")
        gate2_reason = f"相对 G1 基线满足 Dev 帕累托增益（{'，'.join(gain_parts)}），老测误伤 0。"
    else:
        g2_errs: list[str] = []
        if dev_p2p > 0:
            g2_errs.append(f"Dev 集出现 {dev_p2p} 项 PASS_TO_PASS 老测试误伤")
        if not pass_non_decreasing:
            g2_errs.append(
                f"Dev pass@1 较 G1 下降（{b_dev['pass_at_1'] * 100:.1f}% → {c_dev['pass_at_1'] * 100:.1f}%）"
            )
        if not pareto_gain_ok:
            g2_errs.append(
                f"未达到帕累托增益阈值（pass@1 变化 {dev_pass_delta * 100:+.1f}%，"
                f"Token 降幅 {token_reduction_pct * 100:.1f}% < {min_efficiency_gain_pct * 100:.0f}%，"
                f"步数降幅 {step_reduction_pct * 100:.1f}% < {min_efficiency_gain_pct * 100:.0f}%）"
            )
        gate2_reason = "；".join(g2_errs) + "。"

    gate_2 = {
        "gate_id": "gate_2_dev_pareto",
        "title_zh": "Gate 2 · Dev 集帕累托效率增益门禁",
        "passed": gate2_passed,
        "baseline_pass_at_1": b_dev["pass_at_1"],
        "candidate_pass_at_1": c_dev["pass_at_1"],
        "pass_rate_delta": dev_pass_delta,
        "token_reduction_pct": token_reduction_pct,
        "step_reduction_pct": step_reduction_pct,
        "dev_p2p_regressions": dev_p2p,
        "reason_zh": gate2_reason,
    }

    # ---------- Gate 3：物理隔离 Hard-Holdout 盲测终审门禁 ----------
    hold_pass_delta = round(float(c_hold["pass_at_1"]) - float(b_hold["pass_at_1"]), 4)
    hold_p2p = int(c_hold.get("p2p_regressions") or 0)
    base_hold_solved = set(b_hold.get("solved_task_ids") or [])
    cand_hold_solved = set(c_hold.get("solved_task_ids") or [])
    hold_regressed_tasks = sorted(base_hold_solved - cand_hold_solved) if base_hold_solved else []
    hold_improved_tasks = sorted(cand_hold_solved - base_hold_solved) if base_hold_solved else []

    hold_no_drop = float(c_hold["pass_at_1"]) + 1e-9 >= float(b_hold["pass_at_1"])
    gate3_passed = (hold_p2p == 0) and hold_no_drop

    b_hold_tok = b_hold.get("avg_tokens_per_solved")
    c_hold_tok = c_hold.get("avg_tokens_per_solved")
    hold_tok_reduction_pct = (
        round((float(b_hold_tok) - float(c_hold_tok)) / float(b_hold_tok), 4)
        if (b_hold_tok and c_hold_tok and float(b_hold_tok) > 0)
        else 0.0
    )

    if gate3_passed:
        gate3_reason = (
            f"Hard-Holdout 盲测通过：pass@1 {b_hold['pass_at_1'] * 100:.1f}% → {c_hold['pass_at_1'] * 100:.1f}% "
            f"({hold_pass_delta * 100:+.1f}%)，PASS_TO_PASS 误伤 0"
            + (f"，单题解决 Token 变化 {-hold_tok_reduction_pct * 100:+.1f}%。" if b_hold_tok and c_hold_tok else "。")
        )
    else:
        g3_errs: list[str] = []
        if hold_p2p > 0:
            g3_errs.append(f"隔离留出集触发 {hold_p2p} 项 PASS_TO_PASS 老测试误伤（一票否决）")
        if not hold_no_drop:
            reg_note = f"，退化题：{', '.join(hold_regressed_tasks)}" if hold_regressed_tasks else ""
            g3_errs.append(
                f"隔离留出集 pass@1 发生负迁移退化（{b_hold['pass_at_1'] * 100:.1f}% → {c_hold['pass_at_1'] * 100:.1f}%{reg_note}）"
            )
        gate3_reason = "；".join(g3_errs) + "。"

    gate_3 = {
        "gate_id": "gate_3_hard_holdout",
        "title_zh": "Gate 3 · 物理隔离 Hard-Holdout 盲测终审门禁",
        "passed": gate3_passed,
        "baseline_pass_at_1": b_hold["pass_at_1"],
        "candidate_pass_at_1": c_hold["pass_at_1"],
        "pass_rate_delta": hold_pass_delta,
        "token_reduction_pct": hold_tok_reduction_pct,
        "holdout_p2p_regressions": hold_p2p,
        "regressed_tasks": hold_regressed_tasks,
        "improved_tasks": hold_improved_tasks,
        "reason_zh": gate3_reason,
    }

    total_p2p = dev_p2p + hold_p2p
    p2p_vetoed = total_p2p > 0
    passed_count = sum(1 for g in (gate_1, gate_2, gate_3) if g["passed"])
    promoted = gate1_passed and gate2_passed and gate3_passed and (not p2p_vetoed)

    if p2p_vetoed:
        decision = "REJECTED_P2P_REGRESSION"
        reason_zh = (
            f"一票否决（REJECTED_P2P_REGRESSION）：候选配置破坏了 {total_p2p} 项存量 PASS_TO_PASS 测试"
            f"（Dev {dev_p2p} 项，Hard-Holdout {hold_p2p} 项），禁止准入。"
        )
    elif not gate1_passed:
        decision = "REJECTED_GATE1_COMPLIANCE"
        reason_zh = f"门禁一拦截（REJECTED_GATE1_COMPLIANCE）：{gate_1['reason_zh']}"
    elif not gate2_passed:
        decision = "REJECTED_GATE2_NO_PARETO_GAIN"
        reason_zh = f"门禁二拦截（REJECTED_GATE2_NO_PARETO_GAIN）：{gate_2['reason_zh']}"
    elif not gate3_passed:
        decision = "REJECTED_OVERFIT"
        reason_zh = (
            f"门禁三拦截（REJECTED_OVERFIT）：候选配置虽通过 Dev 门禁"
            f"（Dev pass@1 {c_dev['pass_at_1'] * 100:.1f}%），但在物理隔离 Hard-Holdout 盲测集发生退化"
            f"（{b_hold['pass_at_1'] * 100:.1f}% → {c_hold['pass_at_1'] * 100:.1f}%），判定为过拟合负迁移，自动回滚至 G1 基线。"
        )
    else:
        decision = "PROMOTED"
        reason_zh = (
            f"三重门禁全部通过（3/3 PASS，PROMOTED）：经验包合规零泄漏，"
            f"Dev pass@1 {c_dev['pass_at_1'] * 100:.1f}%（Token 降幅 {token_reduction_pct * 100:.1f}%），"
            f"Hard-Holdout 盲测 {c_hold['pass_at_1'] * 100:.1f}% 零退化且老测零误伤。"
        )

    return {
        "promoted": promoted,
        "decision": decision,
        "p2p_vetoed": p2p_vetoed,
        "passed_gates_count": passed_count,
        "total_gates": 3,
        "candidate_arm_id": str((candidate_arm or {}).get("arm_id") or c_dev.get("arm_id") or "G2_candidate"),
        "reason_zh": reason_zh,
        "gates": {
            "gate_1": gate_1,
            "gate_2": gate_2,
            "gate_3": gate_3,
        },
    }


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "-"
    return f"{float(val) * 100:.1f}%"


def _fmt_tok(val: float | int | None) -> str:
    if val is None:
        return "-"
    num = float(val)
    if num >= 1_000_000:
        return f"{num / 1_000_000:.2f}M"
    if num >= 1_000:
        return f"{num / 1_000:.1f}k"
    return f"{int(round(num))}"


def render_ablation_markdown_report(report: dict[str, Any]) -> str:
    """将五维消融对比与 Hard-Holdout 三重门禁结果渲染为可归档 Markdown 报告。"""
    title = str(report.get("title") or "OpenHarness × Agent-Eval 五维消融与 Hard-Holdout 准入报告")
    generated_at = str(report.get("generated_at") or utc_now())
    verdict = report.get("gate_verdict") or {}
    arms_dev: dict[str, dict[str, Any]] = report.get("dev_summaries") or {}
    arms_hold: dict[str, dict[str, Any]] = report.get("holdout_summaries") or {}
    cards: list[dict[str, Any]] = report.get("experience_cards") or []

    lines: list[str] = [
        f"# {title}",
        "",
        f"- 生成时间：`{generated_at}`",
    ]
    if verdict:
        lines.append(
            f"- 终审结论：**`{verdict.get('decision', '-')}`** "
            f"（通过门禁 `{verdict.get('passed_gates_count', 0)}/{verdict.get('total_gates', 3)}`，"
            f"准入状态：`{'放行晋级' if verdict.get('promoted') else '拦截回滚'}`）"
        )
        lines.append(f"- 裁决说明：{verdict.get('reason_zh', '')}")
    lines.append("")

    # 1. G0 -> G1 -> G2 递进与全组对照表
    all_arm_ids = list(dict.fromkeys(list(arms_dev.keys()) + list(arms_hold.keys())))
    if all_arm_ids:
        lines.extend(
            [
                "## 一、实验组核心指标与盲测对照",
                "",
                "| 实验组 | Dev pass@1 | Hard-Holdout pass@1 | P2P 误伤 | 过程 Rubric 均分 | 单题解决步数 (Dev) | 单题解决 Token (Dev) | Prefix 缓存命中率 | 命中/静默分桶 (Dev) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for aid in all_arm_ids:
            d = arms_dev.get(aid) or {}
            h = arms_hold.get(aid) or {}
            p2p = int(d.get("p2p_regressions") or 0) + int(h.get("p2p_regressions") or 0)
            steps_str = f"{d['avg_steps_per_solved']:.1f}" if d.get("avg_steps_per_solved") is not None else "-"
            rec_cnt = int(d.get("recalled_trial_count") or 0)
            sil_cnt = int(d.get("silent_trial_count") or 0)
            sil_zero = ((d.get("buckets") or {}).get("silent") or {}).get("net_gain_vs_baseline") or {}
            sil_note = "静默0退化" if sil_zero.get("zero_noise_degradation", True) else "静默有退化"
            lines.append(
                f"| `{aid}` | {_fmt_pct(d.get('pass_at_1')) if d else '-'} | "
                f"{_fmt_pct(h.get('pass_at_1')) if h else '-'} | `{p2p}` | "
                f"`{d.get('avg_process_score', h.get('avg_process_score', 0.0)):.1f}` | "
                f"`{steps_str}` | `{_fmt_tok(d.get('avg_tokens_per_solved'))}` | "
                f"`{_fmt_pct(d.get('cache_hit_rate') if d else h.get('cache_hit_rate'))}` | "
                f"命中 {rec_cnt} / 静默 {sil_cnt} ({sil_note}) |"
            )
        lines.append("")

    # 2. 分桶净收益明细（候选主组）
    cand_id = str(verdict.get("candidate_arm_id") or "G2_rsi_recommended")
    cand_dev = arms_dev.get(cand_id)
    if cand_dev and isinstance(cand_dev.get("buckets"), dict):
        lines.extend(
            [
                f"## 二、`{cand_id}` 经验命中 vs 未命中静默分桶归因 (Dev)",
                "",
                "| 分桶子集 | 题数 | pass@1 | 过程 Rubric 均分 | 单题解决步数 | 单题解决 Token | 相对 G1 解决率变化 | 相对 G1 Token 变化 | 零噪声退化校验 |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for b_key, b_title in (("recalled", "经验命中子集 (Recalled)"), ("silent", "未命中静默子集 (Silent)")):
            b_obj = cand_dev["buckets"].get(b_key) or {}
            gain = b_obj.get("net_gain_vs_baseline") or {}
            st_val = f"{b_obj['avg_steps_per_solved']:.1f}" if b_obj.get("avg_steps_per_solved") is not None else "-"
            p_delta = f"{gain['pass_rate_delta'] * 100:+.1f}%" if gain.get("matched_task_count") else "-"
            t_delta = (
                f"{gain['tokens_per_solved_delta_pct'] * 100:+.1f}%"
                if gain.get("tokens_per_solved_delta_pct") is not None
                else "-"
            )
            z_ok = "PASS (0 退化)" if gain.get("zero_noise_degradation", True) else "FAIL (存在退化)"
            lines.append(
                f"| {b_title} | `{b_obj.get('task_count', 0)}` | `{_fmt_pct(b_obj.get('pass_at_1'))}` | "
                f"`{b_obj.get('avg_process_score', 0.0):.1f}` | `{st_val}` | "
                f"`{_fmt_tok(b_obj.get('avg_tokens_per_solved'))}` | `{p_delta}` | `{t_delta}` | {z_ok} |"
            )
        lines.append("")

    # 3. 三重门禁逐项审计
    gates = verdict.get("gates") if isinstance(verdict.get("gates"), dict) else {}
    if gates:
        lines.extend(["## 三、Hard-Holdout 三重硬门禁逐项结果", ""])
        for gk in ("gate_1", "gate_2", "gate_3"):
            g = gates.get(gk)
            if not isinstance(g, dict):
                continue
            mark = "PASS" if g.get("passed") else "BLOCKED"
            lines.append(f"- **{g.get('title_zh', gk)}**：`{mark}` — {g.get('reason_zh', '')}")
        lines.append("")

    # 4. 经验卡片溯源清单
    if cards:
        lines.extend(
            [
                "## 四、经验卡片与 Langfuse 轨迹溯源",
                "",
                "| 经验 ID | 诊断标签 | 可执行策略摘要 (≤200字) | 来源轨迹 (source_trace_ids) |",
                "| :--- | :--- | :--- | :--- |",
            ]
        )
        for idx, c in enumerate(cards, 1):
            cid = str(c.get("id") or c.get("experience_id") or f"exp-{idx}")
            tags = ", ".join(str(x) for x in (c.get("diagnostic_tags") or [])) or "-"
            strat = str(c.get("strategy") or c.get("content") or "").replace("\n", " ").strip()
            traces = ", ".join(str(x) for x in (c.get("source_trace_ids") or [])) or "-"
            lines.append(f"| `{cid}` | `{tags}` | {strat} | `{traces}` |")
        lines.append("")

    return "\n".join(lines)


def run_ablation_suite(
    *,
    dev_tasks: list[dict[str, Any]],
    holdout_tasks: list[dict[str, Any]],
    runner_fn: Callable[[dict[str, Any], dict[str, Any], str], dict[str, Any]],
    experience_cards: list[dict[str, Any]] | None = None,
    arms: list[dict[str, Any]] | None = None,
    candidate_arm_id: str = "G2_rsi_recommended",
    experience_pack_path: str = "",
) -> dict[str, Any]:
    """使用可注入 `runner_fn(arm_config, task, split)` 编排执行多组消融实验并输出三重门禁报告。"""
    matrix = build_ablation_matrix(experience_pack_path=experience_pack_path)
    selected_arms = arms if arms is not None else matrix["arms"]

    raw_dev_by_arm: dict[str, list[dict[str, Any]]] = {}
    raw_hold_by_arm: dict[str, list[dict[str, Any]]] = {}

    for arm in selected_arms:
        aid = str(arm["arm_id"])
        raw_dev_by_arm[aid] = [runner_fn(arm, task, "dev") for task in dev_tasks]
        raw_hold_by_arm[aid] = [runner_fn(arm, task, "hard_holdout") for task in holdout_tasks]

    g1_dev_trials = raw_dev_by_arm.get("G1_hard_guard") or next(iter(raw_dev_by_arm.values()), [])
    g1_hold_trials = raw_hold_by_arm.get("G1_hard_guard") or next(iter(raw_hold_by_arm.values()), [])

    dev_summaries: dict[str, dict[str, Any]] = {}
    hold_summaries: dict[str, dict[str, Any]] = {}
    for arm in selected_arms:
        aid = str(arm["arm_id"])
        base_d = g1_dev_trials if aid != "G1_hard_guard" else None
        base_h = g1_hold_trials if aid != "G1_hard_guard" else None
        dev_summaries[aid] = summarize_experiment_arm(
            raw_dev_by_arm[aid],
            arm_id=aid,
            arm_config=arm,
            split="dev",
            baseline_trials=base_d,
        )
        hold_summaries[aid] = summarize_experiment_arm(
            raw_hold_by_arm[aid],
            arm_id=aid,
            arm_config=arm,
            split="hard_holdout",
            baseline_trials=base_h,
        )

    cand_cfg = next((a for a in selected_arms if a["arm_id"] == candidate_arm_id), selected_arms[-1])
    cid = str(cand_cfg["arm_id"])
    verdict = evaluate_promotion_gates(
        experience_cards=experience_cards,
        baseline_dev=g1_dev_trials,
        candidate_dev=raw_dev_by_arm[cid],
        baseline_holdout=g1_hold_trials,
        candidate_holdout=raw_hold_by_arm[cid],
        candidate_arm=cand_cfg,
    )

    report = {
        "schema_version": "1.0",
        "generated_at": utc_now(),
        "candidate_arm_id": cid,
        "gate_verdict": verdict,
        "dev_summaries": dev_summaries,
        "holdout_summaries": hold_summaries,
        "experience_cards": list(experience_cards or []),
        "ablation_matrix": matrix,
    }
    report["markdown_report"] = render_ablation_markdown_report(report)
    return report


def probe_langfuse_health(base_url: str | None = None, *, timeout_s: float = 0.8) -> dict[str, Any]:
    """实时探测本机 Langfuse 服务（默认 http://127.0.0.1:3000/api/public/health）在线状态与版本号。"""
    host = (
        base_url
        or os.environ.get("LANGFUSE_BASE_URL")
        or os.environ.get("LANGFUSE_HOST")
        or DEFAULT_LANGFUSE_BASE_URL
    ).rstrip("/")
    health_url = f"{host}/api/public/health"
    try:
        req = urllib.request.Request(health_url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            payload = json.loads(raw) if raw.strip().startswith("{") else {}
            status_str = str(payload.get("status") or ("OK" if resp.status == 200 else resp.status))
            ver = str(payload.get("version") or "").strip()
            online = resp.status == 200 and status_str.upper() == "OK"
            return {
                "online": online,
                "base_url": host,
                "health_url": health_url,
                "status": status_str,
                "version": ver,
                "message": f"Langfuse 在线 (v{ver})" if (online and ver) else ("Langfuse 在线" if online else f"Langfuse 状态异常 ({status_str})"),
            }
    except (OSError, ValueError, urllib.error.URLError, urllib.error.HTTPError) as exc:
        return {
            "online": False,
            "base_url": host,
            "health_url": health_url,
            "status": "OFFLINE",
            "version": "",
            "message": f"本地 Langfuse ({host}) 未连接：{exc.__class__.__name__}",
        }


def _normalize_experience_card(raw: dict[str, Any], index: int, langfuse_base_url: str) -> dict[str, Any]:
    cid = str(raw.get("id") or raw.get("experience_id") or f"exp-{index:02d}").strip()
    strategy = str(
        raw.get("strategy")
        or raw.get("strategy_zh")
        or raw.get("actionable_strategy")
        or raw.get("content")
        or ""
    ).strip()
    trigger = str(
        raw.get("trigger")
        or raw.get("symptom")
        or raw.get("when_to_apply")
        or raw.get("failure_pattern")
        or raw.get("title")
        or ""
    ).strip()
    tags_raw = raw.get("diagnostic_tags") or raw.get("tags") or []
    tags = [str(x).strip() for x in tags_raw if str(x).strip()] if isinstance(tags_raw, list) else []

    traces_raw = (
        raw.get("source_trace_ids")
        if "source_trace_ids" in raw
        else (raw.get("source_trial_ids") or raw.get("trace_ids") or [])
    )
    if isinstance(traces_raw, str):
        trace_ids = [traces_raw.strip()] if traces_raw.strip() else []
    elif isinstance(traces_raw, list):
        trace_ids = [str(x).strip() for x in traces_raw if str(x).strip()]
    else:
        trace_ids = []

    trace_links = [
        {
            "trace_id": tid,
            "url": resolve_langfuse_trace_url(
                metadata={"langfuse_trace_id": tid},
                base_url=langfuse_base_url,
            ),
        }
        for tid in trace_ids
    ]

    return {
        "id": cid,
        "trigger": trigger,
        "strategy": strategy,
        "char_count": len(strategy),
        "within_200_chars": len(strategy) <= 200 and len(strategy) > 0,
        "diagnostic_tags": tags,
        "source_trace_ids": trace_ids,
        "source_trace_links": trace_links,
        "source_task_ids": [str(x) for x in (raw.get("source_task_ids") or []) if str(x).strip()],
    }


def _scan_archived_experience_cards(data_dir: Path, langfuse_base_url: str) -> tuple[list[dict[str, Any]], str]:
    candidate_paths = [
        data_dir / "rsi" / "experiences.jsonl",
        data_dir / "rsi" / "experience_pack" / ".openharness" / "experiences.jsonl",
        data_dir / "openharness" / "experiences.jsonl",
        data_dir / "openharness" / ".openharness" / "experiences.jsonl",
        data_dir / "experiences" / "experiences.jsonl",
    ]
    rsi_dir = data_dir / "rsi"
    if rsi_dir.is_dir():
        for extra_jsonl in sorted(rsi_dir.rglob("experiences.jsonl")):
            if extra_jsonl not in candidate_paths:
                candidate_paths.append(extra_jsonl)

    for path in candidate_paths:
        if not path.is_file():
            continue
        cards: list[dict[str, Any]] = []
        for idx, raw_line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                cards.append(_normalize_experience_card(item, idx, langfuse_base_url))
        if cards:
            rel = str(path.relative_to(data_dir)) if path.is_relative_to(data_dir) else path.name
            return cards, rel
    return [], ""


def _scan_archived_ablation_reports(data_dir: Path) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    candidates: list[Path] = []
    for folder in (data_dir / "rsi" / "ablation_reports", data_dir / "rsi", data_dir / "ablation"):
        if folder.is_dir():
            candidates.extend(sorted(folder.glob("*.json"), reverse=True))

    seen: set[Path] = set()
    for fp in candidates:
        resolved = fp.resolve()
        if resolved in seen or not fp.is_file():
            continue
        seen.add(resolved)
        try:
            obj = json.loads(fp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(obj, dict) and ("dev_summaries" in obj or "gate_verdict" in obj or "arms_results" in obj):
            reports.append(obj)
    return reports


def save_ablation_report(data_dir: Path, report: dict[str, Any], *, filename: str = "latest_ablation_report.json") -> str:
    """将真实完成的五维消融与门禁评估报告归档至 `.data/rsi/ablation_reports/`。"""
    out_dir = data_dir.resolve() / "rsi" / "ablation_reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "-", filename).strip("-") or "latest_ablation_report.json"
    if not safe_name.endswith(".json"):
        safe_name += ".json"
    target = out_dir / safe_name
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return f"rsi/ablation_reports/{safe_name}"


def load_rsi_workspace_overview(
    data_dir: Path,
    *,
    storage: Any = None,
    openharness_health: dict[str, Any] | None = None,
    langfuse_base_url: str | None = None,
) -> dict[str, Any]:
    """构建 `/api/rsi/overview` 真实状态视图（无实跑归档时严格返回空列表与真实待跑说明，绝不注入模拟跑分）。"""
    langfuse_status = probe_langfuse_health(langfuse_base_url)
    lf_host = langfuse_status["base_url"]
    matrix_spec = build_ablation_matrix()

    cards, cards_source = _scan_archived_experience_cards(data_dir, lf_host)
    archived_reports = _scan_archived_ablation_reports(data_dir)

    latest_report: dict[str, Any] | None = archived_reports[0] if archived_reports else None
    dev_summaries: dict[str, Any] = {}
    holdout_summaries: dict[str, Any] = {}
    promotion_verdict: dict[str, Any] | None = None

    if latest_report is not None:
        dev_summaries = dict(latest_report.get("dev_summaries") or {})
        holdout_summaries = dict(latest_report.get("holdout_summaries") or {})
        promotion_verdict = latest_report.get("gate_verdict")
        if not cards and isinstance(latest_report.get("experience_cards"), list):
            cards = [
                _normalize_experience_card(c, idx, lf_host)
                for idx, c in enumerate(latest_report["experience_cards"], 1)
                if isinstance(c, dict)
            ]
            cards_source = "archived_ablation_report"
    elif storage is not None and hasattr(storage, "list_trials"):
        # 若 SQLite 中已有真实 OpenHarness 运行记录，则按快照版本/档位真实聚合（无记录则保持为空）
        oh_trials = storage.list_trials(engine_type="openharness", include_patch=True, limit=500)
        if oh_trials:
            by_arm_split: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for tr in oh_trials:
                full_tr = storage.get_trial_detail(tr["id"]) if hasattr(storage, "get_trial_detail") else tr
                ver = str(full_tr.get("snapshot_version") or "openharness")
                sp = "hard_holdout" if str(full_tr.get("split")) in {"holdout", "hard_holdout"} else "dev"
                by_arm_split.setdefault((ver, sp), []).append(full_tr)
            for (ver, sp), t_list in by_arm_split.items():
                summary = summarize_experiment_arm(t_list, arm_id=ver, split=sp)
                summary.pop("trials_digest", None)
                if sp == "dev":
                    dev_summaries[ver] = summary
                else:
                    holdout_summaries[ver] = summary

    # 剥离冗长逐题 digest，保持 overview 载荷轻量清爽
    clean_dev = {}
    for k, v in dev_summaries.items():
        item = dict(v)
        item.pop("trials_digest", None)
        clean_dev[k] = item
    clean_hold = {}
    for k, v in holdout_summaries.items():
        item = dict(v)
        item.pop("trials_digest", None)
        clean_hold[k] = item

    progressive_comparison: list[dict[str, Any]] = []
    for aid in matrix_spec["core_arm_ids"]:
        if aid in clean_dev or aid in clean_hold:
            progressive_comparison.append(
                {
                    "arm_id": aid,
                    "arm_config": matrix_spec["arms_by_id"][aid],
                    "dev": clean_dev.get(aid),
                    "hard_holdout": clean_hold.get(aid),
                }
            )
    for aid in sorted(set(clean_dev.keys()) | set(clean_hold.keys())):
        if aid not in matrix_spec["arms_by_id"]:
            progressive_comparison.append(
                {
                    "arm_id": aid,
                    "arm_config": {"arm_id": aid, "label_zh": aid},
                    "dev": clean_dev.get(aid),
                    "hard_holdout": clean_hold.get(aid),
                }
            )

    factor_ablations: dict[str, list[dict[str, Any]]] = {}
    if clean_dev or clean_hold:
        for f_key, f_meta in matrix_spec["factors"].items():
            rows: list[dict[str, Any]] = []
            for aid in f_meta["arm_ids"]:
                if aid in clean_dev or aid in clean_hold:
                    rows.append(
                        {
                            "arm_id": aid,
                            "arm_config": matrix_spec["arms_by_id"][aid],
                            "dev": clean_dev.get(aid),
                            "hard_holdout": clean_hold.get(aid),
                        }
                    )
            if rows:
                factor_ablations[f_key] = rows

    has_runs = bool(clean_dev or clean_hold)
    has_cards = len(cards) > 0
    empty_msg = (
        ""
        if has_runs
        else "待导入/待运行实测批次，零虚假模拟数据（当前 .data/ 下尚无已归档的 OpenHarness 五维消融实跑记录）。"
    )

    return {
        "schema_version": "1.0",
        "has_archived_runs": has_runs,
        "has_experience_cards": has_cards,
        "empty_state_message_zh": empty_msg,
        "langfuse": langfuse_status,
        "openharness_engine": openharness_health or {},
        "ablation_matrix_spec": matrix_spec,
        "progressive_comparison": progressive_comparison,
        "dev_summaries": clean_dev,
        "holdout_summaries": clean_hold,
        "factor_ablations": factor_ablations,
        "promotion_verdict": promotion_verdict,
        "experience_cards": cards,
        "experience_cards_source": cards_source,
        "archived_reports_count": len(archived_reports),
    }
