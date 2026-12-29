"""幂等真数据迁移器：从本仓自包含归档 `.data/seed_archive/self_evolve/` 无损迁入 SWE-bench_Lite 轨迹、自循环演进账本与 Terminal-Bench 2 官方题库。

严格遵守只读与自包含铁律：
- 默认读取本仓自包含种子归档 `.data/seed_archive/self_evolve/` 与裸 Git 缓存 `.data/repos/*.git`（零外部工作区依赖）
- 默认从 `.data/terminal-bench-2` 或环境变量 `TERMINAL_BENCH_2_DIR` 只读接入官方终端任务定义
- 绝不向外部目录写入、修改或删除任何字节。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .benchmarks_ingestor import (
    DEFAULT_SWEBENCH_PARQUET,
    DEFAULT_TERMINAL_BENCH_2_DIR,
    ensure_builtin_suites,
    ingest_swebench_golden_tasks,
    ingest_terminal_bench_2_tasks,
    rebind_self_contained_repo_paths,
    resolve_self_evolve_seed_dir,
)
from .common import FAILURE_CLASSES
from .engine_adapters import DEFAULT_CODEX_BIN, DEFAULT_PI_BIN
from .storage import EvalStorage, compute_snapshot_diff
from .trajectory import parse_pi_jsonl_to_standard_trajectory
from .verifier import classify_failure


FROZEN_SEED_MODEL = "openai-compatible/deepseek-v3"

SNAPSHOT_FILES_MAP = [
    ("v0", "snap-pi-v0", None, "v0_baseline.json", "baseline"),
    ("v1", "snap-pi-v1", "snap-pi-v0", "v1_localize_edit_verify.json", "promoted"),
    ("v2_rejected", "snap-pi-v2-rejected", "snap-pi-v1", "v2_rejected_bounded_localize_verify.json", "rejected_dev"),
    ("v2", "snap-pi-v2", "snap-pi-v1", "v2_definition_site_verify_digest.json", "rejected_dev"),
]

FINAL_RUN_DIRS_MAP = [
    ("v0", "run-seed-swe-dev-v0", "SWE-bench Lite · Dev 集 (v0 基线)", "snap-pi-v0", "v0", "dev"),
    ("v1", "run-seed-swe-dev-v1", "SWE-bench Lite · Dev 集 (v1 定位-编辑-验证 · 晋级)", "snap-pi-v1", "v1", "dev"),
    (
        "v2_rejected",
        "run-seed-swe-dev-v2-rejected",
        "SWE-bench Lite · Dev 集 (v2_rejected 硬预算限步 · 门禁回滚)",
        "snap-pi-v2-rejected",
        "v2_rejected",
        "dev",
    ),
    (
        "v2",
        "run-seed-swe-dev-v2",
        "SWE-bench Lite · Dev 集 (v2 定义处定位+摘要验证 · 成本超限回滚)",
        "snap-pi-v2",
        "v2",
        "dev",
    ),
    ("v0_holdout", "run-seed-swe-holdout-v0", "SWE-bench Lite · Holdout 盲测集 (v0 基线)", "snap-pi-v0", "v0", "holdout"),
    (
        "v1_holdout",
        "run-seed-swe-holdout-v1",
        "SWE-bench Lite · Holdout 盲测集 (v1 晋级版)",
        "snap-pi-v1",
        "v1",
        "holdout",
    ),
    (
        "v2_holdout",
        "run-seed-swe-holdout-v2",
        "SWE-bench Lite · Holdout 事后盲测审计 (v2 候选)",
        "snap-pi-v2",
        "v2",
        "holdout",
    ),
]


def ensure_builtin_targets_and_templates(storage: EvalStorage) -> None:
    storage.upsert_target(
        {
            "id": "target-pi",
            "engine_type": "pi",
            "name": "Pi 可进化引擎",
            "binary_path": DEFAULT_PI_BIN,
            "description": "主力 Coding Agent 引擎，支持无会话 JSON 事件流、原生 .ts 插件 (-e)、提示词追加与提交前自检回路。",
            "capabilities": {
                "supports_extensions": True,
                "supports_prompt_append": True,
                "supports_pre_submit": True,
                "m3_export_ready": True,
            },
        }
    )
    storage.upsert_target(
        {
            "id": "target-codex",
            "engine_type": "codex",
            "name": "Codex CLI 标杆引擎",
            "binary_path": DEFAULT_CODEX_BIN,
            "description": "外部标杆 CLI Agent，非交互 JSONL 模式执行并提取纯净 git diff。",
            "capabilities": {
                "supports_extensions": False,
                "supports_prompt_append": True,
                "supports_pre_submit": False,
            },
        }
    )
    storage.upsert_target(
        {
            "id": "target-dsh",
            "engine_type": "dsh",
            "name": "DeepSeek Harness (DSH)",
            "binary_path": "dsh",
            "description": "DeepSeek Harness 本地 Headless 与 Harbor Linux 容器执行引擎。",
            "capabilities": {
                "supports_extensions": False,
                "supports_prompt_append": True,
                "supports_harbor_docker": True,
            },
        }
    )

    # 注册 Codex 与 DSH 的标准待测配置快照模板（不生成任何假跑分记录，仅供发起真实横评勾选）
    storage.upsert_snapshot(
        {
            "id": "snap-codex-baseline",
            "target_id": "target-codex",
            "engine_type": "codex",
            "name": "Codex CLI · 标准基线",
            "version": "v0",
            "model_id": "openai/gpt-4.1",
            "provider": "openai",
            "system_prompt_append": "",
            "budget": {"timeout_s": 240},
            "changes_summary": "Codex CLI 非交互标杆基线配置",
            "status": "baseline",
            "created_by": "seed_importer",
        }
    )
    storage.upsert_snapshot(
        {
            "id": "snap-dsh-baseline",
            "target_id": "target-dsh",
            "engine_type": "dsh",
            "name": "DeepSeek Harness · Headless 基线",
            "version": "v0",
            "model_id": "deepseek/deepseek-chat",
            "provider": "deepseek",
            "system_prompt_append": "",
            "budget": {"timeout_s": 240},
            "changes_summary": "DeepSeek Harness Headless / Harbor 标准基线配置",
            "status": "baseline",
            "created_by": "seed_importer",
        }
    )


def _compute_transition_matrix(
    from_outcomes: dict[str, str],
    to_outcomes: dict[str, str],
) -> dict[str, dict[str, int]]:
    states = [*FAILURE_CLASSES, "resolved"]
    matrix: dict[str, dict[str, int]] = {s: {t: 0 for t in states} for s in states}
    for task_id, s_from in from_outcomes.items():
        s_to = to_outcomes.get(task_id)
        if s_from in matrix and s_to in matrix[s_from]:
            matrix[s_from][s_to] += 1
    return matrix


def run_idempotent_seed_migration(
    storage: EvalStorage,
    *,
    seed_dir: Path | None = None,
    tb2_dir: Path | None = None,
    parquet_path: Path | None = None,
    force_reparse_trajectories: bool = False,
) -> dict[str, Any]:
    """幂等执行全量种子真数据迁入。若已迁入且非强制重解析，则极速跳过已存在轨迹文件。"""
    ensure_builtin_suites(storage)
    ensure_builtin_targets_and_templates(storage)

    swe_res = ingest_swebench_golden_tasks(storage, seed_dir=seed_dir, parquet_path=parquet_path)
    tb2_res = ingest_terminal_bench_2_tasks(storage, tasks_root=tb2_dir)
    rebind_self_contained_repo_paths(storage)

    base_seed = resolve_self_evolve_seed_dir(seed_dir, storage.data_dir)
    if not base_seed.is_dir():
        return {
            "swebench_tasks": swe_res,
            "terminal_bench_2_tasks": tb2_res,
            "seed_runs_imported": 0,
            "trials_imported": 0,
            "note": f"未检测到 {base_seed}，仅完成本地题库初始化",
        }

    # 1. 导入四个真实 Pi 演进快照 (v0 / v1 / v2_rejected / v2)
    snapshots_by_ver: dict[str, dict[str, Any]] = {}
    for ver_label, snap_id, parent_id, filename, status in SNAPSHOT_FILES_MAP:
        snap_file = base_seed / "snapshots" / filename
        if not snap_file.is_file():
            continue
        raw_snap = json.loads(snap_file.read_text(encoding="utf-8"))
        saved = storage.upsert_snapshot(
            {
                "id": snap_id,
                "target_id": "target-pi",
                "engine_type": "pi",
                "name": f"Pi · {raw_snap.get('name', ver_label)}",
                "version": ver_label,
                "parent_snapshot_id": parent_id,
                "model_id": FROZEN_SEED_MODEL,
                "provider": "openai-compatible",
                "pi_extensions": [],
                "aux_tools": raw_snap.get("aux_tools") or [],
                "skills": raw_snap.get("skills") or [],
                "system_prompt_append": raw_snap.get("system_prompt_append") or "",
                "pre_submit_check": raw_snap.get("pre_submit_check") or {},
                "budget": raw_snap.get("limits") or {"timeout_s": 150},
                "targeted_failures": raw_snap.get("targeted_failures") or [],
                "changes_summary": raw_snap.get("changes") or "",
                "status": status,
                "created_by": raw_snap.get("created_by") or "seed_importer",
            }
        )
        snapshots_by_ver[ver_label] = saved

    # 2. 导入 runs/final/ 下的 7 个真实批次、共 68 条完整轨迹 + model_patch.diff + verdict.json
    internal_tasks: dict[str, dict[str, Any]] = {}
    for t in storage.list_tasks_public(suite_id="swebench-lite", limit=500):
        internal_tasks[t["id"]] = storage.get_task_internal(t["id"])

    imported_trials = 0
    imported_runs = 0
    per_run_outcomes: dict[str, dict[str, str]] = {}

    for folder_name, run_id, run_title, snap_id, ver_label, split_name in FINAL_RUN_DIRS_MAP:
        run_folder = base_seed / "runs" / "final" / folder_name
        if not run_folder.is_dir() or snap_id not in {s["id"] for s in snapshots_by_ver.values()}:
            continue
        instance_dirs = sorted(
            p for p in run_folder.iterdir() if p.is_dir() and (p / "record.json").is_file()
        )
        if not instance_dirs:
            continue

        task_ids = [p.name for p in instance_dirs if p.name in internal_tasks]
        storage.upsert_eval_run(
            {
                "id": run_id,
                "name": run_title,
                "suite_id": "swebench-lite",
                "split_filter": split_name,
                "snapshot_ids": [snap_id],
                "task_ids": task_ids,
                "repetitions_k": 1,
                "max_concurrency": 2,
                "status": "completed",
                "progress_completed": len(task_ids),
                "progress_total": len(task_ids),
                "source_tag": "seed_archive",
            }
        )
        imported_runs += 1
        per_run_outcomes[folder_name] = {}

        for inst_dir in instance_dirs:
            iid = inst_dir.name
            task_obj = internal_tasks.get(iid)
            if not task_obj:
                continue
            record = json.loads((inst_dir / "record.json").read_text(encoding="utf-8"))
            verdict_path = inst_dir / "verdict.json"
            verdict = (
                json.loads(verdict_path.read_text(encoding="utf-8"))
                if verdict_path.is_file()
                else (record.get("verdict") or {})
            )
            patch_path = inst_dir / "model_patch.diff"
            patch_text = patch_path.read_text(encoding="utf-8", errors="replace") if patch_path.is_file() else ""

            meta = record.get("meta") or {}
            total_usage = meta.get("total_usage") or {}
            resolved = bool(record.get("resolved", verdict.get("resolved", False)))
            turns = int(meta.get("total_turns") or 0)
            total_tokens = int(total_usage.get("totalTokens") or 0)
            n_attempts = int(meta.get("n_attempts") or 1)
            ran_tests = bool(meta.get("ran_tests", False))
            elapsed_s = float(meta.get("elapsed_s") or 0.0)
            timed_out = any(bool(a.get("timed_out")) for a in (meta.get("attempts") or []))

            failure_class = classify_failure(
                resolved=resolved,
                model_patch=patch_text,
                verdict=verdict,
                turns=turns,
                total_tokens=total_tokens,
                attempts=n_attempts,
                ran_tests=ran_tests,
                gold_patch=str(task_obj.get("gold_patch") or ""),
            )
            per_run_outcomes[folder_name][iid] = "resolved" if resolved else (failure_class or "empty_or_invalid_patch")

            trial_id = f"trial-{folder_name.replace('_', '-')}-{iid}"
            rel_traj = f"trajectories/{run_id}/{trial_id}.jsonl"
            legacy = f"trajectories/{run_id}/{trial_id}.json"
            if not (storage.data_dir / rel_traj).exists() and (storage.data_dir / legacy).is_file():
                rel_traj = legacy
            traj_target = storage.data_dir / rel_traj
            events_path = inst_dir / "events.jsonl"
            if (force_reparse_trajectories or not traj_target.is_file()) and events_path.is_file():
                raw_events = events_path.read_text(encoding="utf-8", errors="replace")
                std_traj = parse_pi_jsonl_to_standard_trajectory(
                    raw_events,
                    model_id=FROZEN_SEED_MODEL,
                    snapshot_version=ver_label,
                    task_id=iid,
                    duration_s=elapsed_s,
                )
                rel_traj = storage.save_trajectory_file(run_id, trial_id, std_traj)

            tool_counts = meta.get("total_tool_counts") or {}
            p2p_failed = verdict.get("p2p_failed") or []

            storage.upsert_trial_result(
                {
                    "id": trial_id,
                    "eval_run_id": run_id,
                    "suite_id": "swebench-lite",
                    "task_id": iid,
                    "snapshot_id": snap_id,
                    "engine_type": "pi",
                    "model_id": FROZEN_SEED_MODEL,
                    "snapshot_version": ver_label,
                    "split": split_name,
                    "repetition_index": 1,
                    "status": "completed",
                    "resolved": resolved,
                    "failure_class": failure_class,
                    "input_tokens": int(total_usage.get("input") or 0),
                    "output_tokens": int(total_usage.get("output") or 0),
                    "cache_read_tokens": int(total_usage.get("cacheRead") or 0),
                    "cache_write_tokens": int(total_usage.get("cacheWrite") or 0),
                    "total_tokens": total_tokens,
                    "estimated_cost": float(meta.get("total_cost") or 0.0),
                    "duration_s": elapsed_s,
                    "turns": turns,
                    "attempts": n_attempts,
                    "tool_calls_count": sum(int(v) for v in tool_counts.values()),
                    "tool_counts": tool_counts,
                    "f2p_pass": int(verdict.get("f2p_pass") or 0),
                    "f2p_total": int(verdict.get("f2p_total") or 0),
                    "p2p_pass": int(verdict.get("p2p_pass") or 0),
                    "p2p_total": int(verdict.get("p2p_total") or 0),
                    "p2p_regressions": len(p2p_failed),
                    "apply_ok": bool(verdict.get("apply_ok", False)),
                    "ran_tests": ran_tests,
                    "timed_out": timed_out,
                    "model_patch": patch_text,
                    "verdict": verdict,
                    "trajectory_relpath": rel_traj,
                    "meta": {
                        "attempts": meta.get("attempts") or [],
                        "pre_submit_checks": meta.get("pre_submit_checks") or [],
                        "untracked_files": record.get("untracked_files") or [],
                        "final_text": meta.get("final_text") or "",
                        "commands": meta.get("commands") or [],
                        "errors": meta.get("errors") or [],
                        "source": "seed_archive/self_evolve/runs/final",
                    },
                }
            )
            imported_trials += 1

        storage.refresh_eval_run_metrics(run_id)

    # 3. 导入四代自循环演进实验账本 (v0 -> v1 -> v2_rejected -> v2)
    ledger_path = base_seed / "runs" / "ledger.json"
    ledger_entries = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.is_file() else []
    ledger_by_ver = {str(item.get("version")): item for item in ledger_entries if isinstance(item, dict)}

    exp_id = "evo-swebench-lite-pi"
    transition_v0_v1 = _compute_transition_matrix(
        per_run_outcomes.get("v0", {}),
        per_run_outcomes.get("v1", {}),
    )
    transition_v0_v2 = _compute_transition_matrix(
        per_run_outcomes.get("v0", {}),
        per_run_outcomes.get("v2", {}),
    )

    storage.upsert_evolution_experiment(
        {
            "id": exp_id,
            "name": "SWE-bench Lite · Pi Harness 四代自循环调优实录",
            "suite_id": "swebench-lite",
            "engine_type": "pi",
            "frozen_model_id": FROZEN_SEED_MODEL,
            "baseline_snapshot_id": "snap-pi-v0",
            "incumbent_snapshot_id": "snap-pi-v1",
            "dev_task_count": 8,
            "holdout_task_count": 12,
            "status": "completed",
            "gate_policy": {
                "stage_1_dev_gate": "Dev 解决数严格高于当前在位快照，或解决数持平且单题解决 Token 成本下降；老测试误伤数必须为 0",
                "stage_2_holdout_gate": "12 道物理隔离盲测集 (Holdout) 解决率不发生回退，诊断器与变异器代码级禁止读取 Holdout 数据",
                "incumbent_version": "v1",
            },
            "transition_matrix": {
                "dev_v0_to_v1": transition_v0_v1,
                "dev_v0_to_v2": transition_v0_v2,
                "per_split_outcomes": per_run_outcomes,
            },
            "m2_extension_slots": [
                {
                    "slot": "ast-symbol-navigator.ts",
                    "title": "原生符号与定义定位插件",
                    "target_failure": "localization_miss",
                    "status": "M2 接入",
                },
                {
                    "slot": "scoped-file-slicer.ts",
                    "title": "受控窗口切片与防全盘扫描守卫",
                    "target_failure": "context_bloat_or_loop",
                    "status": "M2 接入",
                },
                {
                    "slot": "pytest-failure-digest.ts",
                    "title": "长测试输出自动折叠与断言提取器",
                    "target_failure": "context_bloat_or_loop",
                    "status": "M2 接入",
                },
                {
                    "slot": "pre-submit-verifier-hook.ts",
                    "title": "提交前非空补丁与回归自检拦截器",
                    "target_failure": "empty_or_invalid_patch / premature_stop_unverified",
                    "status": "M2 接入",
                },
            ],
        }
    )

    generation_specs = [
        (0, "v0", "snap-pi-v0", None, "run-seed-swe-dev-v0", "run-seed-swe-holdout-v0", False),
        (1, "v1", "snap-pi-v1", "v0", "run-seed-swe-dev-v1", "run-seed-swe-holdout-v1", False),
        (2, "v2_rejected", "snap-pi-v2-rejected", "v1", "run-seed-swe-dev-v2-rejected", None, False),
        (3, "v2", "snap-pi-v2", "v1", "run-seed-swe-dev-v2", "run-seed-swe-holdout-v2", True),
    ]

    v1_dev_tps: float | None = None
    for order_idx, ver_label, snap_id, parent_ver, dev_run_id, hold_run_id, hold_audit_only in generation_specs:
        snap_obj = snapshots_by_ver.get(ver_label)
        if not snap_obj:
            continue
        parent_obj = snapshots_by_ver.get(parent_ver) if parent_ver else None
        diff_obj = compute_snapshot_diff(parent_obj, snap_obj)
        ledger_item = ledger_by_ver.get(ver_label, {})

        dev_run = storage.get_eval_run(dev_run_id)
        dev_m = (dev_run.get("summary_metrics") or {}).get("overall") or {}
        if ver_label == "v1":
            v1_dev_tps = dev_m.get("tokens_per_solved")

        hold_m: dict[str, Any] = {}
        if hold_run_id:
            try:
                hold_run = storage.get_eval_run(hold_run_id)
                hold_m = (hold_run.get("summary_metrics") or {}).get("overall") or {}
            except Exception:
                hold_m = {}

        # 为工程师展示自然直白的门禁结论说明
        if ver_label == "v0":
            reason_cn = "初始基线（仅传入原始 Issue 描述，无 ACI 辅助工具与提交前自检）：Dev 2/8 (25.0%)，4 题因超时或空补丁失败"
        elif ver_label == "v1":
            reason_cn = "晋级为当前在位版：Dev 解决率 25.0% → 62.5% (2/8 → 5/8)，单题解决成本下降 24.6%，Holdout 盲测 9/12 (75.0%) 无回退"
        elif ver_label == "v2_rejected":
            reason_cn = "Dev 门禁拦截回滚至 v1：硬命令次数上限与移除 related_tests 导致解决数回退至 4/8 (50.0% < 在位 v1 的 62.5%)"
        else:
            cost_delta_pct = ""
            if v1_dev_tps and dev_m.get("tokens_per_solved"):
                pct = ((float(dev_m["tokens_per_solved"]) - float(v1_dev_tps)) / float(v1_dev_tps)) * 100.0
                cost_delta_pct = f"，且单题解决 Token 成本较 v1 上升 +{pct:.1f}%"
            reason_cn = f"Dev 门禁拦截回滚至 v1：Dev 解决数 5/8 (62.5%) 未超越在位 v1{cost_delta_pct}（Holdout 9/12 为闭环后独立盲测审计）"

        storage.upsert_snapshot_generation(
            {
                "id": f"{exp_id}::{ver_label}",
                "experiment_id": exp_id,
                "generation_order": order_idx,
                "version_label": ver_label,
                "snapshot_id": snap_id,
                "parent_version_label": parent_ver,
                "dev_eval_run_id": dev_run_id,
                "holdout_eval_run_id": hold_run_id,
                "status": str(ledger_item.get("status") or snap_obj["status"]),
                "targeted_failures": ledger_item.get("targeted_failures") or snap_obj.get("targeted_failures") or [],
                "dev_resolved": int(dev_m.get("resolved_trials") or 0),
                "dev_total": int(dev_m.get("total_tasks") or 8),
                "dev_pass_rate": float(dev_m.get("pass_at_1") or 0.0),
                "dev_tokens_total": int(dev_m.get("tokens_total") or 0),
                "dev_tokens_per_solved": dev_m.get("tokens_per_solved"),
                "dev_avg_turns": float(dev_m.get("avg_turns") or 0.0),
                "dev_avg_duration_s": float(dev_m.get("avg_duration_s") or 0.0),
                "dev_p2p_regressions": int(dev_m.get("p2p_failed_tests") or 0),
                "dev_failure_counts": dev_m.get("failure_counts") or {},
                "holdout_resolved": int(hold_m["resolved_trials"]) if hold_m else None,
                "holdout_total": int(hold_m["total_tasks"]) if hold_m else None,
                "holdout_pass_rate": float(hold_m["pass_at_1"]) if hold_m else None,
                "holdout_tokens_total": int(hold_m["tokens_total"]) if hold_m else None,
                "holdout_tokens_per_solved": hold_m.get("tokens_per_solved") if hold_m else None,
                "holdout_is_audit_only": hold_audit_only,
                "holdout_failure_counts": hold_m.get("failure_counts") or {},
                "decision_reason": reason_cn,
                "changes_summary": str(ledger_item.get("changes") or snap_obj.get("changes_summary") or ""),
                "config_diff": diff_obj,
            }
        )

    return {
        "swebench_tasks": swe_res,
        "terminal_bench_2_tasks": tb2_res,
        "snapshots_imported": len(snapshots_by_ver),
        "eval_runs_imported": imported_runs,
        "trials_imported": imported_trials,
        "evolution_experiment_id": exp_id,
        "parquet_source": str(parquet_path or DEFAULT_SWEBENCH_PARQUET),
        "tb2_source": str(tb2_dir or DEFAULT_TERMINAL_BENCH_2_DIR),
    }
