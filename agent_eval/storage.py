"""Agent-Eval 2.0 核心存储与领域持久化层（SQLite + .data/trajectories 结构化轨迹文件）。

覆盖四大核心实体域（并预留 M2 自循环与 M3 一键导出字段）：
1. BenchmarkSuite / TaskInstance（题库与单题实例）
2. HarnessTarget / HarnessSnapshot（引擎目标与不可变配置快照）
3. EvalRun / TrialResult（横评批次与单题 k 次运行记录）
4. EvolutionExperiment / SnapshotGeneration（自循环演进实验与代际门禁账本）
"""
from __future__ import annotations

import difflib
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from typing import Any, Iterable

from .common import (
    FAILURE_CLASSES,
    EvalError,
    compute_admission_tier,
    content_hash,
    new_id,
    redact,
    utc_now,
)


SCHEMA_V2 = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS benchmark_suites (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    suite_kind TEXT NOT NULL,
    source TEXT NOT NULL,
    sandbox_mode TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS task_instances (
    id TEXT PRIMARY KEY,
    suite_id TEXT NOT NULL,
    instance_key TEXT NOT NULL,
    title TEXT NOT NULL,
    repo TEXT NOT NULL DEFAULT '',
    repo_path TEXT NOT NULL DEFAULT '',
    base_commit TEXT NOT NULL DEFAULT '',
    split TEXT NOT NULL DEFAULT 'dev',
    difficulty TEXT,
    category TEXT NOT NULL DEFAULT '',
    problem_statement TEXT NOT NULL,
    hints_text TEXT NOT NULL DEFAULT '',
    test_command TEXT NOT NULL DEFAULT '',
    test_patch TEXT NOT NULL DEFAULT '',
    gold_patch TEXT NOT NULL DEFAULT '',
    fail_to_pass_json TEXT NOT NULL DEFAULT '[]',
    pass_to_pass_json TEXT NOT NULL DEFAULT '[]',
    verifier_config_json TEXT NOT NULL DEFAULT '{}',
    tags_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(suite_id) REFERENCES benchmark_suites(id),
    UNIQUE(suite_id, instance_key)
);
CREATE INDEX IF NOT EXISTS idx_tasks_suite_split ON task_instances(suite_id, split, repo);

CREATE TABLE IF NOT EXISTS harness_targets (
    id TEXT PRIMARY KEY,
    engine_type TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    binary_path TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    capabilities_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS harness_snapshots (
    id TEXT PRIMARY KEY,
    target_id TEXT NOT NULL,
    engine_type TEXT NOT NULL,
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    parent_snapshot_id TEXT,
    model_id TEXT NOT NULL,
    provider TEXT NOT NULL DEFAULT '',
    pi_extensions_json TEXT NOT NULL DEFAULT '[]',
    aux_tools_json TEXT NOT NULL DEFAULT '[]',
    skills_json TEXT NOT NULL DEFAULT '[]',
    system_prompt_append TEXT NOT NULL DEFAULT '',
    pre_submit_check_json TEXT NOT NULL DEFAULT '{}',
    budget_json TEXT NOT NULL DEFAULT '{}',
    targeted_failures_json TEXT NOT NULL DEFAULT '[]',
    changes_summary TEXT NOT NULL DEFAULT '',
    export_bundle_json TEXT NOT NULL DEFAULT '{}',
    extra_config_json TEXT NOT NULL DEFAULT '{}',
    config_hash TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    created_by TEXT NOT NULL DEFAULT 'human',
    created_at TEXT NOT NULL,
    FOREIGN KEY(target_id) REFERENCES harness_targets(id)
);
CREATE INDEX IF NOT EXISTS idx_snapshots_engine_model ON harness_snapshots(engine_type, model_id, version);

CREATE TABLE IF NOT EXISTS eval_runs (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    suite_id TEXT NOT NULL,
    split_filter TEXT NOT NULL DEFAULT 'all',
    snapshot_ids_json TEXT NOT NULL DEFAULT '[]',
    task_ids_json TEXT NOT NULL DEFAULT '[]',
    repetitions_k INTEGER NOT NULL DEFAULT 1,
    max_concurrency INTEGER NOT NULL DEFAULT 2,
    status TEXT NOT NULL DEFAULT 'queued',
    progress_completed INTEGER NOT NULL DEFAULT 0,
    progress_total INTEGER NOT NULL DEFAULT 0,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    summary_metrics_json TEXT NOT NULL DEFAULT '{}',
    source_tag TEXT NOT NULL DEFAULT 'live_eval',
    error_message TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(suite_id) REFERENCES benchmark_suites(id)
);
CREATE INDEX IF NOT EXISTS idx_eval_runs_suite ON eval_runs(suite_id, created_at DESC);

CREATE TABLE IF NOT EXISTS trial_results (
    id TEXT PRIMARY KEY,
    eval_run_id TEXT NOT NULL,
    suite_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    snapshot_id TEXT NOT NULL,
    engine_type TEXT NOT NULL,
    model_id TEXT NOT NULL,
    snapshot_version TEXT NOT NULL,
    split TEXT NOT NULL DEFAULT 'dev',
    repetition_index INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'queued',
    resolved INTEGER NOT NULL DEFAULT 0,
    failure_class TEXT,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost REAL NOT NULL DEFAULT 0.0,
    duration_s REAL NOT NULL DEFAULT 0.0,
    turns INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 1,
    tool_calls_count INTEGER NOT NULL DEFAULT 0,
    tool_counts_json TEXT NOT NULL DEFAULT '{}',
    f2p_pass INTEGER NOT NULL DEFAULT 0,
    f2p_total INTEGER NOT NULL DEFAULT 0,
    p2p_pass INTEGER NOT NULL DEFAULT 0,
    p2p_total INTEGER NOT NULL DEFAULT 0,
    p2p_regressions INTEGER NOT NULL DEFAULT 0,
    apply_ok INTEGER NOT NULL DEFAULT 0,
    ran_tests INTEGER NOT NULL DEFAULT 0,
    timed_out INTEGER NOT NULL DEFAULT 0,
    model_patch TEXT NOT NULL DEFAULT '',
    verdict_json TEXT NOT NULL DEFAULT '{}',
    trajectory_relpath TEXT NOT NULL DEFAULT '',
    meta_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    FOREIGN KEY(eval_run_id) REFERENCES eval_runs(id),
    FOREIGN KEY(task_id) REFERENCES task_instances(id),
    FOREIGN KEY(snapshot_id) REFERENCES harness_snapshots(id),
    UNIQUE(eval_run_id, task_id, snapshot_id, repetition_index)
);
CREATE INDEX IF NOT EXISTS idx_trials_run ON trial_results(eval_run_id, task_id);
CREATE INDEX IF NOT EXISTS idx_trials_task_snap ON trial_results(task_id, snapshot_id);
CREATE INDEX IF NOT EXISTS idx_trials_filter ON trial_results(suite_id, engine_type, model_id, resolved);

CREATE TABLE IF NOT EXISTS evolution_experiments (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    suite_id TEXT NOT NULL,
    engine_type TEXT NOT NULL,
    frozen_model_id TEXT NOT NULL,
    baseline_snapshot_id TEXT NOT NULL,
    incumbent_snapshot_id TEXT NOT NULL,
    dev_task_count INTEGER NOT NULL DEFAULT 0,
    holdout_task_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'completed',
    gate_policy_json TEXT NOT NULL DEFAULT '{}',
    transition_matrix_json TEXT NOT NULL DEFAULT '{}',
    m2_extension_slots_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(suite_id) REFERENCES benchmark_suites(id)
);

CREATE TABLE IF NOT EXISTS snapshot_generations (
    id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL,
    generation_order INTEGER NOT NULL,
    version_label TEXT NOT NULL,
    snapshot_id TEXT NOT NULL,
    parent_version_label TEXT,
    dev_eval_run_id TEXT,
    holdout_eval_run_id TEXT,
    status TEXT NOT NULL,
    targeted_failures_json TEXT NOT NULL DEFAULT '[]',
    dev_resolved INTEGER NOT NULL DEFAULT 0,
    dev_total INTEGER NOT NULL DEFAULT 0,
    dev_pass_rate REAL NOT NULL DEFAULT 0.0,
    dev_tokens_total INTEGER NOT NULL DEFAULT 0,
    dev_tokens_per_solved REAL,
    dev_avg_turns REAL NOT NULL DEFAULT 0.0,
    dev_avg_duration_s REAL NOT NULL DEFAULT 0.0,
    dev_p2p_regressions INTEGER NOT NULL DEFAULT 0,
    dev_failure_counts_json TEXT NOT NULL DEFAULT '{}',
    holdout_resolved INTEGER,
    holdout_total INTEGER,
    holdout_pass_rate REAL,
    holdout_tokens_total INTEGER,
    holdout_tokens_per_solved REAL,
    holdout_is_audit_only INTEGER NOT NULL DEFAULT 0,
    holdout_failure_counts_json TEXT NOT NULL DEFAULT '{}',
    decision_reason TEXT NOT NULL DEFAULT '',
    changes_summary TEXT NOT NULL DEFAULT '',
    config_diff_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY(experiment_id) REFERENCES evolution_experiments(id),
    FOREIGN KEY(snapshot_id) REFERENCES harness_snapshots(id),
    UNIQUE(experiment_id, version_label)
);
CREATE INDEX IF NOT EXISTS idx_generations_exp ON snapshot_generations(experiment_id, generation_order);

CREATE TABLE IF NOT EXISTS pi_extensions_registry (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    file_path TEXT NOT NULL,
    level TEXT NOT NULL DEFAULT 'level1_builtin',
    title TEXT NOT NULL DEFAULT '',
    target_failure TEXT NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    parent_extension_id TEXT,
    source_code TEXT NOT NULL DEFAULT '',
    default_params_json TEXT NOT NULL DEFAULT '{}',
    syntax_ok INTEGER NOT NULL DEFAULT 0,
    security_ok INTEGER NOT NULL DEFAULT 0,
    smoke_ok INTEGER NOT NULL DEFAULT 0,
    registered_tools_json TEXT NOT NULL DEFAULT '[]',
    registered_handlers_json TEXT NOT NULL DEFAULT '[]',
    validation_errors_json TEXT NOT NULL DEFAULT '[]',
    validation_report_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'verified',
    created_by TEXT NOT NULL DEFAULT 'builtin',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pi_sync_audits (
    id TEXT PRIMARY KEY,
    action TEXT NOT NULL,
    snapshot_id TEXT,
    snapshot_version TEXT NOT NULL DEFAULT '',
    backup_id TEXT NOT NULL DEFAULT '',
    target_dir TEXT NOT NULL,
    files_changed_json TEXT NOT NULL DEFAULT '[]',
    smoke_ok INTEGER NOT NULL DEFAULT 0,
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
"""

_JSON_COLS = {
    "metadata_json": "metadata",
    "fail_to_pass_json": "fail_to_pass",
    "pass_to_pass_json": "pass_to_pass",
    "verifier_config_json": "verifier_config",
    "tags_json": "tags",
    "capabilities_json": "capabilities",
    "pi_extensions_json": "pi_extensions",
    "aux_tools_json": "aux_tools",
    "skills_json": "skills",
    "pre_submit_check_json": "pre_submit_check",
    "budget_json": "budget",
    "targeted_failures_json": "targeted_failures",
    "export_bundle_json": "export_bundle",
    "extra_config_json": "extra_config",
    "snapshot_ids_json": "snapshot_ids",
    "task_ids_json": "task_ids",
    "summary_metrics_json": "summary_metrics",
    "tool_counts_json": "tool_counts",
    "verdict_json": "verdict",
    "meta_json": "meta",
    "gate_policy_json": "gate_policy",
    "transition_matrix_json": "transition_matrix",
    "m2_extension_slots_json": "m2_extension_slots",
    "dev_failure_counts_json": "dev_failure_counts",
    "holdout_failure_counts_json": "holdout_failure_counts",
    "config_diff_json": "config_diff",
    "attribution_json": "attribution",
    "validation_json": "validation",
    "plugin_triggers_json": "plugin_triggers",
    "improved_tasks_json": "improved_tasks",
    "regressed_tasks_json": "regressed_tasks",
    "default_params_json": "default_params",
    "registered_tools_json": "registered_tools",
    "registered_handlers_json": "registered_handlers",
    "validation_errors_json": "validation_errors",
    "validation_report_json": "validation_report",
    "files_changed_json": "files_changed",
    "details_json": "details",
}

_BOOL_COLS = {
    "cancel_requested",
    "resolved",
    "apply_ok",
    "ran_tests",
    "timed_out",
    "holdout_is_audit_only",
    "syntax_ok",
    "security_ok",
    "smoke_ok",
}


def compute_snapshot_diff(parent: dict[str, Any] | None, current: dict[str, Any]) -> dict[str, Any]:
    """计算两个快照版本之间的提示词、工具、插件与提交前检查 Diff。"""
    if parent is None:
        return {
            "has_parent": False,
            "prompt_unified_diff": current.get("system_prompt_append") or "",
            "aux_tools_added": list(current.get("aux_tools") or []),
            "aux_tools_removed": [],
            "pi_extensions_added": list(current.get("pi_extensions") or []),
            "pi_extensions_removed": [],
            "pre_submit_before": {},
            "pre_submit_after": current.get("pre_submit_check") or {},
            "budget_before": {},
            "budget_after": current.get("budget") or {},
        }
    p_prompt = (parent.get("system_prompt_append") or "").splitlines()
    c_prompt = (current.get("system_prompt_append") or "").splitlines()
    prompt_diff = "\n".join(
        difflib.unified_diff(
            p_prompt,
            c_prompt,
            fromfile=f"{parent.get('version', 'parent')}/system_prompt_append",
            tofile=f"{current.get('version', 'current')}/system_prompt_append",
            lineterm="",
        )
    )
    p_tools = set(parent.get("aux_tools") or [])
    c_tools = set(current.get("aux_tools") or [])
    p_exts = set(parent.get("pi_extensions") or [])
    c_exts = set(current.get("pi_extensions") or [])
    p_params = (parent.get("extra_config") or {}).get("plugin_params") or {}
    c_params = (current.get("extra_config") or {}).get("plugin_params") or {}
    params_diff = "\n".join(
        difflib.unified_diff(
            json.dumps(p_params, ensure_ascii=False, indent=2, sort_keys=True).splitlines(),
            json.dumps(c_params, ensure_ascii=False, indent=2, sort_keys=True).splitlines(),
            fromfile=f"{parent.get('version', 'parent')}/plugin_params.json",
            tofile=f"{current.get('version', 'current')}/plugin_params.json",
            lineterm="",
        )
    )
    return {
        "has_parent": True,
        "parent_version": parent.get("version"),
        "prompt_unified_diff": prompt_diff,
        "plugin_params_diff": params_diff,
        "plugin_params_before": p_params,
        "plugin_params_after": c_params,
        "aux_tools_added": sorted(c_tools - p_tools),
        "aux_tools_removed": sorted(p_tools - c_tools),
        "pi_extensions_added": sorted(c_exts - p_exts),
        "pi_extensions_removed": sorted(p_exts - c_exts),
        "pre_submit_before": parent.get("pre_submit_check") or {},
        "pre_submit_after": current.get("pre_submit_check") or {},
        "budget_before": parent.get("budget") or {},
        "budget_after": current.get("budget") or {},
    }


def aggregate_trials_metrics(trials: list[dict[str, Any]], *, repetitions_k: int = 1) -> dict[str, Any]:
    """根据一组单题运行记录聚合解决率 pass@1、稳定性 pass^k、单题解决成本、老测试误伤与五类死因。"""
    k = max(1, int(repetitions_k or 1))
    completed = [t for t in trials if t.get("status") in {"completed", "failed"}]
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in completed:
        by_task[str(t["task_id"])].append(t)

    total_tasks = len(by_task)
    pass_at_1_sum = 0.0
    pass_pow_k_count = 0
    resolved_trials = 0
    tokens_total = 0
    input_tokens_total = 0
    output_tokens_total = 0
    duration_values: list[float] = []
    turns_values: list[int] = []
    p2p_regression_trials = 0
    p2p_failed_tests_total = 0
    failure_counts: dict[str, int] = {fc: 0 for fc in FAILURE_CLASSES}
    plugin_triggers_total: dict[str, int] = {}
    plugin_saved_chars_total = 0

    for _, task_trials in by_task.items():
        n_t = len(task_trials)
        c_t = sum(1 for item in task_trials if item.get("resolved"))
        pass_at_1_sum += c_t / max(1, n_t)
        if n_t >= k and c_t == n_t:
            pass_pow_k_count += 1
        elif k == 1 and c_t == 1:
            pass_pow_k_count += 1

    for t in completed:
        is_res = bool(t.get("resolved"))
        if is_res:
            resolved_trials += 1
        else:
            fc = t.get("failure_class")
            if fc in failure_counts:
                failure_counts[fc] += 1
            elif fc:
                failure_counts["empty_or_invalid_patch"] += 1
        tokens_total += int(t.get("total_tokens") or 0)
        input_tokens_total += int(t.get("input_tokens") or 0)
        output_tokens_total += int(t.get("output_tokens") or 0)
        if t.get("duration_s") is not None:
            duration_values.append(float(t.get("duration_s") or 0.0))
        if t.get("turns") is not None:
            turns_values.append(int(t.get("turns") or 0))
        p2p_reg = int(t.get("p2p_regressions") or 0)
        if p2p_reg > 0:
            p2p_regression_trials += 1
            p2p_failed_tests_total += p2p_reg
        t_meta = t.get("meta") if isinstance(t.get("meta"), dict) else {}
        for p_name, p_cnt in (t_meta.get("plugin_triggers") or {}).items():
            plugin_triggers_total[str(p_name)] = plugin_triggers_total.get(str(p_name), 0) + int(p_cnt or 0)
        plugin_saved_chars_total += int(t_meta.get("plugin_saved_chars") or 0)

    pass_at_1 = round(pass_at_1_sum / total_tasks, 4) if total_tasks > 0 else 0.0
    pass_pow_k = round(pass_pow_k_count / total_tasks, 4) if total_tasks > 0 else 0.0
    tokens_per_solved = round(tokens_total / resolved_trials, 1) if resolved_trials > 0 else None
    avg_duration_s = round(sum(duration_values) / len(duration_values), 2) if duration_values else 0.0
    avg_turns = round(sum(turns_values) / len(turns_values), 2) if turns_values else 0.0

    tier = compute_admission_tier(
        pass_at_1=pass_at_1,
        tokens_per_solved=tokens_per_solved,
        p2p_regressions=p2p_failed_tests_total,
        completed_trials=len(completed),
    )

    return {
        "repetitions_k": k,
        "total_tasks": total_tasks,
        "completed_trials": len(completed),
        "total_trials": len(trials),
        "resolved_trials": resolved_trials,
        "resolved_tasks_all_k": pass_pow_k_count,
        "pass_at_1": pass_at_1,
        "pass_pow_k": pass_pow_k,
        "tokens_total": tokens_total,
        "input_tokens_total": input_tokens_total,
        "output_tokens_total": output_tokens_total,
        "tokens_per_solved": tokens_per_solved,
        "avg_duration_s": avg_duration_s,
        "avg_turns": avg_turns,
        "p2p_regression_tasks": p2p_regression_trials,
        "p2p_failed_tests": p2p_failed_tests_total,
        "failure_counts": failure_counts,
        "plugin_triggers": plugin_triggers_total,
        "plugin_saved_chars": plugin_saved_chars_total,
        "admission_tier": tier,
    }


class EvalStorage:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir.resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.trajectories_dir = self.data_dir / "trajectories"
        self.trajectories_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "agent_eval_v2.db"
        with closing(self.connect()) as conn:
            conn.executescript(SCHEMA_V2)
            self._migrate_m2_columns(conn)

    @staticmethod
    def _ensure_column(conn: sqlite3.Connection, table: str, col: str, decl: str) -> None:
        existing = {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})")}
        if col not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
            conn.commit()

    def _migrate_m2_columns(self, conn: sqlite3.Connection) -> None:
        for col, decl in (
            ("evolution_level", "TEXT NOT NULL DEFAULT 'level1'"),
            ("control_mode", "TEXT NOT NULL DEFAULT 'auto'"),
            ("holdout_split", "TEXT NOT NULL DEFAULT 'holdout'"),
            ("optimizer_model_id", "TEXT NOT NULL DEFAULT ''"),
            ("max_iterations", "INTEGER NOT NULL DEFAULT 2"),
            ("current_iteration", "INTEGER NOT NULL DEFAULT 0"),
            ("token_budget", "INTEGER NOT NULL DEFAULT 0"),
            ("tokens_used", "INTEGER NOT NULL DEFAULT 0"),
            ("cancel_requested", "INTEGER NOT NULL DEFAULT 0"),
            ("progress_message", "TEXT NOT NULL DEFAULT ''"),
        ):
            self._ensure_column(conn, "evolution_experiments", col, decl)
        for col, decl in (
            ("evolution_level", "TEXT NOT NULL DEFAULT 'level1'"),
            ("attribution_json", "TEXT NOT NULL DEFAULT '{}'"),
            ("validation_json", "TEXT NOT NULL DEFAULT '{}'"),
            ("plugin_triggers_json", "TEXT NOT NULL DEFAULT '{}'"),
            ("improved_tasks_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("regressed_tasks_json", "TEXT NOT NULL DEFAULT '[]'"),
        ):
            self._ensure_column(conn, "snapshot_generations", col, decl)

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    @staticmethod
    def _decode(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        d = dict(row)
        for raw_col, clean_col in _JSON_COLS.items():
            if raw_col in d:
                val = d.pop(raw_col)
                d[clean_col] = json.loads(val) if val else None
        for bcol in _BOOL_COLS:
            if bcol in d and d[bcol] is not None:
                d[bcol] = bool(d[bcol])
        return d

    @staticmethod
    def _encode_item(item: dict[str, Any]) -> tuple[list[str], list[Any]]:
        cols = list(item.keys())
        vals: list[Any] = []
        for k in cols:
            v = item[k]
            if k.endswith("_json") and v is not None and not isinstance(v, str):
                vals.append(json.dumps(v, ensure_ascii=False))
            elif isinstance(v, bool):
                vals.append(1 if v else 0)
            else:
                vals.append(v)
        return cols, vals

    def upsert(self, table: str, item: dict[str, Any], *, conflict_cols: tuple[str, ...] = ("id",)) -> None:
        cols, vals = self._encode_item(item)
        placeholders = ",".join("?" for _ in cols)
        conflict_expr = ",".join(conflict_cols)
        update_cols = [c for c in cols if c not in conflict_cols and c != "created_at"]
        with closing(self.connect()) as conn:
            if update_cols:
                updates = ",".join(f"{c}=excluded.{c}" for c in update_cols)
                sql = f"INSERT INTO {table} ({','.join(cols)}) VALUES ({placeholders}) ON CONFLICT({conflict_expr}) DO UPDATE SET {updates}"
            else:
                sql = f"INSERT OR IGNORE INTO {table} ({','.join(cols)}) VALUES ({placeholders})"
            conn.execute(sql, vals)
            conn.commit()

    def update(self, table: str, item_id: str, changes: dict[str, Any]) -> None:
        if not changes:
            return
        cols, vals = self._encode_item(changes)
        vals.append(item_id)
        assign = ",".join(f"{c}=?" for c in cols)
        with closing(self.connect()) as conn:
            cur = conn.execute(f"UPDATE {table} SET {assign} WHERE id=?", vals)
            conn.commit()
        if cur.rowcount == 0:
            raise EvalError("not_found", f"记录不存在：{table}/{item_id}", status=404)

    def one(self, sql: str, params: Iterable[Any] = ()) -> dict[str, Any] | None:
        with closing(self.connect()) as conn:
            row = conn.execute(sql, tuple(params)).fetchone()
        return self._decode(row)

    def all(self, sql: str, params: Iterable[Any] = ()) -> list[dict[str, Any]]:
        with closing(self.connect()) as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [d for r in rows if (d := self._decode(r)) is not None]

    # ---------- 1. BenchmarkSuite & TaskInstance ----------
    def upsert_suite(self, suite: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        row = {
            "id": suite["id"],
            "name": suite["name"],
            "suite_kind": suite["suite_kind"],
            "source": suite.get("source") or "",
            "sandbox_mode": suite.get("sandbox_mode") or "local_git_sandbox",
            "description": suite.get("description") or "",
            "metadata_json": suite.get("metadata") or {},
            "created_at": suite.get("created_at") or now,
            "updated_at": now,
        }
        self.upsert("benchmark_suites", row)
        return self.get_suite(row["id"])

    def list_suites(self) -> list[dict[str, Any]]:
        suites = self.all("SELECT * FROM benchmark_suites ORDER BY CASE id WHEN 'swebench-lite' THEN 0 WHEN 'terminal-bench-2' THEN 1 WHEN 'custom-git' THEN 2 ELSE 9 END, created_at ASC")
        counts = self.all(
            "SELECT suite_id, split, COUNT(*) AS cnt FROM task_instances GROUP BY suite_id, split"
        )
        by_suite: dict[str, dict[str, int]] = defaultdict(dict)
        totals: dict[str, int] = defaultdict(int)
        for c in counts:
            with closing(self.connect()):
                pass
        # Raw counts without JSON decode overhead
        with closing(self.connect()) as conn:
            for r in conn.execute("SELECT suite_id, split, COUNT(*) AS cnt FROM task_instances GROUP BY suite_id, split"):
                sid = str(r["suite_id"])
                sp = str(r["split"])
                cnt = int(r["cnt"])
                by_suite[sid][sp] = cnt
                totals[sid] += cnt
        for s in suites:
            s["task_count"] = totals.get(s["id"], 0)
            s["split_counts"] = by_suite.get(s["id"], {})
        return suites

    def get_suite(self, suite_id: str) -> dict[str, Any]:
        s = self.one("SELECT * FROM benchmark_suites WHERE id=?", (suite_id,))
        if s is None:
            raise EvalError("not_found", f"题库不存在：{suite_id}", status=404)
        with closing(self.connect()) as conn:
            rows = conn.execute("SELECT split, COUNT(*) AS cnt FROM task_instances WHERE suite_id=? GROUP BY split", (suite_id,)).fetchall()
        s["split_counts"] = {str(r["split"]): int(r["cnt"]) for r in rows}
        s["task_count"] = sum(s["split_counts"].values())
        return s

    @staticmethod
    def _sanitize_public_task(task: dict[str, Any]) -> dict[str, Any]:
        """严禁在公共 API 返回 gold_patch 或 test_patch 明文，保障零泄露与干净传输。"""
        out = dict(task)
        has_test_patch = bool((out.pop("test_patch", "") or "").strip())
        out.pop("gold_patch", None)
        f2p = out.get("fail_to_pass") or []
        p2p = out.get("pass_to_pass") or []
        out["has_test_patch"] = has_test_patch
        out["f2p_count"] = len(f2p)
        out["p2p_count"] = len(p2p)
        return out

    def upsert_task(self, task: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        row = {
            "id": task["id"],
            "suite_id": task["suite_id"],
            "instance_key": task.get("instance_key") or task["id"],
            "title": task.get("title") or task["id"],
            "repo": task.get("repo") or "",
            "repo_path": task.get("repo_path") or "",
            "base_commit": task.get("base_commit") or "",
            "split": task.get("split") or "dev",
            "difficulty": task.get("difficulty"),
            "category": task.get("category") or "",
            "problem_statement": task["problem_statement"],
            "hints_text": task.get("hints_text") or "",
            "test_command": task.get("test_command") or "",
            "test_patch": task.get("test_patch") or "",
            "gold_patch": task.get("gold_patch") or "",
            "fail_to_pass_json": task.get("fail_to_pass") or [],
            "pass_to_pass_json": task.get("pass_to_pass") or [],
            "verifier_config_json": task.get("verifier_config") or {},
            "tags_json": task.get("tags") or [],
            "created_at": task.get("created_at") or now,
            "updated_at": now,
        }
        self.upsert("task_instances", row)
        return self.get_task_public(row["id"])

    def get_task_internal(self, task_id: str) -> dict[str, Any]:
        t = self.one("SELECT * FROM task_instances WHERE id=?", (task_id,))
        if t is None:
            raise EvalError("not_found", f"评测题目不存在：{task_id}", status=404)
        return t

    def get_task_public(self, task_id: str) -> dict[str, Any]:
        return self._sanitize_public_task(self.get_task_internal(task_id))

    def list_tasks_public(
        self,
        *,
        suite_id: str | None = None,
        split: str | None = None,
        repo: str | None = None,
        q: str | None = None,
        limit: int = 300,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if suite_id:
            clauses.append("suite_id=?")
            params.append(suite_id)
        if split and split != "all":
            clauses.append("split=?")
            params.append(split)
        if repo:
            clauses.append("repo=?")
            params.append(repo)
        if q:
            like = f"%{q.strip()}%"
            clauses.append("(id LIKE ? OR title LIKE ? OR repo LIKE ? OR category LIKE ? OR problem_statement LIKE ?)")
            params.extend([like, like, like, like, like])
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM task_instances {where} ORDER BY CASE split WHEN 'dev' THEN 0 WHEN 'hard_holdout' THEN 1 WHEN 'holdout' THEN 2 WHEN 'regression' THEN 3 ELSE 4 END, id ASC LIMIT ?"
        params.append(max(1, min(limit, 1000)))
        return [self._sanitize_public_task(t) for t in self.all(sql, params)]

    # ---------- 2. HarnessTarget & HarnessSnapshot ----------
    def upsert_target(self, target: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        row = {
            "id": target["id"],
            "engine_type": target["engine_type"],
            "name": target["name"],
            "binary_path": target.get("binary_path") or "",
            "description": target.get("description") or "",
            "capabilities_json": target.get("capabilities") or {},
            "created_at": target.get("created_at") or now,
            "updated_at": now,
        }
        self.upsert("harness_targets", row)
        t = self.one("SELECT * FROM harness_targets WHERE id=?", (row["id"],))
        assert t is not None
        return t

    def list_targets(self) -> list[dict[str, Any]]:
        return self.all(
            "SELECT * FROM harness_targets ORDER BY CASE engine_type WHEN 'pi' THEN 0 WHEN 'codex' THEN 1 WHEN 'dsh' THEN 2 ELSE 9 END"
        )

    def upsert_snapshot(self, snap: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        model_id = str(snap["model_id"]).strip()
        provider = snap.get("provider") or (model_id.split("/", 1)[0] if "/" in model_id else "")
        canonical_payload = {
            "engine_type": snap["engine_type"],
            "version": snap["version"],
            "model_id": model_id,
            "pi_extensions": snap.get("pi_extensions") or [],
            "aux_tools": snap.get("aux_tools") or [],
            "skills": snap.get("skills") or [],
            "system_prompt_append": snap.get("system_prompt_append") or "",
            "pre_submit_check": snap.get("pre_submit_check") or {},
            "budget": snap.get("budget") or {},
            "extra_config": snap.get("extra_config") or {},
        }
        row = {
            "id": snap.get("id") or new_id("snap"),
            "target_id": snap["target_id"],
            "engine_type": snap["engine_type"],
            "name": snap["name"],
            "version": snap["version"],
            "parent_snapshot_id": snap.get("parent_snapshot_id"),
            "model_id": model_id,
            "provider": provider,
            "pi_extensions_json": redact(snap.get("pi_extensions") or []),
            "aux_tools_json": redact(snap.get("aux_tools") or []),
            "skills_json": redact(snap.get("skills") or []),
            "system_prompt_append": snap.get("system_prompt_append") or "",
            "pre_submit_check_json": redact(snap.get("pre_submit_check") or {}),
            "budget_json": redact(snap.get("budget") or {}),
            "targeted_failures_json": snap.get("targeted_failures") or [],
            "changes_summary": snap.get("changes_summary") or "",
            "export_bundle_json": redact(snap.get("export_bundle") or {}),
            "extra_config_json": redact(snap.get("extra_config") or {}),
            "config_hash": content_hash(canonical_payload),
            "status": snap.get("status") or "active",
            "created_by": snap.get("created_by") or "human",
            "created_at": snap.get("created_at") or now,
        }
        self.upsert("harness_snapshots", row)
        return self.get_snapshot(row["id"])

    def get_snapshot(self, snapshot_id: str) -> dict[str, Any]:
        s = self.one("SELECT * FROM harness_snapshots WHERE id=?", (snapshot_id,))
        if s is None:
            raise EvalError("not_found", f"引擎配置快照不存在：{snapshot_id}", status=404)
        return s

    def list_snapshots(self, *, engine_type: str | None = None) -> list[dict[str, Any]]:
        if engine_type:
            return self.all("SELECT * FROM harness_snapshots WHERE engine_type=? ORDER BY created_at ASC", (engine_type,))
        return self.all(
            "SELECT * FROM harness_snapshots ORDER BY CASE engine_type WHEN 'pi' THEN 0 WHEN 'codex' THEN 1 WHEN 'dsh' THEN 2 ELSE 9 END, created_at ASC"
        )

    # ---------- 3. EvalRun & TrialResult (+ .data/trajectories) ----------
    def save_trajectory_file(self, eval_run_id: str, trial_id: str, trajectory: dict[str, Any]) -> str:
        run_folder = self.trajectories_dir / eval_run_id
        run_folder.mkdir(parents=True, exist_ok=True)
        rel = f"trajectories/{eval_run_id}/{trial_id}.jsonl"
        target = self.data_dir / rel
        target.write_text(json.dumps(redact(trajectory), ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        return rel

    def load_trajectory_file(self, relpath: str) -> dict[str, Any] | None:
        if not relpath:
            return None
        target = (self.data_dir / relpath).resolve()
        if not target.is_relative_to(self.data_dir) or not target.is_file():
            return None
        try:
            return json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def upsert_eval_run(self, run: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        row = {
            "id": run.get("id") or new_id("run"),
            "name": run["name"],
            "suite_id": run["suite_id"],
            "split_filter": run.get("split_filter") or "all",
            "snapshot_ids_json": run.get("snapshot_ids") or [],
            "task_ids_json": run.get("task_ids") or [],
            "repetitions_k": max(1, int(run.get("repetitions_k") or 1)),
            "max_concurrency": max(1, int(run.get("max_concurrency") or 2)),
            "status": run.get("status") or "queued",
            "progress_completed": int(run.get("progress_completed") or 0),
            "progress_total": int(run.get("progress_total") or 0),
            "cancel_requested": bool(run.get("cancel_requested", False)),
            "summary_metrics_json": run.get("summary_metrics") or {},
            "source_tag": run.get("source_tag") or "live_eval",
            "error_message": run.get("error_message"),
            "created_at": run.get("created_at") or now,
            "started_at": run.get("started_at"),
            "finished_at": run.get("finished_at"),
            "updated_at": now,
        }
        self.upsert("eval_runs", row)
        return self.get_eval_run(row["id"])

    def get_eval_run(self, run_id: str) -> dict[str, Any]:
        r = self.one("SELECT * FROM eval_runs WHERE id=?", (run_id,))
        if r is None:
            raise EvalError("not_found", f"横评批次不存在：{run_id}", status=404)
        return r

    def list_eval_runs(self, *, suite_id: str | None = None) -> list[dict[str, Any]]:
        if suite_id:
            return self.all("SELECT * FROM eval_runs WHERE suite_id=? ORDER BY created_at DESC", (suite_id,))
        return self.all("SELECT * FROM eval_runs ORDER BY created_at DESC")

    def upsert_trial_result(self, trial: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        row = {
            "id": trial.get("id") or new_id("trial"),
            "eval_run_id": trial["eval_run_id"],
            "suite_id": trial["suite_id"],
            "task_id": trial["task_id"],
            "snapshot_id": trial["snapshot_id"],
            "engine_type": trial["engine_type"],
            "model_id": trial["model_id"],
            "snapshot_version": trial["snapshot_version"],
            "split": trial.get("split") or "dev",
            "repetition_index": int(trial.get("repetition_index") or 1),
            "status": trial.get("status") or "completed",
            "resolved": bool(trial.get("resolved", False)),
            "failure_class": trial.get("failure_class"),
            "input_tokens": int(trial.get("input_tokens") or 0),
            "output_tokens": int(trial.get("output_tokens") or 0),
            "cache_read_tokens": int(trial.get("cache_read_tokens") or 0),
            "cache_write_tokens": int(trial.get("cache_write_tokens") or 0),
            "total_tokens": int(trial.get("total_tokens") or 0),
            "estimated_cost": float(trial.get("estimated_cost") or 0.0),
            "duration_s": float(trial.get("duration_s") or 0.0),
            "turns": int(trial.get("turns") or 0),
            "attempts": int(trial.get("attempts") or 1),
            "tool_calls_count": int(trial.get("tool_calls_count") or 0),
            "tool_counts_json": trial.get("tool_counts") or {},
            "f2p_pass": int(trial.get("f2p_pass") or 0),
            "f2p_total": int(trial.get("f2p_total") or 0),
            "p2p_pass": int(trial.get("p2p_pass") or 0),
            "p2p_total": int(trial.get("p2p_total") or 0),
            "p2p_regressions": int(trial.get("p2p_regressions") or 0),
            "apply_ok": bool(trial.get("apply_ok", False)),
            "ran_tests": bool(trial.get("ran_tests", False)),
            "timed_out": bool(trial.get("timed_out", False)),
            "model_patch": trial.get("model_patch") or "",
            "verdict_json": redact(trial.get("verdict") or {}),
            "trajectory_relpath": trial.get("trajectory_relpath") or "",
            "meta_json": redact(trial.get("meta") or {}),
            "created_at": trial.get("created_at") or now,
            "started_at": trial.get("started_at"),
            "finished_at": trial.get("finished_at") or now,
        }
        self.upsert(
            "trial_results",
            row,
            conflict_cols=("eval_run_id", "task_id", "snapshot_id", "repetition_index"),
        )
        t = self.one(
            "SELECT * FROM trial_results WHERE eval_run_id=? AND task_id=? AND snapshot_id=? AND repetition_index=?",
            (row["eval_run_id"], row["task_id"], row["snapshot_id"], row["repetition_index"]),
        )
        assert t is not None
        return t

    def refresh_eval_run_metrics(self, eval_run_id: str) -> dict[str, Any]:
        run = self.get_eval_run(eval_run_id)
        trials = self.all("SELECT * FROM trial_results WHERE eval_run_id=?", (eval_run_id,))
        by_snap: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for t in trials:
            by_snap[str(t["snapshot_id"])].append(t)
        per_snapshot: dict[str, Any] = {}
        for snap_id, snap_trials in by_snap.items():
            per_snapshot[snap_id] = aggregate_trials_metrics(snap_trials, repetitions_k=run["repetitions_k"])
        overall = aggregate_trials_metrics(trials, repetitions_k=run["repetitions_k"])
        completed_count = sum(1 for t in trials if t["status"] in {"completed", "failed", "canceled"})
        summary = {"overall": overall, "by_snapshot": per_snapshot}
        self.update(
            "eval_runs",
            eval_run_id,
            {
                "progress_completed": completed_count,
                "progress_total": max(int(run["progress_total"] or 0), len(trials)),
                "summary_metrics_json": summary,
                "updated_at": utc_now(),
            },
        )
        return self.get_eval_run(eval_run_id)

    def list_trials(
        self,
        *,
        eval_run_id: str | None = None,
        suite_id: str | None = None,
        engine_type: str | None = None,
        model_id: str | None = None,
        snapshot_id: str | None = None,
        task_id: str | None = None,
        split: str | None = None,
        resolved: bool | None = None,
        failure_class: str | None = None,
        status: str | None = None,
        q: str | None = None,
        include_patch: bool = False,
        limit: int = 300,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if eval_run_id:
            clauses.append("tr.eval_run_id=?")
            params.append(eval_run_id)
        if suite_id:
            clauses.append("tr.suite_id=?")
            params.append(suite_id)
        if engine_type:
            clauses.append("tr.engine_type=?")
            params.append(engine_type)
        if model_id:
            clauses.append("tr.model_id=?")
            params.append(model_id)
        if snapshot_id:
            clauses.append("tr.snapshot_id=?")
            params.append(snapshot_id)
        if task_id:
            clauses.append("tr.task_id=?")
            params.append(task_id)
        if split and split != "all":
            clauses.append("tr.split=?")
            params.append(split)
        if resolved is not None:
            clauses.append("tr.resolved=?")
            params.append(1 if resolved else 0)
        if failure_class:
            clauses.append("tr.failure_class=?")
            params.append(failure_class)
        if status:
            clauses.append("tr.status=?")
            params.append(status)
        if q:
            like = f"%{q.strip()}%"
            clauses.append("(tr.task_id LIKE ? OR ti.repo LIKE ? OR ti.title LIKE ? OR tr.model_id LIKE ? OR tr.snapshot_version LIKE ?)")
            params.extend([like, like, like, like, like])
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"""
            SELECT tr.*, ti.repo AS task_repo, ti.title AS task_title, hs.name AS snapshot_name, er.name AS eval_run_name
            FROM trial_results tr
            LEFT JOIN task_instances ti ON ti.id = tr.task_id
            LEFT JOIN harness_snapshots hs ON hs.id = tr.snapshot_id
            LEFT JOIN eval_runs er ON er.id = tr.eval_run_id
            {where}
            ORDER BY tr.created_at DESC, tr.task_id ASC
            LIMIT ?
        """
        params.append(max(1, min(limit, 1000)))
        items = self.all(sql, params)
        if not include_patch:
            for item in items:
                patch_text = item.pop("model_patch", "") or ""
                item["patch_lines"] = len(patch_text.splitlines()) if patch_text.strip() else 0
                item.pop("verdict", None)
        return items

    def get_trial_detail(self, trial_id: str) -> dict[str, Any]:
        sql = """
            SELECT tr.*, ti.repo AS task_repo, ti.title AS task_title, ti.base_commit AS task_base_commit,
                   ti.problem_statement AS task_problem_statement, ti.test_command AS task_test_command,
                   hs.name AS snapshot_name, hs.system_prompt_append AS snapshot_prompt_append,
                   hs.aux_tools_json AS snapshot_aux_tools_raw, hs.pi_extensions_json AS snapshot_pi_extensions_raw,
                   hs.extra_config_json AS snapshot_extra_config_raw,
                   er.name AS eval_run_name, er.repetitions_k AS eval_run_k
            FROM trial_results tr
            LEFT JOIN task_instances ti ON ti.id = tr.task_id
            LEFT JOIN harness_snapshots hs ON hs.id = tr.snapshot_id
            LEFT JOIN eval_runs er ON er.id = tr.eval_run_id
            WHERE tr.id=?
        """
        item = self.one(sql, (trial_id,))
        if item is None:
            raise EvalError("not_found", f"单题运行记录不存在：{trial_id}", status=404)
        for raw_key, target_key in (
            ("snapshot_aux_tools_raw", "snapshot_aux_tools"),
            ("snapshot_pi_extensions_raw", "snapshot_pi_extensions"),
        ):
            raw = item.pop(raw_key, None)
            item[target_key] = json.loads(raw) if raw else []
        extra_raw = item.pop("snapshot_extra_config_raw", None)
        item["snapshot_extra_config"] = json.loads(extra_raw) if extra_raw else {}
        item["trajectory"] = self.load_trajectory_file(item.get("trajectory_relpath") or "") or {
            "schema_version": "2.0",
            "steps": [],
            "final_text": (item.get("meta") or {}).get("final_text", ""),
        }
        return item

    def build_matrix_rows(
        self,
        *,
        suite_id: str | None = None,
        split: str | None = None,
    ) -> list[dict[str, Any]]:
        """构建横评矩阵行：每个 (横评批次 × 快照版本) 输出完整对比指标与准入定档标签。"""
        runs = self.list_eval_runs(suite_id=suite_id)
        snapshots = {s["id"]: s for s in self.list_snapshots()}
        suites = {s["id"]: s for s in self.list_suites()}
        rows: list[dict[str, Any]] = []

        for run in runs:
            if split and split != "all" and run["split_filter"] != split:
                continue
            run_trials = self.all("SELECT * FROM trial_results WHERE eval_run_id=?", (run["id"],))
            by_snap: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for t in run_trials:
                by_snap[str(t["snapshot_id"])].append(t)

            snap_ids = list(dict.fromkeys(list(run.get("snapshot_ids") or []) + list(by_snap.keys())))
            for snap_id in snap_ids:
                snap = snapshots.get(snap_id)
                if not snap:
                    continue
                snap_trials = by_snap.get(snap_id, [])
                metrics = aggregate_trials_metrics(snap_trials, repetitions_k=run["repetitions_k"])
                suite_obj = suites.get(run["suite_id"], {})
                rows.append(
                    {
                        "row_id": f"{run['id']}::{snap_id}",
                        "eval_run_id": run["id"],
                        "eval_run_name": run["name"],
                        "run_status": run["status"],
                        "source_tag": run["source_tag"],
                        "suite_id": run["suite_id"],
                        "suite_name": suite_obj.get("name", run["suite_id"]),
                        "split": run["split_filter"],
                        "snapshot_id": snap_id,
                        "snapshot_name": snap["name"],
                        "snapshot_version": snap["version"],
                        "snapshot_status": snap["status"],
                        "engine_type": snap["engine_type"],
                        "model_id": snap["model_id"],
                        "provider": snap["provider"],
                        "aux_tools": snap.get("aux_tools") or [],
                        "pi_extensions": snap.get("pi_extensions") or [],
                        "pre_submit_enabled": bool((snap.get("pre_submit_check") or {}).get("enabled")),
                        "progress_completed": run["progress_completed"],
                        "progress_total": run["progress_total"],
                        "created_at": run["created_at"],
                        **metrics,
                    }
                )
        return rows

    def list_ab_comparable_tasks(self, *, suite_id: str | None = None) -> list[dict[str, Any]]:
        """返回具备多版本/多快照运行记录的题目清单，便于显微镜一键并排对比（优先排序状态翻转题）。"""
        clauses = ["tr.status IN ('completed', 'failed')"]
        params: list[Any] = []
        if suite_id:
            clauses.append("tr.suite_id=?")
            params.append(suite_id)
        where = "WHERE " + " AND ".join(clauses)
        sql = f"""
            SELECT tr.id AS trial_id, tr.task_id, tr.eval_run_id, tr.snapshot_id, tr.snapshot_version,
                   tr.engine_type, tr.model_id, tr.split, tr.resolved, tr.failure_class,
                   tr.total_tokens, tr.turns, tr.duration_s,
                   ti.repo, ti.title, hs.name AS snapshot_name
            FROM trial_results tr
            JOIN task_instances ti ON ti.id = tr.task_id
            JOIN harness_snapshots hs ON hs.id = tr.snapshot_id
            {where}
            ORDER BY tr.created_at ASC
        """
        rows = self.all(sql, params)
        by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_task[str(r["task_id"])].append(r)

        result: list[dict[str, Any]] = []
        for task_id, t_rows in by_task.items():
            if len(t_rows) < 2:
                continue
            has_pass = any(r["resolved"] for r in t_rows)
            has_fail = any(not r["resolved"] for r in t_rows)
            pi_ts_v0 = next((r for r in t_rows if r["snapshot_version"] == "pi_ts_v0"), None)
            pi_ts_plus = [r for r in t_rows if str(r["snapshot_version"]).startswith("pi_ts_v") and r["snapshot_version"] != "pi_ts_v0"]
            pi_ts_pass = next((r for r in pi_ts_plus if r["resolved"]), pi_ts_plus[-1] if pi_ts_plus else None)

            if pi_ts_v0 and pi_ts_pass and (not pi_ts_v0["resolved"]) and bool(pi_ts_pass["resolved"]):
                left_default = pi_ts_v0
                right_default = pi_ts_pass
            elif next((r for r in t_rows if r["snapshot_version"] == "v0"), None) is not None:
                left_default = next((r for r in t_rows if r["snapshot_version"] == "v0"), t_rows[0])
                right_default = next(
                    (r for r in t_rows if r["snapshot_version"] == "v1" and r["trial_id"] != left_default["trial_id"]),
                    t_rows[-1],
                )
            elif pi_ts_v0 and pi_ts_pass:
                left_default = pi_ts_v0
                right_default = pi_ts_pass
            else:
                left_default = next((r for r in t_rows if not r["resolved"]), t_rows[0])
                right_default = next(
                    (r for r in reversed(t_rows) if r["resolved"] and r["trial_id"] != left_default["trial_id"]),
                    t_rows[-1],
                )

            flipped_v0_to_v1 = (not left_default["resolved"]) and bool(right_default["resolved"])
            result.append(
                {
                    "task_id": task_id,
                    "repo": t_rows[0]["repo"],
                    "title": t_rows[0]["title"],
                    "split": t_rows[0]["split"],
                    "trial_count": len(t_rows),
                    "has_flip": has_pass and has_fail,
                    "flipped_v0_to_v1": flipped_v0_to_v1,
                    "default_left_trial_id": left_default["trial_id"],
                    "default_right_trial_id": right_default["trial_id"],
                    "variants": [
                        {
                            "trial_id": r["trial_id"],
                            "snapshot_id": r["snapshot_id"],
                            "snapshot_version": r["snapshot_version"],
                            "snapshot_name": r["snapshot_name"],
                            "engine_type": r["engine_type"],
                            "model_id": r["model_id"],
                            "resolved": r["resolved"],
                            "failure_class": r["failure_class"],
                            "total_tokens": r["total_tokens"],
                            "turns": r["turns"],
                            "duration_s": r["duration_s"],
                        }
                        for r in t_rows
                    ],
                }
            )
        result.sort(
            key=lambda x: (
                0 if x["task_id"] in {"psf__requests-3362", "pytest-dev__pytest-7490"} else 1,
                0 if x["flipped_v0_to_v1"] else (1 if x["has_flip"] else 2),
                0 if x["split"] == "dev" else 1,
                x["task_id"],
            )
        )
        return result

    def compare_trials_ab(self, left_trial_id: str, right_trial_id: str) -> dict[str, Any]:
        left = self.get_trial_detail(left_trial_id)
        right = self.get_trial_detail(right_trial_id)
        patch_diff = "\n".join(
            difflib.unified_diff(
                (left.get("model_patch") or "").splitlines(),
                (right.get("model_patch") or "").splitlines(),
                fromfile=f"{left['snapshot_version']} ({left['model_id']})",
                tofile=f"{right['snapshot_version']} ({right['model_id']})",
                lineterm="",
            )
        )
        return {
            "task_id": left["task_id"],
            "same_task": left["task_id"] == right["task_id"],
            "left": left,
            "right": right,
            "delta": {
                "outcome_transition": f"{'PASS' if left['resolved'] else 'FAIL'} → {'PASS' if right['resolved'] else 'FAIL'}",
                "failure_transition": f"{left.get('failure_class') or 'resolved'} → {right.get('failure_class') or 'resolved'}",
                "tokens_delta": int(right["total_tokens"]) - int(left["total_tokens"]),
                "turns_delta": int(right["turns"]) - int(left["turns"]),
                "duration_delta_s": round(float(right["duration_s"]) - float(left["duration_s"]), 2),
                "patch_between_versions_diff": patch_diff,
            },
        }

    # ---------- 4. EvolutionExperiment, SnapshotGeneration & PiExtensionsRegistry ----------
    def upsert_extension_record(self, ext: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        row = {
            "id": ext["id"],
            "name": ext["name"],
            "file_path": ext["file_path"],
            "level": ext.get("level") or "level1_builtin",
            "title": ext.get("title") or ext["name"],
            "target_failure": ext.get("target_failure") or "",
            "description": ext.get("description") or "",
            "parent_extension_id": ext.get("parent_extension_id"),
            "source_code": ext.get("source_code") or "",
            "default_params_json": ext.get("default_params") or {},
            "syntax_ok": bool(ext.get("syntax_ok", False)),
            "security_ok": bool(ext.get("security_ok", False)),
            "smoke_ok": bool(ext.get("smoke_ok", False)),
            "registered_tools_json": ext.get("registered_tools") or [],
            "registered_handlers_json": ext.get("registered_handlers") or [],
            "validation_errors_json": ext.get("validation_errors") or [],
            "validation_report_json": ext.get("validation_report") or {},
            "status": ext.get("status") or "verified",
            "created_by": ext.get("created_by") or "builtin",
            "created_at": ext.get("created_at") or now,
            "updated_at": now,
        }
        self.upsert("pi_extensions_registry", row)
        res = self.one("SELECT * FROM pi_extensions_registry WHERE id=?", (row["id"],))
        assert res is not None
        return res

    def list_extension_records(self) -> list[dict[str, Any]]:
        return self.all(
            "SELECT * FROM pi_extensions_registry ORDER BY CASE level WHEN 'level1_builtin' THEN 0 ELSE 1 END, created_at ASC"
        )

    def get_extension_record(self, ext_id: str) -> dict[str, Any]:
        item = self.one("SELECT * FROM pi_extensions_registry WHERE id=?", (ext_id,))
        if item is None:
            raise EvalError("not_found", f"Pi 插件记录不存在：{ext_id}", status=404)
        return item

    def insert_pi_sync_audit(self, audit: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        row = {
            "id": audit.get("id") or new_id("sync"),
            "action": str(audit["action"]),
            "snapshot_id": audit.get("snapshot_id"),
            "snapshot_version": str(audit.get("snapshot_version") or ""),
            "backup_id": str(audit.get("backup_id") or ""),
            "target_dir": str(audit["target_dir"]),
            "files_changed_json": redact(audit.get("files_changed") or []),
            "smoke_ok": bool(audit.get("smoke_ok", False)),
            "details_json": redact(audit.get("details") or {}),
            "created_at": audit.get("created_at") or now,
        }
        self.upsert("pi_sync_audits", row)
        res = self.one("SELECT * FROM pi_sync_audits WHERE id=?", (row["id"],))
        assert res is not None
        return res

    def list_pi_sync_audits(self, *, limit: int = 50) -> list[dict[str, Any]]:
        return self.all("SELECT * FROM pi_sync_audits ORDER BY created_at DESC LIMIT ?", (max(1, min(limit, 200)),))

    def upsert_evolution_experiment(self, exp: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        row = {
            "id": exp["id"],
            "name": exp["name"],
            "suite_id": exp["suite_id"],
            "engine_type": exp["engine_type"],
            "frozen_model_id": exp["frozen_model_id"],
            "baseline_snapshot_id": exp["baseline_snapshot_id"],
            "incumbent_snapshot_id": exp["incumbent_snapshot_id"],
            "dev_task_count": int(exp.get("dev_task_count") or 0),
            "holdout_task_count": int(exp.get("holdout_task_count") or 0),
            "status": exp.get("status") or "completed",
            "evolution_level": exp.get("evolution_level") or "level1",
            "control_mode": exp.get("control_mode") or "auto",
            "holdout_split": exp.get("holdout_split") or "holdout",
            "optimizer_model_id": exp.get("optimizer_model_id") or "",
            "max_iterations": int(exp.get("max_iterations") or 2),
            "current_iteration": int(exp.get("current_iteration") or 0),
            "token_budget": int(exp.get("token_budget") or 0),
            "tokens_used": int(exp.get("tokens_used") or 0),
            "cancel_requested": bool(exp.get("cancel_requested", False)),
            "progress_message": exp.get("progress_message") or "",
            "gate_policy_json": exp.get("gate_policy") or {},
            "transition_matrix_json": exp.get("transition_matrix") or {},
            "m2_extension_slots_json": exp.get("m2_extension_slots") or [],
            "created_at": exp.get("created_at") or now,
            "updated_at": now,
        }
        self.upsert("evolution_experiments", row)
        e = self.one("SELECT * FROM evolution_experiments WHERE id=?", (row["id"],))
        assert e is not None
        return e

    def upsert_snapshot_generation(self, gen: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        row = {
            "id": gen.get("id") or f"{gen['experiment_id']}::{gen['version_label']}",
            "experiment_id": gen["experiment_id"],
            "generation_order": int(gen["generation_order"]),
            "version_label": gen["version_label"],
            "snapshot_id": gen["snapshot_id"],
            "parent_version_label": gen.get("parent_version_label"),
            "dev_eval_run_id": gen.get("dev_eval_run_id"),
            "holdout_eval_run_id": gen.get("holdout_eval_run_id"),
            "status": gen["status"],
            "evolution_level": gen.get("evolution_level") or "level1",
            "targeted_failures_json": gen.get("targeted_failures") or [],
            "dev_resolved": int(gen.get("dev_resolved") or 0),
            "dev_total": int(gen.get("dev_total") or 0),
            "dev_pass_rate": float(gen.get("dev_pass_rate") or 0.0),
            "dev_tokens_total": int(gen.get("dev_tokens_total") or 0),
            "dev_tokens_per_solved": gen.get("dev_tokens_per_solved"),
            "dev_avg_turns": float(gen.get("dev_avg_turns") or 0.0),
            "dev_avg_duration_s": float(gen.get("dev_avg_duration_s") or 0.0),
            "dev_p2p_regressions": int(gen.get("dev_p2p_regressions") or 0),
            "dev_failure_counts_json": gen.get("dev_failure_counts") or {},
            "holdout_resolved": gen.get("holdout_resolved"),
            "holdout_total": gen.get("holdout_total"),
            "holdout_pass_rate": gen.get("holdout_pass_rate"),
            "holdout_tokens_total": gen.get("holdout_tokens_total"),
            "holdout_tokens_per_solved": gen.get("holdout_tokens_per_solved"),
            "holdout_is_audit_only": bool(gen.get("holdout_is_audit_only", False)),
            "holdout_failure_counts_json": gen.get("holdout_failure_counts") or {},
            "decision_reason": gen.get("decision_reason") or "",
            "changes_summary": gen.get("changes_summary") or "",
            "config_diff_json": gen.get("config_diff") or {},
            "attribution_json": gen.get("attribution") or {},
            "validation_json": gen.get("validation") or {},
            "plugin_triggers_json": gen.get("plugin_triggers") or {},
            "improved_tasks_json": gen.get("improved_tasks") or [],
            "regressed_tasks_json": gen.get("regressed_tasks") or [],
            "created_at": gen.get("created_at") or now,
        }
        self.upsert("snapshot_generations", row, conflict_cols=("experiment_id", "version_label"))
        g = self.one(
            "SELECT * FROM snapshot_generations WHERE experiment_id=? AND version_label=?",
            (row["experiment_id"], row["version_label"]),
        )
        assert g is not None
        return g

    def get_evolution_experiment(self, exp_id: str) -> dict[str, Any]:
        exp = self.one("SELECT * FROM evolution_experiments WHERE id=?", (exp_id,))
        if exp is None:
            raise EvalError("not_found", f"自循环实验不存在：{exp_id}", status=404)
        snapshots = {s["id"]: s for s in self.list_snapshots()}
        gens = self.all(
            "SELECT * FROM snapshot_generations WHERE experiment_id=? ORDER BY generation_order ASC",
            (exp["id"],),
        )
        for g in gens:
            g["snapshot"] = snapshots.get(g["snapshot_id"])
        exp["generations"] = gens
        return exp

    def list_evolution_experiments(self) -> list[dict[str, Any]]:
        exps = self.all("SELECT * FROM evolution_experiments ORDER BY created_at DESC")
        snapshots = {s["id"]: s for s in self.list_snapshots()}
        for exp in exps:
            gens = self.all(
                "SELECT * FROM snapshot_generations WHERE experiment_id=? ORDER BY generation_order ASC",
                (exp["id"],),
            )
            for g in gens:
                g["snapshot"] = snapshots.get(g["snapshot_id"])
            exp["generations"] = gens
        return exps
