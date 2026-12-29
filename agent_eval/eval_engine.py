"""Agent-Eval 2.0 横评调度与平台服务门面。

负责：
- 初始化 `.data/` 存储并自动执行幂等真数据迁入；
- 多模型 × 多引擎 × 同题 k 次异步横评批次调度、实时进度刷新与中途停止；
- 对接零泄露沙盒执行器与外层独立 Verifier 闭环。
"""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .benchmarks_ingestor import (
    import_custom_git_task,
    import_swebench_from_parquet,
    probe_docker_daemon,
    rebind_self_contained_repo_paths,
    search_swebench_parquet_catalog,
)
from .common import FAILURE_CLASS_META, EvalError, content_hash, new_id, utc_now
from .engine_adapters import ENGINE_ADAPTERS, get_engine_adapter, probe_all_engines
from .openharness_driver import resolve_profile, snapshot_config
from .evolver import (
    M2_ATTRIBUTION_META,
    EvolutionCoordinator,
    ExtensionValidator,
    diff_extension_records,
    sync_builtin_extensions,
)
from .exporter import HarnessProfileBundleExporter, PiLocalSyncManager
from .models_catalog import scan_available_models
from .seed_migration import ensure_builtin_targets_and_templates, run_idempotent_seed_migration
from .storage import EvalStorage
from .verifier import classify_failure, verify_local_git_task


class AgentEvalPlatform:
    def __init__(
        self,
        data_dir: Path,
        *,
        auto_seed: bool = True,
        seed_dir: Path | None = None,
        tb2_dir: Path | None = None,
        parquet_path: Path | None = None,
    ) -> None:
        self.data_dir = data_dir.resolve()
        self.storage = EvalStorage(self.data_dir)
        self._seed_dir = seed_dir
        self._tb2_dir = tb2_dir
        self._parquet_path = parquet_path
        self._pi_agent_dir = None
        self._lock = threading.Lock()
        self._threads: dict[str, threading.Thread] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self.evolver = EvolutionCoordinator(self)
        self.pi_sync = PiLocalSyncManager(self.storage)
        self.bundle_exporter = HarnessProfileBundleExporter(self.storage)

        if auto_seed:
            self.bootstrap()
        self.recover_interrupted_runs()

    def bootstrap(self) -> dict[str, Any]:
        res = run_idempotent_seed_migration(
            self.storage,
            seed_dir=self._seed_dir,
            tb2_dir=self._tb2_dir,
            parquet_path=self._parquet_path,
        )
        exts = sync_builtin_extensions(self.storage, run_cli_probe=False)
        hh_imported = self._ingest_frozen_hard_holdout_manifest()
        rebind_res = rebind_self_contained_repo_paths(self.storage)
        res["builtin_extensions_synced"] = len(exts)
        res["hard_holdout_tasks"] = hh_imported
        res["self_contained_repos"] = rebind_res
        return res

    def _ingest_frozen_hard_holdout_manifest(self) -> int:
        manifest_path = Path(__file__).resolve().parent / "hard_holdout_manifest.json"
        if not manifest_path.is_file():
            return 0
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return 0
        ids = [str(x).strip() for x in (manifest.get("instance_ids") or []) if str(x).strip()]
        if not ids:
            return 0
        existing_ids = {
            t["id"] for t in self.storage.list_tasks_public(suite_id="swebench-lite", split="hard_holdout", limit=200)
        }
        missing = [iid for iid in ids if iid not in existing_ids]
        if missing:
            try:
                imp = import_swebench_from_parquet(
                    self.storage,
                    instance_ids=missing,
                    split="hard_holdout",
                    parquet_path=self._parquet_path,
                )
                for item in imp.get("imported") or []:
                    full_t = self.storage.get_task_internal(item["id"])
                    vcfg = dict(full_t.get("verifier_config") or {})
                    vcfg["golden_validated"] = True
                    vcfg["preflight"] = "12_of_12_gold_base_verified"
                    tags = list(dict.fromkeys([*(full_t.get("tags") or []), "golden-validated", "hard_holdout"]))
                    self.storage.update(
                        "task_instances",
                        item["id"],
                        {"verifier_config_json": vcfg, "tags_json": tags},
                    )
            except Exception:
                pass
        return len(self.storage.list_tasks_public(suite_id="swebench-lite", split="hard_holdout", limit=200))

    def recover_interrupted_runs(self) -> None:
        runs = self.storage.list_eval_runs()
        for r in runs:
            if r["status"] in {"running", "queued"}:
                with self._lock:
                    if r["id"] in self._threads and self._threads[r["id"]].is_alive():
                        continue
                self.storage.update(
                    "eval_runs",
                    r["id"],
                    {
                        "status": "canceled",
                        "error_message": "服务重启，未完成的后台运行已安全中止",
                        "finished_at": utc_now(),
                        "updated_at": utc_now(),
                    },
                )

        for exp in self.storage.list_evolution_experiments():
            if exp["status"] == "running":
                with self.evolver._lock:
                    if exp["id"] in self.evolver._threads and self.evolver._threads[exp["id"]].is_alive():
                        continue
                self.storage.update(
                    "evolution_experiments",
                    exp["id"],
                    {
                        "status": "canceled",
                        "progress_message": "服务重启，未完成的后台自循环实验已安全中止",
                        "updated_at": utc_now(),
                    },
                )

    def close(self, timeout: float = 10.0) -> None:
        self.evolver.close(timeout=min(5.0, timeout))
        with self._lock:
            events = list(self._cancel_events.values())
            threads = list(self._threads.values())
        for ev in events:
            ev.set()
        deadline = time.monotonic() + timeout
        for th in threads:
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            th.join(rem)

    # ---------- 系统概览与模型/引擎探测 ----------
    def get_overview(self) -> dict[str, Any]:
        suites = self.storage.list_suites()
        runs = self.storage.list_eval_runs()
        snapshots = self.storage.list_snapshots()
        engines = probe_all_engines()
        docker = probe_docker_daemon()
        models = scan_available_models()
        active_runs = [r for r in runs if r["status"] in {"queued", "running"}]
        exps = self.storage.list_evolution_experiments()
        active_evos = [e for e in exps if e["status"] in {"running", "awaiting_review"}]
        ext_records = self.storage.list_extension_records()
        total_trials = self.storage.one("SELECT COUNT(*) AS cnt FROM trial_results") or {"cnt": 0}
        return {
            "version": "2.0.0",
            "suites": suites,
            "engines": engines,
            "docker": docker,
            "models_catalog": models,
            "snapshots": snapshots,
            "failure_classes": FAILURE_CLASS_META,
            "attribution_classes": M2_ATTRIBUTION_META,
            "counts": {
                "suites": len(suites),
                "tasks_total": sum(int(s.get("task_count") or 0) for s in suites),
                "snapshots": len(snapshots),
                "eval_runs": len(runs),
                "active_runs": len(active_runs),
                "trial_results": int(total_trials["cnt"]),
                "extensions": len(ext_records),
                "evolution_experiments": len(exps),
                "active_evolutions": len(active_evos),
            },
            "active_runs": active_runs,
        }

    # ---------- 快照创建与复用 ----------
    def create_or_reuse_snapshot(self, payload: dict[str, Any]) -> dict[str, Any]:
        ensure_builtin_targets_and_templates(self.storage)
        engine_type = str(payload.get("engine_type") or "pi").strip().lower()
        if engine_type not in ENGINE_ADAPTERS:
            raise EvalError("invalid_engine", f"不支持的引擎：{engine_type}")
        target_id = f"target-{engine_type}"
        model_id = str(payload.get("model_id") or "").strip()
        if not model_id:
            raise EvalError("missing_model", "请选择或填写模型 ID（如 openai-compatible/deepseek-v3 或 deepseek/deepseek-chat）")

        base_snap: dict[str, Any] = {}
        base_id = str(payload.get("base_snapshot_id") or "").strip()
        if base_id:
            base_snap = self.storage.get_snapshot(base_id)

        version = str(payload.get("version") or base_snap.get("version") or "v1").strip()
        pi_extensions = (
            payload.get("pi_extensions")
            if isinstance(payload.get("pi_extensions"), list)
            else (base_snap.get("pi_extensions") or [])
        )
        aux_tools = (
            payload.get("aux_tools")
            if isinstance(payload.get("aux_tools"), list)
            else (base_snap.get("aux_tools") or [])
        )
        skills = (
            payload.get("skills")
            if isinstance(payload.get("skills"), list)
            else (base_snap.get("skills") or [])
        )
        sys_append = (
            str(payload["system_prompt_append"])
            if "system_prompt_append" in payload and payload["system_prompt_append"] is not None
            else str(base_snap.get("system_prompt_append") or "")
        )
        psc = (
            payload.get("pre_submit_check")
            if isinstance(payload.get("pre_submit_check"), dict)
            else (base_snap.get("pre_submit_check") or {})
        )
        budget = (
            payload.get("budget")
            if isinstance(payload.get("budget"), dict)
            else (base_snap.get("budget") or {"timeout_s": 240})
        )
        extra_config = (
            payload.get("extra_config")
            if isinstance(payload.get("extra_config"), dict)
            else (base_snap.get("extra_config") or {})
        )
        if engine_type == "claude-code" and isinstance(payload.get("config"), dict):
            extra_config = {**extra_config, **payload["config"]}
        if engine_type == "openharness":
            extra_config = snapshot_config(payload, base_snap.get("extra_config"))
            resolve_profile(extra_config)
            self.storage.upsert_target({
                "id": target_id, "engine_type": engine_type, "name": "OpenHarness",
                "capabilities": {"profiles": ["G0", "G1", "G2"], "supports_prompt_append": True},
            })
        elif engine_type == "claude-code":
            self.storage.upsert_target({
                "id": target_id, "engine_type": engine_type, "name": "Claude Code",
                "capabilities": {"supports_prompt_append": True},
            })

        canonical = {
            "engine_type": engine_type,
            "version": version,
            "model_id": model_id,
            "pi_extensions": pi_extensions,
            "aux_tools": aux_tools,
            "skills": skills,
            "system_prompt_append": sys_append,
            "pre_submit_check": psc,
            "budget": budget,
            "extra_config": extra_config,
        }
        cfg_hash = content_hash(canonical)
        existing = self.storage.one("SELECT * FROM harness_snapshots WHERE config_hash=?", (cfg_hash,))
        if existing is not None:
            return existing

        short_model = model_id.split("/", 1)[-1]
        name = str(payload.get("name") or f"{engine_type.upper()} · {version} ({short_model})").strip()
        return self.storage.upsert_snapshot(
            {
                "id": new_id("snap"),
                "target_id": target_id,
                "engine_type": engine_type,
                "name": name,
                "version": version,
                "parent_snapshot_id": base_snap.get("id"),
                "model_id": model_id,
                "pi_extensions": pi_extensions,
                "aux_tools": aux_tools,
                "skills": skills,
                "system_prompt_append": sys_append,
                "pre_submit_check": psc,
                "budget": budget,
                "extra_config": extra_config,
                "changes_summary": str(payload.get("changes_summary") or base_snap.get("changes_summary") or ""),
                "status": "active",
                "created_by": "human",
            }
        )

    # ---------- 发起新横评与异步执行 ----------
    def launch_eval_run(self, payload: dict[str, Any]) -> dict[str, Any]:
        suite_id = str(payload.get("suite_id") or "").strip()
        if not suite_id:
            raise EvalError("missing_suite", "请选择题库 (suite_id)")
        suite = self.storage.get_suite(suite_id)
        if suite["suite_kind"] == "terminal_bench_2":
            docker = probe_docker_daemon()
            if not docker["online"]:
                raise EvalError("docker_offline", f"Terminal-Bench 2 需要 Docker Linux 容器：{docker['message']}", status=409)

        # 解析参评快照列表：既支持直接传 snapshot_ids，也支持传 base_snapshot_id/engine_type + 多选 model_ids
        resolved_snapshots: list[dict[str, Any]] = []
        explicit_snap_ids = [str(s).strip() for s in (payload.get("snapshot_ids") or []) if str(s).strip()]
        model_ids = [str(m).strip() for m in (payload.get("model_ids") or []) if str(m).strip()]
        base_snapshot_id = str(payload.get("base_snapshot_id") or "").strip()
        engine_type = str(payload.get("engine_type") or "pi").strip().lower()

        if model_ids:
            for mid in model_ids:
                snap = self.create_or_reuse_snapshot(
                    {
                        "engine_type": engine_type,
                        "model_id": mid,
                        "base_snapshot_id": base_snapshot_id or None,
                        "pi_extensions": payload.get("pi_extensions"),
                        "system_prompt_append": payload.get("system_prompt_append")
                        if "system_prompt_append" in payload
                        else None,
                        "budget": payload.get("budget"),
                        "extra_config": snapshot_config(payload) if engine_type == "openharness" else payload.get("extra_config"),
                    }
                )
                if snap["id"] not in {s["id"] for s in resolved_snapshots}:
                    resolved_snapshots.append(snap)

        for sid in explicit_snap_ids:
            snap = self.storage.get_snapshot(sid)
            if snap["id"] not in {s["id"] for s in resolved_snapshots}:
                resolved_snapshots.append(snap)

        if not resolved_snapshots and base_snapshot_id:
            resolved_snapshots.append(self.storage.get_snapshot(base_snapshot_id))

        if not resolved_snapshots:
            raise EvalError("missing_snapshots", "请至少勾选一个模型或配置快照")

        # 解析待测题目列表
        explicit_task_ids = [str(t).strip() for t in (payload.get("task_ids") or []) if str(t).strip()]
        split_filter = str(payload.get("split") or "dev").strip().lower()
        if explicit_task_ids:
            tasks = [self.storage.get_task_internal(tid) for tid in explicit_task_ids]
            if len(tasks) < len(self.storage.list_tasks_public(suite_id=suite_id, split=split_filter)):
                split_label = "custom"
            else:
                split_label = split_filter
        else:
            public_tasks = self.storage.list_tasks_public(
                suite_id=suite_id,
                split=None if split_filter == "all" else split_filter,
                limit=500,
            )
            tasks = [self.storage.get_task_internal(t["id"]) for t in public_tasks]
            split_label = split_filter

        if not tasks:
            raise EvalError("empty_tasks", "所选题库/分组下没有可运行的评测题")

        repetitions_k = max(1, min(int(payload.get("repetitions_k") or 1), 10))
        max_concurrency = max(1, min(int(payload.get("max_concurrency") or 2), 8))
        total_trials = len(resolved_snapshots) * len(tasks) * repetitions_k

        run_id = new_id("run")
        default_name = f"{suite['name'].split('·')[0].strip()} · {len(tasks)}题 × {len(resolved_snapshots)}配置" + (
            f" (k={repetitions_k})" if repetitions_k > 1 else ""
        )
        run_name = str(payload.get("name") or default_name).strip()

        run_obj = self.storage.upsert_eval_run(
            {
                "id": run_id,
                "name": run_name,
                "suite_id": suite_id,
                "split_filter": split_label,
                "snapshot_ids": [s["id"] for s in resolved_snapshots],
                "task_ids": [t["id"] for t in tasks],
                "repetitions_k": repetitions_k,
                "max_concurrency": max_concurrency,
                "status": "running",
                "progress_completed": 0,
                "progress_total": total_trials,
                "source_tag": "live_eval",
                "started_at": utc_now(),
            }
        )

        # 预先写入 queued 状态单题记录，前端可立即实时看到逐题排队与执行进度
        work_items: list[tuple[str, dict[str, Any], dict[str, Any], int]] = []
        for snap in resolved_snapshots:
            for task in tasks:
                for rep_idx in range(1, repetitions_k + 1):
                    trial_id = new_id("trial")
                    self.storage.upsert_trial_result(
                        {
                            "id": trial_id,
                            "eval_run_id": run_id,
                            "suite_id": suite_id,
                            "task_id": task["id"],
                            "snapshot_id": snap["id"],
                            "engine_type": snap["engine_type"],
                            "model_id": snap["model_id"],
                            "snapshot_version": snap["version"],
                            "split": task.get("split") or "dev",
                            "repetition_index": rep_idx,
                            "status": "queued",
                            "resolved": False,
                            "started_at": None,
                            "finished_at": None,
                        }
                    )
                    work_items.append((trial_id, snap, task, rep_idx))

        cancel_ev = threading.Event()
        worker_thread = threading.Thread(
            target=self._run_batch_worker,
            args=(run_id, work_items, max_concurrency, cancel_ev),
            name=f"eval-run-{run_id}",
            daemon=True,
        )
        with self._lock:
            self._cancel_events[run_id] = cancel_ev
            self._threads[run_id] = worker_thread
        worker_thread.start()
        return self.get_run_detail(run_id)

    def wait_for_eval_run(self, run_id: str) -> dict[str, Any]:
        """Keep a one-shot CLI process alive until its daemon worker finishes."""
        with self._lock:
            worker = self._threads.get(run_id)
        if worker is not None:
            worker.join()
        return self.get_run_detail(run_id)

    def _run_batch_worker(
        self,
        run_id: str,
        work_items: list[tuple[str, dict[str, Any], dict[str, Any], int]],
        max_concurrency: int,
        cancel_ev: threading.Event,
    ) -> None:
        has_unexpected_error: str | None = None
        try:
            with ThreadPoolExecutor(max_workers=max_concurrency) as pool:
                futures = {
                    pool.submit(self._execute_single_trial, run_id, trial_id, snap, task, rep_idx, cancel_ev): trial_id
                    for trial_id, snap, task, rep_idx in work_items
                }
                for fut in as_completed(futures):
                    try:
                        fut.result()
                    except Exception as exc:
                        has_unexpected_error = str(exc)
                    self.storage.refresh_eval_run_metrics(run_id)

            final_status = "canceled" if cancel_ev.is_set() else ("failed" if has_unexpected_error else "completed")
            self.storage.refresh_eval_run_metrics(run_id)
            self.storage.update(
                "eval_runs",
                run_id,
                {
                    "status": final_status,
                    "error_message": has_unexpected_error,
                    "finished_at": utc_now(),
                    "updated_at": utc_now(),
                },
            )
        finally:
            with self._lock:
                self._threads.pop(run_id, None)
                self._cancel_events.pop(run_id, None)

    def _execute_single_trial(
        self,
        run_id: str,
        trial_id: str,
        snap: dict[str, Any],
        task: dict[str, Any],
        rep_idx: int,
        cancel_ev: threading.Event,
    ) -> None:
        if cancel_ev.is_set():
            self.storage.update(
                "trial_results",
                trial_id,
                {"status": "canceled", "finished_at": utc_now()},
            )
            return

        started_ts = utc_now()
        self.storage.update(
            "trial_results",
            trial_id,
            {"status": "running", "started_at": started_ts},
        )

        try:
            if (task.get("verifier_config") or {}).get("mode") == "docker_harbor":
                raise EvalError(
                    "harbor_runtime_required",
                    "Terminal-Bench 2 任务需通过 Harbor 容器运行包启动（请先准备 .terminal-bench/runtime-cache）",
                    status=409,
                )
            adapter = get_engine_adapter(snap["engine_type"])
            if snap["engine_type"] == "openharness":
                # Snapshots are shared across repetitions and must stay immutable.
                snap = {**snap, "trial_id": trial_id, "trace_id": trial_id}
            exec_out = adapter.execute_git_task(
                snapshot=snap,
                task=task,
                data_dir=self.data_dir,
                cancel_event=cancel_ev,
            )
            if exec_out.get("canceled") or cancel_ev.is_set():
                self.storage.update(
                    "trial_results",
                    trial_id,
                    {"status": "canceled", "finished_at": utc_now()},
                )
                return

            patch_text = str(exec_out.get("model_patch") or "")
            traj = exec_out["trajectory"]
            usage = traj.get("usage") or {}

            verdict = verify_local_git_task(
                task=task,
                model_patch=patch_text,
                data_dir=self.data_dir,
            )
            resolved = bool(verdict.get("resolved", False))
            turns = int(usage.get("turns") or 0)
            total_tokens = int(usage.get("total_tokens") or 0)
            attempts = int(usage.get("attempts") or 1)
            ran_tests = bool(traj.get("ran_tests", False))

            failure_class = classify_failure(
                resolved=resolved,
                model_patch=patch_text,
                verdict=verdict,
                turns=turns,
                total_tokens=total_tokens,
                attempts=attempts,
                ran_tests=ran_tests,
                gold_patch=str(task.get("gold_patch") or ""),
            )
            rel_traj = self.storage.save_trajectory_file(run_id, trial_id, traj)
            tool_counts = usage.get("tool_counts") or {}
            p2p_failed = verdict.get("p2p_failed") or []

            self.storage.upsert_trial_result(
                {
                    "id": trial_id,
                    "eval_run_id": run_id,
                    "suite_id": task["suite_id"],
                    "task_id": task["id"],
                    "snapshot_id": snap["id"],
                    "engine_type": snap["engine_type"],
                    "model_id": snap["model_id"],
                    "snapshot_version": snap["version"],
                    "split": task.get("split") or "dev",
                    "repetition_index": rep_idx,
                    "status": "completed",
                    "resolved": resolved,
                    "failure_class": failure_class,
                    "input_tokens": int(usage.get("input_tokens") or 0),
                    "output_tokens": int(usage.get("output_tokens") or 0),
                    "cache_read_tokens": int(usage.get("cache_read_tokens") or 0),
                    "cache_write_tokens": int(usage.get("cache_write_tokens") or 0),
                    "total_tokens": total_tokens,
                    "estimated_cost": float(usage.get("estimated_cost") or 0.0),
                    "duration_s": float(exec_out.get("duration_s") or 0.0),
                    "turns": turns,
                    "attempts": attempts,
                    "tool_calls_count": int(usage.get("tool_calls") or 0),
                    "tool_counts": tool_counts,
                    "f2p_pass": int(verdict.get("f2p_pass") or 0),
                    "f2p_total": int(verdict.get("f2p_total") or 0),
                    "p2p_pass": int(verdict.get("p2p_pass") or 0),
                    "p2p_total": int(verdict.get("p2p_total") or 0),
                    "p2p_regressions": len(p2p_failed),
                    "apply_ok": bool(verdict.get("apply_ok", False)),
                    "ran_tests": ran_tests,
                    "timed_out": bool(exec_out.get("timed_out", False)),
                    "model_patch": patch_text,
                    "verdict": verdict,
                    "trajectory_relpath": rel_traj,
                    "meta": {
                        "attempts": exec_out.get("attempts_meta") or [],
                        "pre_submit_checks": exec_out.get("pre_submit_checks") or [],
                        "untracked_files": exec_out.get("untracked_files") or [],
                        "final_text": traj.get("final_text") or "",
                        "commands": traj.get("commands") or [],
                        "errors": traj.get("errors") or [],
                        "plugin_triggers": traj.get("plugin_triggers") or {},
                        "plugin_saved_chars": int(usage.get("plugin_saved_chars") or 0),
                        "plugin_actions": traj.get("plugin_actions") or [],
                        "source": "live_eval",
                    },
                    "started_at": started_ts,
                    "finished_at": utc_now(),
                }
            )
        except Exception as exc:
            self.storage.upsert_trial_result(
                {
                    "id": trial_id,
                    "eval_run_id": run_id,
                    "suite_id": task["suite_id"],
                    "task_id": task["id"],
                    "snapshot_id": snap["id"],
                    "engine_type": snap["engine_type"],
                    "model_id": snap["model_id"],
                    "snapshot_version": snap["version"],
                    "split": task.get("split") or "dev",
                    "repetition_index": rep_idx,
                    "status": "failed",
                    "resolved": False,
                    "failure_class": "empty_or_invalid_patch",
                    "verdict": {"error": str(exc), "resolved": False},
                    "meta": {"errors": [str(exc)], "source": "live_eval"},
                    "started_at": started_ts,
                    "finished_at": utc_now(),
                }
            )

    def cancel_eval_run(self, run_id: str) -> dict[str, Any]:
        run = self.storage.get_eval_run(run_id)
        with self._lock:
            ev = self._cancel_events.get(run_id)
        if ev is not None:
            ev.set()
        self.storage.update(
            "eval_runs",
            run_id,
            {
                "cancel_requested": True,
                "status": "canceled" if run["status"] in {"queued", "running"} else run["status"],
                "updated_at": utc_now(),
            },
        )
        return self.get_run_detail(run_id)

    def get_run_detail(self, run_id: str) -> dict[str, Any]:
        run = self.storage.get_eval_run(run_id)
        trials = self.storage.list_trials(eval_run_id=run_id, limit=1000)
        return {
            **run,
            "trials": trials,
        }

    # ---------- 题库导入转发 ----------
    def search_swebench_catalog(self, *, repo: str | None = None, q: str | None = None, limit: int = 100) -> dict[str, Any]:
        return search_swebench_parquet_catalog(
            self.storage,
            repo=repo,
            q=q,
            limit=limit,
            parquet_path=self._parquet_path,
        )

    def import_swebench_tasks(self, *, instance_ids: list[str], split: str = "regression") -> dict[str, Any]:
        return import_swebench_from_parquet(
            self.storage,
            instance_ids=instance_ids,
            split=split,
            parquet_path=self._parquet_path,
        )

    def import_custom_git_bug(self, payload: dict[str, Any]) -> dict[str, Any]:
        return import_custom_git_task(self.storage, payload)

    # ---------- Pi 原生 .ts 插件库与三重门禁 ----------
    def list_extensions(self) -> list[dict[str, Any]]:
        sync_builtin_extensions(self.storage, run_cli_probe=False)
        return self.storage.list_extension_records()

    def validate_extension(self, payload: dict[str, Any]) -> dict[str, Any]:
        source_code = str(payload.get("source_code") or "")
        filename = str(payload.get("filename") or "candidate.ts").strip() or "candidate.ts"
        run_cli_probe = bool(payload.get("run_cli_probe", False))
        report = ExtensionValidator.validate(
            source_code,
            filename=filename,
            run_cli_probe=run_cli_probe,
        )
        if payload.get("record_audit"):
            ext_id = str(payload.get("id") or new_id("ext-audit"))
            name = str(payload.get("name") or Path(filename).stem)
            rec = self.storage.upsert_extension_record(
                {
                    "id": ext_id,
                    "name": name,
                    "file_path": str(payload.get("file_path") or f"extensions/generated/{filename}"),
                    "level": str(payload.get("level") or "level2_audit"),
                    "title": str(payload.get("title") or f"候选插件校验记录 ({name})"),
                    "target_failure": str(payload.get("target_failure") or ""),
                    "description": str(payload.get("description") or ""),
                    "source_code": source_code,
                    "default_params": payload.get("default_params") or {},
                    "syntax_ok": report["syntax_ok"],
                    "security_ok": report["security_ok"],
                    "smoke_ok": report["smoke_ok"],
                    "registered_tools": report["registered_tools"],
                    "registered_handlers": report["registered_handlers"],
                    "validation_errors": report["errors"],
                    "validation_report": report["gates"],
                    "status": report["status"],
                    "created_by": str(payload.get("created_by") or "security_validator"),
                }
            )
            report["record"] = rec
        return report

    def diff_extensions(self, left_id: str, right_id: str) -> dict[str, Any]:
        left = self.storage.get_extension_record(left_id)
        right = self.storage.get_extension_record(right_id)
        return diff_extension_records(left, right)
