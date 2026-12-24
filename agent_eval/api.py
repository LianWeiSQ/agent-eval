"""Agent-Eval 2.0 HTTP REST API 与静态控制台服务（默认端口 http://127.0.0.1:8780）。"""
from __future__ import annotations

import json
import mimetypes
import re
import socket
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .ablation_runner import (
    build_ablation_matrix,
    evaluate_promotion_gates,
    load_rsi_workspace_overview,
    probe_langfuse_health,
    render_ablation_markdown_report,
    save_ablation_report,
    summarize_experiment_arm,
)
from .common import EvalError, new_id, redact
from .engine_adapters import ENGINE_ADAPTERS
from .eval_engine import AgentEvalPlatform
from .process_rubric import (
    evaluate_trajectory,
    evaluate_trial_dual_layer,
    get_task_rubric,
    list_task_rubrics,
)


STATIC_ROOT = Path(__file__).resolve().parent / "static"


def _first(query: dict[str, list[str]], key: str, default: str | None = None) -> str | None:
    vals = query.get(key)
    return vals[0] if vals else default


def _bool_param(val: str | None) -> bool | None:
    if val is None or val == "":
        return None
    low = val.strip().lower()
    if low in {"1", "true", "yes", "pass"}:
        return True
    if low in {"0", "false", "no", "fail"}:
        return False
    return None


class ApiV2Handler(BaseHTTPRequestHandler):
    server_version = "AgentEval/2.0"
    platform: AgentEvalPlatform

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[agent-eval-2.0] {self.address_string()} {format % args}")

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(HTTPStatus.NO_CONTENT)
        self._cors()
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_HEAD(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")

    def _body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length > 10 * 1024 * 1024:
            raise EvalError("payload_too_large", "请求体不能超过 10 MB", status=413)
        if not length:
            return {}
        try:
            value = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise EvalError("invalid_json", f"请求 JSON 无法解析：{exc}") from exc
        if not isinstance(value, dict):
            raise EvalError("invalid_json", "请求体顶层必须是 JSON 对象")
        return value

    def _dispatch(self, method: str) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        request_id = self.headers.get("X-Request-ID") or new_id("req")
        try:
            if path == "/health":
                return self._json(
                    200,
                    {"status": "ok", "service": "agent-eval", "version": "2.0.0"},
                    request_id,
                )
            if not path.startswith("/api/"):
                return self._static(path)
            if method == "GET":
                zip_match = re.fullmatch(r"/api/v2/exports/harness-profile/([^/]+)\.zip", path)
                if zip_match or path == "/api/v2/exports/harness-profile/download":
                    snap_id = zip_match.group(1) if zip_match else (_first(query, "snapshot_id") or "champion")
                    return self._download_harness_profile_zip(snap_id, request_id)
            body = self._body() if method == "POST" else {}
            data, status = self._route(method, path, query, body)
            return self._json(status, data, request_id)
        except EvalError as exc:
            self._json(exc.status, None, request_id, error={"code": exc.code, "message": exc.message})
        except Exception as exc:
            self._json(500, None, request_id, error={"code": "internal_error", "message": str(exc)})

    def _route(
        self,
        method: str,
        path: str,
        query: dict[str, list[str]],
        body: dict[str, Any],
    ) -> tuple[Any, int]:
        pf = self.platform
        st = pf.storage

        if method == "GET" and path == "/api/v2/overview":
            return pf.get_overview(), 200
        if method == "POST" and path == "/api/v2/bootstrap":
            return pf.bootstrap(), 200
        if method == "GET" and path == "/api/v2/models":
            return pf.get_overview()["models_catalog"], 200
        if method == "GET" and path == "/api/v2/targets":
            return st.list_targets(), 200

        if path == "/api/v2/snapshots":
            if method == "GET":
                return st.list_snapshots(engine_type=_first(query, "engine_type")), 200
            return pf.create_or_reuse_snapshot(body), 201

        if method == "GET" and path == "/api/v2/matrix":
            rows = st.build_matrix_rows(
                suite_id=_first(query, "suite_id"),
                split=_first(query, "split"),
            )
            return {"rows": rows, "total": len(rows)}, 200

        if path == "/api/v2/runs":
            if method == "GET":
                return st.list_eval_runs(suite_id=_first(query, "suite_id")), 200
            return pf.launch_eval_run(body), 201

        match = re.fullmatch(r"/api/v2/runs/([^/]+)", path)
        if match and method == "GET":
            return pf.get_run_detail(match.group(1)), 200

        match = re.fullmatch(r"/api/v2/runs/([^/]+)/cancel", path)
        if match and method == "POST":
            return pf.cancel_eval_run(match.group(1)), 200

        if path == "/api/v2/extensions":
            if method == "GET":
                items = pf.list_extensions()
                return {"items": items, "total": len(items)}, 200

        if method == "POST" and path == "/api/v2/extensions/validate":
            return pf.validate_extension(body), 200

        if method == "GET" and path == "/api/v2/extensions/diff":
            left_id = _first(query, "left") or ""
            right_id = _first(query, "right") or ""
            if not left_id or not right_id:
                raise EvalError("missing_params", "请同时传入 left 与 right 两个插件 ID")
            return pf.diff_extensions(left_id, right_id), 200

        match = re.fullmatch(r"/api/v2/extensions/([^/]+)", path)
        if match and method == "GET" and match.group(1) != "diff":
            return st.get_extension_record(match.group(1)), 200

        if path == "/api/v2/evolution":
            if method == "GET":
                return {"experiments": st.list_evolution_experiments()}, 200
            if method == "POST":
                return pf.evolver.start_experiment(body), 201

        if method == "POST" and path == "/api/v2/evolution/start":
            return pf.evolver.start_experiment(body), 201

        match = re.fullmatch(r"/api/v2/evolution/([^/]+)", path)
        if match and method == "GET" and match.group(1) != "start":
            return st.get_evolution_experiment(match.group(1)), 200

        match = re.fullmatch(r"/api/v2/evolution/([^/]+)/cancel", path)
        if match and method == "POST":
            return pf.evolver.cancel_experiment(match.group(1)), 200

        match = re.fullmatch(r"/api/v2/evolution/([^/]+)/decide", path)
        if match and method == "POST":
            gen_id = str(body.get("generation_id") or "").strip()
            action = str(body.get("action") or "").strip()
            if not gen_id or not action:
                raise EvalError("missing_params", "请提供 generation_id 与 action (approve / reject)")
            return (
                pf.evolver.decide_human_review(
                    exp_id=match.group(1),
                    generation_id=gen_id,
                    action=action,
                    reason=str(body.get("reason") or ""),
                    run_holdout=bool(body.get("run_holdout", True)),
                ),
                200,
            )

        if method == "GET" and path == "/api/v2/trials":
            limit = int(_first(query, "limit", "300") or "300")
            items = st.list_trials(
                eval_run_id=_first(query, "eval_run_id"),
                suite_id=_first(query, "suite_id"),
                engine_type=_first(query, "engine_type"),
                model_id=_first(query, "model_id"),
                snapshot_id=_first(query, "snapshot_id"),
                task_id=_first(query, "task_id"),
                split=_first(query, "split"),
                resolved=_bool_param(_first(query, "resolved")),
                failure_class=_first(query, "failure_class"),
                status=_first(query, "status"),
                q=_first(query, "q"),
                limit=limit,
            )
            return {"items": items, "total": len(items)}, 200

        match = re.fullmatch(r"/api/v2/trials/([^/]+)", path)
        if match and method == "GET":
            return self._enrich_trial_detail(st.get_trial_detail(match.group(1))), 200

        if method == "GET" and path == "/api/v2/ab-tasks":
            tasks = st.list_ab_comparable_tasks(suite_id=_first(query, "suite_id"))
            return {"items": tasks, "total": len(tasks)}, 200

        if method == "GET" and path == "/api/v2/ab-compare":
            left_id = _first(query, "left") or ""
            right_id = _first(query, "right") or ""
            if not left_id or not right_id:
                raise EvalError("missing_params", "请同时指定 left 与 right 两条单题运行 ID")
            cmp = st.compare_trials_ab(left_id, right_id)
            cmp["left"] = self._enrich_trial_detail(cmp["left"])
            cmp["right"] = self._enrich_trial_detail(cmp["right"])
            left_de = cmp["left"]["dual_eval"]
            right_de = cmp["right"]["dual_eval"]
            delta = dict(cmp.get("delta") or {})
            delta["process_score_delta"] = round(
                float(right_de["process_score"]) - float(left_de["process_score"]),
                1,
            )
            delta["process_transition"] = (
                f"{left_de['process_score']:.1f} → {right_de['process_score']:.1f}"
            )
            delta["quadrant_transition"] = (
                f"{left_de['quadrant_label_zh']} → {right_de['quadrant_label_zh']}"
            )
            delta["tags_resolved"] = [
                t for t in left_de["diagnostic_tags"] if t not in right_de["diagnostic_tags"]
            ]
            delta["tags_introduced"] = [
                t for t in right_de["diagnostic_tags"] if t not in left_de["diagnostic_tags"]
            ]
            cmp["delta"] = delta
            return cmp, 200

        # ---------- M1-B：题目级过程 Rubric 配置与轨迹双层评估接口 ----------
        if method == "GET" and path in {"/api/rubrics", "/api/v2/rubrics"}:
            target_tid = (_first(query, "task_id") or "").strip()
            if target_tid:
                return get_task_rubric(target_tid), 200
            return (
                list_task_rubrics(
                    repo=_first(query, "repo"),
                    split=_first(query, "split"),
                    q=_first(query, "q"),
                ),
                200,
            )

        rubric_match = re.fullmatch(r"/api(?:/v2)?/rubrics/([^/]+)", path)
        if rubric_match and method == "GET":
            return get_task_rubric(rubric_match.group(1)), 200

        if method == "POST" and path in {"/api/evaluate-trajectory", "/api/v2/evaluate-trajectory"}:
            return self._handle_evaluate_trajectory(body), 200

        # ---------- M2-B：RSI 经验飞轮、五维消融矩阵与 Hard-Holdout 三重准入门禁接口 ----------
        if method == "GET" and path in {"/api/rsi/overview", "/api/v2/rsi/overview"}:
            oh_adapter = ENGINE_ADAPTERS.get("openharness")
            oh_health = (
                oh_adapter.probe_health()
                if oh_adapter is not None
                else {"engine_type": "openharness", "ready": False, "message": "OpenHarnessAdapter 未注册"}
            )
            return (
                load_rsi_workspace_overview(
                    st.data_dir,
                    storage=st,
                    openharness_health=oh_health,
                    langfuse_base_url=_first(query, "langfuse_base_url"),
                ),
                200,
            )

        if method == "GET" and path in {"/api/rsi/matrix", "/api/v2/rsi/matrix"}:
            inc_abl = _bool_param(_first(query, "include_ablations"))
            return (
                build_ablation_matrix(
                    experience_pack_path=_first(query, "experience_pack_path") or "",
                    include_single_factor_ablations=(inc_abl is not False),
                ),
                200,
            )

        if method == "GET" and path in {"/api/rsi/langfuse-health", "/api/v2/rsi/langfuse-health"}:
            return probe_langfuse_health(_first(query, "base_url")), 200

        if method == "POST" and path in {"/api/rsi/evaluate-promotion", "/api/v2/rsi/evaluate-promotion"}:
            return self._handle_evaluate_rsi_promotion(body), 200

        if method == "GET" and path == "/api/v2/suites":
            return st.list_suites(), 200

        if method == "GET" and path == "/api/v2/tasks":
            limit = int(_first(query, "limit", "300") or "300")
            items = st.list_tasks_public(
                suite_id=_first(query, "suite_id"),
                split=_first(query, "split"),
                repo=_first(query, "repo"),
                q=_first(query, "q"),
                limit=limit,
            )
            return {"items": items, "total": len(items)}, 200

        match = re.fullmatch(r"/api/v2/tasks/([^/]+)", path)
        if match and method == "GET":
            if match.group(1) != "custom-git":
                task_item = dict(st.get_task_public(match.group(1)))
                task_item["process_rubric"] = get_task_rubric(task_item["id"])
                return task_item, 200

        if method == "POST" and path == "/api/v2/tasks/custom-git":
            return pf.import_custom_git_bug(body), 201

        if method == "GET" and path == "/api/v2/swebench/catalog":
            limit = int(_first(query, "limit", "100") or "100")
            return (
                pf.search_swebench_catalog(
                    repo=_first(query, "repo"),
                    q=_first(query, "q"),
                    limit=limit,
                ),
                200,
            )

        if method == "POST" and path == "/api/v2/swebench/import":
            instance_ids = body.get("instance_ids")
            if not isinstance(instance_ids, list):
                raise EvalError("invalid_instance_ids", "instance_ids 必须是题目 ID 数组")
            return (
                pf.import_swebench_tasks(
                    instance_ids=[str(x) for x in instance_ids],
                    split=str(body.get("split") or "regression"),
                ),
                201,
            )

        # ---------- M3：本机 ~/.pi/agent 同步/备份/回滚 与 Harness Profile Bundle (.zip) 导出 ----------
        if method == "GET" and path == "/api/v2/pi-sync/preview":
            return pf.pi_sync.preview_sync(_first(query, "snapshot_id")), 200

        if method == "GET" and path == "/api/v2/pi-sync/backups":
            return {
                "backups": pf.pi_sync.list_backups(),
                "audits": st.list_pi_sync_audits(limit=30),
            }, 200

        if method == "POST" and path == "/api/v2/pi-sync/apply":
            return (
                pf.pi_sync.apply_sync(
                    snapshot_id=str(body.get("snapshot_id") or "").strip() or None,
                    run_live_cli_probe=bool(body.get("run_live_cli_probe", True)),
                ),
                200,
            )

        if method == "POST" and path == "/api/v2/pi-sync/rollback":
            return (
                pf.pi_sync.rollback_sync(
                    backup_id=str(body.get("backup_id") or "").strip() or None,
                ),
                200,
            )

        if method == "GET" and path == "/api/v2/exports/harness-profile/preview":
            return pf.bundle_exporter.preview_bundle(_first(query, "snapshot_id")), 200

        if method == "POST" and path == "/api/v2/exports/harness-profile":
            return (
                pf.bundle_exporter.export_bundle(
                    snapshot_id=str(body.get("snapshot_id") or "").strip() or None,
                ),
                201,
            )

        raise EvalError("not_found", f"接口不存在：{method} {path}", status=404)

    @staticmethod
    def _enrich_trial_detail(detail: dict[str, Any]) -> dict[str, Any]:
        enriched = dict(detail)
        enriched["task_rubric"] = get_task_rubric(str(enriched.get("task_id") or ""))
        enriched["dual_eval"] = evaluate_trial_dual_layer(enriched)
        return enriched

    def _handle_evaluate_trajectory(self, body: dict[str, Any]) -> dict[str, Any]:
        trial_id = str(body.get("trial_id") or "").strip()
        rubric_override = body.get("rubric_override") if isinstance(body.get("rubric_override"), dict) else None
        langfuse_base = str(body.get("langfuse_base_url") or "").strip() or None

        if trial_id and "trajectory" not in body and "steps" not in body:
            detail = self.platform.storage.get_trial_detail(trial_id)
            if rubric_override is None and langfuse_base is None:
                return evaluate_trial_dual_layer(detail)
            raw_meta = detail.get("meta")
            merged_meta = dict(raw_meta) if isinstance(raw_meta, dict) else {}
            merged_meta.update(
                {
                    "total_tokens": detail.get("total_tokens", 0),
                    "turns": detail.get("turns", 0),
                    "failure_class": detail.get("failure_class"),
                    "p2p_regressions": detail.get("p2p_regressions", 0),
                }
            )
            return evaluate_trajectory(
                detail.get("trajectory"),
                task_id=str(detail.get("task_id") or ""),
                resolved=bool(detail.get("resolved", False)),
                model_patch=str(detail.get("model_patch") or ""),
                verdict=detail.get("verdict") if isinstance(detail.get("verdict"), dict) else None,
                metadata=merged_meta,
                trial_id=trial_id,
                rubric_override=rubric_override,
                langfuse_base_url=langfuse_base,
            ).to_dict()

        traj_input = body.get("trajectory")
        if traj_input is None and isinstance(body.get("steps"), list):
            traj_input = {"steps": body["steps"]}
        if traj_input is None and not body.get("task_id") and not body.get("model_patch"):
            raise EvalError("missing_params", "请提供 trial_id，或传入 trajectory / task_id / model_patch")

        resolved_flag: bool | None = None
        if "resolved" in body and body["resolved"] is not None:
            resolved_flag = bool(body["resolved"])
        elif "result_passed" in body and body["result_passed"] is not None:
            resolved_flag = bool(body["result_passed"])

        patch_text = str(body.get("model_patch") if "model_patch" in body else (body.get("patch") or ""))
        verdict_obj = body.get("verdict") if isinstance(body.get("verdict"), dict) else None
        meta_obj = body.get("metadata") if isinstance(body.get("metadata"), dict) else None

        report = evaluate_trajectory(
            traj_input,
            task_id=str(body.get("task_id") or ""),
            resolved=resolved_flag,
            model_patch=patch_text,
            verdict=verdict_obj,
            metadata=meta_obj,
            trial_id=trial_id,
            rubric_override=rubric_override,
            langfuse_base_url=langfuse_base,
        )
        return report.to_dict()

    def _handle_evaluate_rsi_promotion(self, body: dict[str, Any]) -> dict[str, Any]:
        b_dev = body.get("baseline_dev") if body.get("baseline_dev") is not None else body.get("baseline_dev_trials")
        c_dev = body.get("candidate_dev") if body.get("candidate_dev") is not None else body.get("candidate_dev_trials")
        b_hold = (
            body.get("baseline_holdout")
            if body.get("baseline_holdout") is not None
            else body.get("baseline_holdout_trials")
        )
        c_hold = (
            body.get("candidate_holdout")
            if body.get("candidate_holdout") is not None
            else body.get("candidate_holdout_trials")
        )
        if b_dev is None or c_dev is None or b_hold is None or c_hold is None:
            raise EvalError(
                "missing_params",
                "请完整提供 baseline_dev、candidate_dev、baseline_holdout 与 candidate_holdout 实验数据",
            )

        matrix = build_ablation_matrix()
        cand_arm_cfg = body.get("candidate_arm") if isinstance(body.get("candidate_arm"), dict) else None
        if cand_arm_cfg is None:
            cand_id = str(body.get("candidate_arm_id") or "G2_rsi_recommended").strip()
            cand_arm_cfg = matrix["arms_by_id"].get(cand_id) or {"arm_id": cand_id, "label_zh": cand_id}
        cand_arm_id = str(cand_arm_cfg.get("arm_id") or "G2_rsi_recommended")

        cards = body.get("experience_cards") if isinstance(body.get("experience_cards"), list) else []

        verdict = evaluate_promotion_gates(
            experience_cards=cards,
            baseline_dev=b_dev,
            candidate_dev=c_dev,
            baseline_holdout=b_hold,
            candidate_holdout=c_hold,
            candidate_arm=cand_arm_cfg,
            holdout_task_ids=body.get("holdout_task_ids") if isinstance(body.get("holdout_task_ids"), list) else None,
            holdout_trace_ids=body.get("holdout_trace_ids") if isinstance(body.get("holdout_trace_ids"), list) else None,
            max_strategy_chars=int(body.get("max_strategy_chars") or 200),
            min_efficiency_gain_pct=float(body.get("min_efficiency_gain_pct") or 0.15),
        )

        b_dev_list = b_dev if isinstance(b_dev, list) else None
        b_hold_list = b_hold if isinstance(b_hold, list) else None

        dev_summaries: dict[str, Any] = {}
        holdout_summaries: dict[str, Any] = {}

        if isinstance(b_dev, list):
            s = summarize_experiment_arm(
                b_dev,
                arm_id="G1_hard_guard",
                arm_config=matrix["arms_by_id"].get("G1_hard_guard"),
                split="dev",
            )
            s.pop("trials_digest", None)
            dev_summaries["G1_hard_guard"] = s
        elif isinstance(b_dev, dict):
            dev_summaries["G1_hard_guard"] = b_dev

        if isinstance(c_dev, list):
            s = summarize_experiment_arm(
                c_dev,
                arm_id=cand_arm_id,
                arm_config=cand_arm_cfg,
                split="dev",
                baseline_trials=b_dev_list,
            )
            s.pop("trials_digest", None)
            dev_summaries[cand_arm_id] = s
        elif isinstance(c_dev, dict):
            dev_summaries[cand_arm_id] = c_dev

        if isinstance(b_hold, list):
            s = summarize_experiment_arm(
                b_hold,
                arm_id="G1_hard_guard",
                arm_config=matrix["arms_by_id"].get("G1_hard_guard"),
                split="hard_holdout",
            )
            s.pop("trials_digest", None)
            holdout_summaries["G1_hard_guard"] = s
        elif isinstance(b_hold, dict):
            holdout_summaries["G1_hard_guard"] = b_hold

        if isinstance(c_hold, list):
            s = summarize_experiment_arm(
                c_hold,
                arm_id=cand_arm_id,
                arm_config=cand_arm_cfg,
                split="hard_holdout",
                baseline_trials=b_hold_list,
            )
            s.pop("trials_digest", None)
            holdout_summaries[cand_arm_id] = s
        elif isinstance(c_hold, dict):
            holdout_summaries[cand_arm_id] = c_hold

        extra_dev = body.get("extra_dev_arms") if isinstance(body.get("extra_dev_arms"), dict) else {}
        for aid, a_trials in extra_dev.items():
            if isinstance(a_trials, list):
                s = summarize_experiment_arm(
                    a_trials,
                    arm_id=str(aid),
                    arm_config=matrix["arms_by_id"].get(str(aid)),
                    split="dev",
                    baseline_trials=b_dev_list if str(aid) != "G1_hard_guard" else None,
                )
                s.pop("trials_digest", None)
                dev_summaries[str(aid)] = s

        extra_hold = body.get("extra_holdout_arms") if isinstance(body.get("extra_holdout_arms"), dict) else {}
        for aid, a_trials in extra_hold.items():
            if isinstance(a_trials, list):
                s = summarize_experiment_arm(
                    a_trials,
                    arm_id=str(aid),
                    arm_config=matrix["arms_by_id"].get(str(aid)),
                    split="hard_holdout",
                    baseline_trials=b_hold_list if str(aid) != "G1_hard_guard" else None,
                )
                s.pop("trials_digest", None)
                holdout_summaries[str(aid)] = s

        report_payload: dict[str, Any] = {
            "candidate_arm_id": cand_arm_id,
            "gate_verdict": verdict,
            "dev_summaries": dev_summaries,
            "holdout_summaries": holdout_summaries,
            "experience_cards": cards,
        }
        report_payload["markdown_report"] = render_ablation_markdown_report(report_payload)

        if bool(body.get("persist", False)):
            fname = str(body.get("report_filename") or "latest_ablation_report.json")
            report_payload["saved_relpath"] = save_ablation_report(
                self.platform.storage.data_dir,
                report_payload,
                filename=fname,
            )

        return report_payload

    def _download_harness_profile_zip(self, snapshot_id: str, request_id: str) -> None:
        exported = self.platform.bundle_exporter.export_bundle(snapshot_id)
        zip_path = Path(exported["zip_path"])
        raw = zip_path.read_bytes()
        filename = exported["zip_filename"]
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("X-Request-ID", request_id)
        self.send_header("X-Bundle-SHA256", exported["zip_sha256"])
        self.end_headers()
        self.wfile.write(raw)

    def _static(self, path: str) -> None:
        relative = "index.html" if path in {"/", "/index.html"} else path.lstrip("/")
        target = (STATIC_ROOT / relative).resolve()
        if STATIC_ROOT not in target.parents or not target.is_file():
            target = STATIC_ROOT / "index.html"
        content = target.read_bytes()
        media_type, _ = mimetypes.guess_type(str(target))
        if target.suffix == ".js":
            media = "application/javascript; charset=utf-8"
        elif target.suffix == ".css":
            media = "text/css; charset=utf-8"
        elif target.suffix == ".html":
            media = "text/html; charset=utf-8"
        else:
            media = media_type or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", media)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(content)

    def _json(
        self,
        status: int,
        data: Any,
        request_id: str,
        *,
        error: dict[str, Any] | None = None,
    ) -> None:
        payload = json.dumps(
            {
                "ok": error is None,
                "request_id": request_id,
                "data": redact(data),
                "error": error,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        self.send_response(status)
        self._cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("X-Request-ID", request_id)
        self.end_headers()
        self.wfile.write(payload)

    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Request-ID")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")


class EvaluationHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            self.allow_reuse_address = False
        super().server_bind()


def serve(platform: AgentEvalPlatform, *, host: str = "127.0.0.1", port: int = 8780) -> None:
    handler_cls = type("BoundApiV2Handler", (ApiV2Handler,), {"platform": platform})
    server = EvaluationHTTPServer((host, port), handler_cls)
    print(f"Agent-Eval 2.0 Web 控制台已启动: http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        platform.close()
