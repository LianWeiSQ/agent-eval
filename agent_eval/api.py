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

from .common import EvalError, new_id, redact
from .eval_engine import AgentEvalPlatform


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
            return st.get_trial_detail(match.group(1)), 200

        if method == "GET" and path == "/api/v2/ab-tasks":
            tasks = st.list_ab_comparable_tasks(suite_id=_first(query, "suite_id"))
            return {"items": tasks, "total": len(tasks)}, 200

        if method == "GET" and path == "/api/v2/ab-compare":
            left_id = _first(query, "left") or ""
            right_id = _first(query, "right") or ""
            if not left_id or not right_id:
                raise EvalError("missing_params", "请同时指定 left 与 right 两条单题运行 ID")
            return st.compare_trials_ab(left_id, right_id), 200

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
                return st.get_task_public(match.group(1)), 200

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
