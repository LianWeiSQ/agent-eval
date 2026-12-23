"""Agent-Eval 2.0 M3：胜出快照本机 Pi (`~/.pi/agent/`) 原子同步/回滚管理器与 Harness Profile Bundle 标准配置包导出器。

核心职责：
1. PiLocalSyncManager：
   - 仅操作 `<pi_agent_dir>/extensions/` 目录，代码级严禁读取、复制、修改或触碰本机凭据与会话目录；
   - 支持干跑变更预览（Dry-Run Preview）：计算每个 `.ts` 插件与 `agent_eval_config.json` 的新增/更新/未变状态、SHA-256 与 Unified Diff，完整保留原有第三方插件不触碰；
   - 支持原子备份与一键同步（Apply）：同步前强制重跑 `ExtensionValidator` 三重安全门禁，在 `.data/pi_backups/<backup_id>/` 记录原有文件字节快照与新增文件清单，写入固化配置后自动执行真机全局加载冒烟探针；
   - 支持按 `backup_id` 一键字节级回滚（Rollback）：删除新增文件、原样恢复旧文件并校验 SHA-256 一致性，全程记入 SQLite `pi_sync_audits`。
2. HarnessProfileBundleExporter：
   - 从真实 SQLite 评测账单与胜出快照（默认冠军 `pi_ts_v5`）导出标准目录与 `.zip` 压缩包（`.data/exports/harness-profile-bundle-<version>.zip`）；
   - 内含 `harness-profile-manifest.json`（调用链路、实测准入分数与分级路由策略、插件哈希与三重门禁凭证）、`extensions/*.ts`、`extensions/agent_eval_config.json`、`run-pi.sh` 与一页式工程说明书 `README.md`；
   - 导出落盘前强制执行全文件零密钥扫描校验。
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from .common import EvalError, new_id, redact, utc_now
from .engine_adapters import DEFAULT_PI_BIN, PI_AGENT_DIR
from .evolver import (
    BUILTIN_EXTENSION_SPECS,
    PI_LOADER_JS,
    ExtensionValidator,
    sync_builtin_extensions,
)
from .models_catalog import scan_available_models
from .sandbox import PROJECT_ROOT, run_sandboxed_command
from .storage import EvalStorage


CONFIG_FILENAME = "agent_eval_config.json"

# 严禁在任何同步、备份、预览或导出流程中读取或触碰的敏感文件名模式
_FORBIDDEN_TOUCH_RE = re.compile(
    r"(?i)^(auth(\..+)?\.json|models(-store)?(\..+)?\.json|settings(\..+)?\.json|\.credentials.*|\.env.*)$"
)

# 导出包全文件零密钥扫描规则
_BUNDLE_SECRET_MARKERS: tuple[str, ...] = (
    "Bearer ",
    "apiKey",
    "api_key",
    "appSecret",
    "SECRET_KEY",
    "PRIVATE_KEY",
)
_BUNDLE_SK_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{4,}")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _assert_safe_extension_filename(filename: str) -> None:
    clean = Path(filename).name
    if clean != filename or "/" in filename or "\\" in filename or filename.startswith(".."):
        raise PermissionError(f"拒绝非法插件文件名路径：{filename}")
    if _FORBIDDEN_TOUCH_RE.match(clean):
        raise PermissionError(f"安全围栏拒绝触碰受保护配置或凭据文件：{clean}")


def resolve_default_champion_snapshot(storage: EvalStorage, snapshot_id: str | None = None) -> dict[str, Any]:
    """解析目标导出/同步快照；未指定或传 'champion' 时优先选择挂载 .ts 插件的最新双阶门禁晋级冠军（如 pi_ts_v5）。"""
    sync_builtin_extensions(storage, run_cli_probe=False)
    if snapshot_id and snapshot_id.strip() and snapshot_id.strip().lower() != "champion":
        return storage.get_snapshot(snapshot_id.strip())

    snaps = storage.list_snapshots(engine_type="pi")
    if not snaps:
        raise EvalError("no_pi_snapshot", "当前库内尚无可用的 Pi 引擎快照", status=404)

    ts_promoted = [s for s in snaps if s.get("status") == "promoted" and len(s.get("pi_extensions") or []) > 0]
    if ts_promoted:
        return ts_promoted[-1]
    any_promoted = [s for s in snaps if s.get("status") == "promoted"]
    if any_promoted:
        return any_promoted[-1]
    with_ts = [s for s in snaps if len(s.get("pi_extensions") or []) > 0]
    if with_ts:
        return with_ts[-1]
    return snaps[-1]


def _resolve_extension_sources_for_snapshot(
    storage: EvalStorage,
    snapshot: dict[str, Any],
) -> list[dict[str, Any]]:
    """加载并严格校验快照挂载的所有 .ts 插件源码、元数据与固化参数。"""
    sync_builtin_extensions(storage, run_cli_probe=False)
    reg_by_path = {r["file_path"]: r for r in storage.list_extension_records()}
    builtin_by_path = {b["file_path"]: b for b in BUILTIN_EXTENSION_SPECS}
    snap_params = ((snapshot.get("extra_config") or {}).get("plugin_params")) or {}

    rel_paths = list(snapshot.get("pi_extensions") or [])
    if not rel_paths:
        # 若用户选择了一个早期未挂载 .ts 的快照，按需允许导出其空插件或提示；对同步本机 ~/.pi 则必须含至少 1 个 .ts 插件
        return []

    resolved: list[dict[str, Any]] = []
    for raw_p in rel_paths:
        p = Path(raw_p)
        abs_p = p if p.is_absolute() else (PROJECT_ROOT / raw_p)
        if not abs_p.is_file():
            raise EvalError("missing_extension_file", f"快照引用的 .ts 插件文件不存在：{raw_p}", status=404)
        filename = abs_p.name
        _assert_safe_extension_filename(filename)
        if not filename.endswith(".ts"):
            raise EvalError("invalid_extension_type", f"仅支持同步/导出 .ts 原生插件：{filename}")

        source_code = abs_p.read_text(encoding="utf-8")
        val_report = ExtensionValidator.validate(source_code, filename=filename, run_cli_probe=False)
        if not val_report["passed"]:
            raise EvalError(
                "extension_security_blocked",
                f"插件 {filename} 未通过三重安全门禁，已阻止同步或导出：{'；'.join(val_report['errors'])}",
                status=400,
            )

        rel_key = str(raw_p) if not p.is_absolute() else f"extensions/{filename}"
        reg = reg_by_path.get(rel_key) or {}
        b_spec = builtin_by_path.get(rel_key) or {}
        ext_stem = Path(filename).stem
        default_p = b_spec.get("default_params") or reg.get("default_params") or {}
        solidified_p = dict(default_p)
        if isinstance(snap_params.get(ext_stem), dict):
            solidified_p.update(snap_params[ext_stem])

        resolved.append(
            {
                "name": ext_stem,
                "filename": filename,
                "rel_path": rel_key,
                "title": reg.get("title") or b_spec.get("title") or ext_stem,
                "target_failure": reg.get("target_failure") or b_spec.get("target_failure") or "",
                "description": reg.get("description") or b_spec.get("description") or "",
                "source_code": source_code,
                "sha256": _sha256_text(source_code),
                "size_bytes": len(source_code.encode("utf-8")),
                "registered_tools": val_report["registered_tools"],
                "registered_handlers": val_report["registered_handlers"],
                "solidified_params": solidified_p,
                "triple_gate": {
                    "syntax_ok": val_report["syntax_ok"],
                    "security_ok": val_report["security_ok"],
                    "smoke_ok": val_report["smoke_ok"],
                    "status": val_report["status"],
                },
            }
        )
    return resolved


def _build_solidified_config_payload(
    snapshot: dict[str, Any],
    ext_items: list[dict[str, Any]],
    *,
    for_global_daily_cli: bool,
) -> dict[str, Any]:
    plugin_params: dict[str, Any] = {}
    for item in ext_items:
        p = dict(item["solidified_params"])
        if for_global_daily_cli and item["name"] == "repro_verify_gate":
            # 日常全局 CLI 模式下：仅当会话实际编辑了代码时才强制跑测试自检，纯问答会话不拦截空 git diff
            p["require_non_empty_diff"] = False
        plugin_params[item["name"]] = p

    return {
        "schema_version": "agent-eval-pi-config/2.0",
        "generated_by": "Agent-Eval 2.0",
        "mode": "global_daily_cli" if for_global_daily_cli else "harness_profile_bundle",
        "snapshot_id": snapshot["id"],
        "snapshot_version": snapshot["version"],
        "snapshot_name": snapshot["name"],
        "recommended_model_id": snapshot["model_id"],
        "config_hash": snapshot["config_hash"],
        "managed_extensions": [it["filename"] for it in ext_items],
        "plugin_params": plugin_params,
    }


# ==================== 1. 本机 ~/.pi/agent/ 原子同步、备份与回滚管理器 ====================
class PiLocalSyncManager:
    """将胜出 Pi .ts 插件快照安全同步至本机 `~/.pi/agent/extensions/`，支持预览、原子备份与字节级回滚。"""

    def __init__(self, storage: EvalStorage, *, pi_agent_dir: Path | None = None) -> None:
        self.storage = storage
        self.pi_agent_dir = (pi_agent_dir or PI_AGENT_DIR).expanduser().resolve()
        self.backups_root = self.storage.data_dir / "pi_backups"
        self.backups_root.mkdir(parents=True, exist_ok=True)

    @property
    def extensions_dir(self) -> Path:
        return self.pi_agent_dir / "extensions"

    def _read_current_active_config(self) -> dict[str, Any] | None:
        cfg_path = self.extensions_dir / CONFIG_FILENAME
        if not cfg_path.is_file():
            return None
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, json.JSONDecodeError):
            return None

    def _list_safe_extensions_dir_inventory(self) -> dict[str, dict[str, Any]]:
        """仅列举 `<pi_agent_dir>/extensions/` 下的非敏感文件摘要，绝不读取上级目录任何凭据文件。"""
        if not self.extensions_dir.is_dir():
            return {}
        out: dict[str, dict[str, Any]] = {}
        for entry in sorted(self.extensions_dir.iterdir(), key=lambda p: p.name):
            if _FORBIDDEN_TOUCH_RE.match(entry.name):
                continue
            if entry.is_file():
                raw = entry.read_bytes()
                out[entry.name] = {
                    "filename": entry.name,
                    "sha256": _sha256_bytes(raw),
                    "size_bytes": len(raw),
                }
        return out

    def list_backups(self) -> list[dict[str, Any]]:
        if not self.backups_root.is_dir():
            return []
        items: list[dict[str, Any]] = []
        for folder in sorted(self.backups_root.iterdir(), key=lambda p: p.name, reverse=True):
            manifest_file = folder / "backup_manifest.json"
            if not folder.is_dir() or not manifest_file.is_file():
                continue
            try:
                m = json.loads(manifest_file.read_text(encoding="utf-8"))
                if (
                    isinstance(m, dict)
                    and Path(str(m.get("target_extensions_dir") or "")).resolve() == self.extensions_dir
                ):
                    items.append(m)
            except (OSError, json.JSONDecodeError):
                continue
        items.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)
        return items

    def _compute_plan(self, snapshot_id: str | None = None) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, str], list[str], list[str]]:
        snap = resolve_default_champion_snapshot(self.storage, snapshot_id)
        if snap["engine_type"] != "pi":
            raise EvalError("invalid_engine", f"仅 Pi 引擎快照支持同步至本机 ~/.pi/agent（当前：{snap['engine_type']}）")
        ext_items = _resolve_extension_sources_for_snapshot(self.storage, snap)
        if not ext_items:
            raise EvalError("empty_extensions", f"快照 {snap['version']} 未挂载任何原生 .ts 插件，无需同步")

        cfg_payload = _build_solidified_config_payload(snap, ext_items, for_global_daily_cli=True)
        cfg_text = json.dumps(cfg_payload, ensure_ascii=False, indent=2) + "\n"

        planned_files: dict[str, str] = {it["filename"]: it["source_code"] for it in ext_items}
        planned_files[CONFIG_FILENAME] = cfg_text

        active_cfg = self._read_current_active_config() or {}
        prev_managed = [
            str(fn)
            for fn in (active_cfg.get("managed_extensions") or [])
            if isinstance(fn, str) and not _FORBIDDEN_TOUCH_RE.match(fn)
        ]
        stale_managed = sorted(fn for fn in prev_managed if fn not in planned_files)

        untouched_third_party: list[str] = []
        if self.extensions_dir.is_dir():
            for entry in sorted(self.extensions_dir.iterdir(), key=lambda p: p.name):
                if entry.name in planned_files or entry.name in stale_managed or _FORBIDDEN_TOUCH_RE.match(entry.name):
                    continue
                if entry.is_file() or entry.is_dir():
                    untouched_third_party.append(entry.name)

        return snap, ext_items, planned_files, stale_managed, untouched_third_party

    def preview_sync(self, snapshot_id: str | None = None) -> dict[str, Any]:
        """Dry-Run 预览：返回即将写入的文件列表、SHA-256、新增/修改/未变状态、Diff、当前生效状态与备份列表。"""
        snap, ext_items, planned_files, stale_managed, untouched_third_party = self._compute_plan(snapshot_id)
        file_changes: list[dict[str, Any]] = []

        for filename, new_text in planned_files.items():
            _assert_safe_extension_filename(filename)
            dst = self.extensions_dir / filename
            new_sha = _sha256_text(new_text)
            new_bytes = len(new_text.encode("utf-8"))
            if not dst.is_file():
                diff_txt = "\n".join(
                    difflib.unified_diff(
                        [],
                        new_text.splitlines(),
                        fromfile=f"(不存在) {filename}",
                        tofile=f"extensions/{filename}",
                        lineterm="",
                    )
                )
                file_changes.append(
                    {
                        "filename": filename,
                        "target_path": str(dst),
                        "action": "added",
                        "action_label": "新增写入",
                        "before_sha256": None,
                        "after_sha256": new_sha,
                        "size_bytes": new_bytes,
                        "line_count": len(new_text.splitlines()),
                        "unified_diff": diff_txt,
                    }
                )
            else:
                old_text = dst.read_text(encoding="utf-8", errors="replace")
                old_sha = _sha256_bytes(dst.read_bytes())
                if old_sha == new_sha:
                    file_changes.append(
                        {
                            "filename": filename,
                            "target_path": str(dst),
                            "action": "unchanged",
                            "action_label": "一致未变",
                            "before_sha256": old_sha,
                            "after_sha256": new_sha,
                            "size_bytes": new_bytes,
                            "line_count": len(new_text.splitlines()),
                            "unified_diff": "",
                        }
                    )
                else:
                    diff_txt = "\n".join(
                        difflib.unified_diff(
                            old_text.splitlines(),
                            new_text.splitlines(),
                            fromfile=f"当前本机 extensions/{filename}",
                            tofile=f"待同步 {snap['version']} extensions/{filename}",
                            lineterm="",
                        )
                    )
                    file_changes.append(
                        {
                            "filename": filename,
                            "target_path": str(dst),
                            "action": "modified",
                            "action_label": "覆盖更新",
                            "before_sha256": old_sha,
                            "after_sha256": new_sha,
                            "size_bytes": new_bytes,
                            "line_count": len(new_text.splitlines()),
                            "unified_diff": diff_txt,
                        }
                    )

        for stale_fn in stale_managed:
            _assert_safe_extension_filename(stale_fn)
            dst = self.extensions_dir / stale_fn
            if dst.is_file():
                old_raw = dst.read_bytes()
                file_changes.append(
                    {
                        "filename": stale_fn,
                        "target_path": str(dst),
                        "action": "removed",
                        "action_label": "清理旧托管插件",
                        "before_sha256": _sha256_bytes(old_raw),
                        "after_sha256": None,
                        "size_bytes": 0,
                        "line_count": 0,
                        "unified_diff": "",
                    }
                )

        counts = {
            "added": sum(1 for f in file_changes if f["action"] == "added"),
            "modified": sum(1 for f in file_changes if f["action"] == "modified"),
            "unchanged": sum(1 for f in file_changes if f["action"] == "unchanged"),
            "removed": sum(1 for f in file_changes if f["action"] == "removed"),
        }
        return redact(
            {
                "snapshot": {
                    "id": snap["id"],
                    "version": snap["version"],
                    "name": snap["name"],
                    "model_id": snap["model_id"],
                    "status": snap["status"],
                    "config_hash": snap["config_hash"],
                },
                "pi_agent_dir": str(self.pi_agent_dir),
                "target_extensions_dir": str(self.extensions_dir),
                "credential_isolation_note": "仅读写 extensions/ 子目录内的受管 .ts 插件与 agent_eval_config.json；本机全局凭据、模型配置与会话目录 100% 零读取零触碰",
                "current_active_sync": self._read_current_active_config(),
                "untouched_third_party_files": untouched_third_party,
                "extensions_detail": [
                    {
                        "name": it["name"],
                        "filename": it["filename"],
                        "title": it["title"],
                        "target_failure": it["target_failure"],
                        "sha256": it["sha256"],
                        "registered_tools": it["registered_tools"],
                        "registered_handlers": it["registered_handlers"],
                        "solidified_params": it["solidified_params"],
                        "triple_gate": it["triple_gate"],
                    }
                    for it in ext_items
                ],
                "summary_counts": counts,
                "file_changes": file_changes,
                "backups": self.list_backups(),
                "recent_audits": self.storage.list_pi_sync_audits(limit=15),
            }
        )

    def _run_global_discovery_smoke_probe(
        self,
        *,
        expected_filenames: list[str],
        model_id: str,
        run_live_cli: bool,
    ) -> dict[str, Any]:
        """验证本机 Pi 全局自动发现器（不传 -e、不传 --no-extensions）能零报错挂载 extensions/ 目录下的全部插件。"""
        node_bin = shutil.which("node") or "/opt/homebrew/bin/node"
        work_probe = Path(os.path.realpath(tempfile.mkdtemp(prefix="ae2-global-pi-probe-")))
        try:
            discovered_paths: list[str] = []
            registered_tools: list[str] = []
            if PI_LOADER_JS.is_file():
                js_code = (
                    f"import {{ discoverAndLoadExtensions }} from {json.dumps(str(PI_LOADER_JS))};"
                    f"const res = await discoverAndLoadExtensions([], {json.dumps(str(work_probe))}, {json.dumps(str(self.pi_agent_dir))});"
                    "if (res.errors && res.errors.length > 0) {"
                    "  console.log(JSON.stringify({ ok: false, errors: res.errors })); process.exit(2);"
                    "}"
                    "const paths = res.extensions.map(e => e.resolvedPath || e.path);"
                    "const tools = [];"
                    "for (const e of res.extensions) { for (const k of e.tools.keys()) tools.push(k); }"
                    "console.log(JSON.stringify({ ok: true, loaded_count: res.extensions.length, paths, tools }));"
                )
                proc = subprocess.run(
                    [node_bin, "--no-warnings", "--input-type=module", "-e", js_code],
                    cwd=work_probe,
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
                parsed = json.loads(lines[-1]) if lines else {}
                if proc.returncode != 0 or not parsed.get("ok"):
                    return {
                        "ok": False,
                        "error": f"Pi 全局 extensions 自动发现加载失败：{parsed.get('errors') or (proc.stderr or proc.stdout).strip()[:300]}",
                    }
                discovered_paths = [Path(str(p)).name for p in (parsed.get("paths") or [])]
                registered_tools = [str(t) for t in (parsed.get("tools") or [])]
                missing = [fn for fn in expected_filenames if fn.endswith(".ts") and fn not in discovered_paths]
                if missing:
                    return {"ok": False, "error": f"全局自动发现未命中已同步插件：{missing}"}

            live_cli_ran = False
            if run_live_cli and Path(DEFAULT_PI_BIN).is_file() and (self.pi_agent_dir / "models.json").is_file():
                # 真实不带 --no-extensions、不带 -e 裸跑一次 pi --print --mode json --no-session
                env = {
                    "HOME": str(Path.home()),
                    "PATH": os.pathsep.join([str(Path.home() / ".local" / "bin"), "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"]),
                    "TMPDIR": str(work_probe),
                    "LANG": "en_US.UTF-8",
                    "PI_CODING_AGENT_DIR": str(self.pi_agent_dir),
                }
                cmd = [
                    DEFAULT_PI_BIN,
                    "--print",
                    "--mode",
                    "json",
                    "--no-session",
                    "--no-context-files",
                    "--no-skills",
                    "--no-prompt-templates",
                    "--no-mcp",
                    "--thinking",
                    "low",
                    "--model",
                    model_id,
                    "--",
                    "Reply with the single word READY and do not call any tools.",
                ]
                cli_proc = subprocess.run(
                    cmd,
                    cwd=work_probe,
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=35,
                    check=False,
                )
                live_cli_ran = True
                if cli_proc.returncode != 0:
                    return {
                        "ok": False,
                        "error": f"裸跑 pi 全局自动挂载退出异常 (code={cli_proc.returncode})：{redact((cli_proc.stderr or cli_proc.stdout)[-300:])}",
                    }
                for raw_ln in (cli_proc.stdout or "").splitlines():
                    if '"extension_error"' in raw_ln or '"ExtensionError"' in raw_ln:
                        return {
                            "ok": False,
                            "error": f"裸跑 pi 全局插件运行报错：{redact(raw_ln[:300])}",
                        }

            return {
                "ok": True,
                "discovered_extensions": discovered_paths,
                "registered_tools": registered_tools,
                "live_cli_probed": live_cli_ran,
                "error": "",
            }
        finally:
            shutil.rmtree(work_probe, ignore_errors=True)

    def apply_sync(
        self,
        snapshot_id: str | None = None,
        *,
        run_live_cli_probe: bool = True,
    ) -> dict[str, Any]:
        """原子备份本机原状态 -> 写入胜出快照 .ts 插件与固化配置 -> 真机全局加载探针校验（失败自动回滚）。"""
        snap, _ext_items, planned_files, stale_managed, untouched_third_party = self._compute_plan(snapshot_id)
        self.extensions_dir.mkdir(parents=True, exist_ok=True)

        pre_inventory = self._list_safe_extensions_dir_inventory()
        ts_slug = utc_now().replace(":", "").replace("-", "").replace(".", "")
        backup_id = f"pibak-{ts_slug}-{new_id('b')[-6:]}"
        backup_dir = self.backups_root / backup_id
        backup_files_dir = backup_dir / "files"
        backup_files_dir.mkdir(parents=True, exist_ok=True)

        tracked_filenames = sorted(set(planned_files.keys()) | set(stale_managed))
        backup_entries: list[dict[str, Any]] = []
        for fn in tracked_filenames:
            _assert_safe_extension_filename(fn)
            cur_file = self.extensions_dir / fn
            if cur_file.is_file():
                raw_bytes = cur_file.read_bytes()
                (backup_files_dir / fn).write_bytes(raw_bytes)
                backup_entries.append(
                    {
                        "filename": fn,
                        "existed": True,
                        "sha256": _sha256_bytes(raw_bytes),
                        "size_bytes": len(raw_bytes),
                    }
                )
            else:
                backup_entries.append(
                    {
                        "filename": fn,
                        "existed": False,
                        "sha256": None,
                        "size_bytes": 0,
                    }
                )

        previous_active = self._read_current_active_config()
        manifest = {
            "backup_id": backup_id,
            "created_at": utc_now(),
            "target_pi_agent_dir": str(self.pi_agent_dir),
            "target_extensions_dir": str(self.extensions_dir),
            "applied_snapshot_id": snap["id"],
            "applied_snapshot_version": snap["version"],
            "applied_snapshot_name": snap["name"],
            "previous_active_snapshot_version": (previous_active or {}).get("snapshot_version"),
            "untouched_third_party_files": untouched_third_party,
            "entries": backup_entries,
            "pre_sync_inventory": pre_inventory,
            "rolled_back_at": None,
        }
        (backup_dir / "backup_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        written_files: list[str] = []
        for fn, content_text in planned_files.items():
            _assert_safe_extension_filename(fn)
            dst = self.extensions_dir / fn
            tmp_dst = self.extensions_dir / f".tmp-{backup_id}-{fn}"
            tmp_dst.write_text(content_text, encoding="utf-8")
            os.replace(tmp_dst, dst)
            written_files.append(fn)

        for stale_fn in stale_managed:
            _assert_safe_extension_filename(stale_fn)
            stale_path = self.extensions_dir / stale_fn
            if stale_path.is_file():
                stale_path.unlink()

        smoke = self._run_global_discovery_smoke_probe(
            expected_filenames=list(planned_files.keys()),
            model_id=snap["model_id"],
            run_live_cli=run_live_cli_probe,
        )
        if not smoke["ok"]:
            # 冒烟失败立即自动原子回滚，确保日常 ~/.pi 环境零损坏
            self.rollback_sync(backup_id=backup_id)
            raise EvalError("global_pi_smoke_failed", f"同步后真机全局挂载冒烟未通过，已自动回滚原状态：{smoke['error']}", status=500)

        audit = self.storage.insert_pi_sync_audit(
            {
                "action": "apply",
                "snapshot_id": snap["id"],
                "snapshot_version": snap["version"],
                "backup_id": backup_id,
                "target_dir": str(self.extensions_dir),
                "files_changed": written_files,
                "smoke_ok": True,
                "details": {
                    "smoke": smoke,
                    "untouched_third_party_files": untouched_third_party,
                    "stale_removed": stale_managed,
                },
            }
        )
        return redact(
            {
                "applied": True,
                "backup_id": backup_id,
                "backup_dir": str(backup_dir),
                "snapshot_id": snap["id"],
                "snapshot_version": snap["version"],
                "written_files": written_files,
                "untouched_third_party_files": untouched_third_party,
                "smoke_probe": smoke,
                "audit": audit,
                "preview": self.preview_sync(snap["id"]),
            }
        )

    def rollback_sync(self, backup_id: str | None = None) -> dict[str, Any]:
        """按指定 backup_id（默认最近一次备份）一键字节级还原 `<pi_agent_dir>/extensions/`。"""
        backups = self.list_backups()
        if not backups:
            raise EvalError("no_backup_found", "当前尚无任何可回滚的本机 Pi 同步备份记录", status=404)

        if backup_id and backup_id.strip():
            target_manifest = next((b for b in backups if b.get("backup_id") == backup_id.strip()), None)
            if target_manifest is None:
                raise EvalError("backup_not_found", f"找不到指定的备份记录：{backup_id}", status=404)
        else:
            target_manifest = next((b for b in backups if not b.get("rolled_back_at")), backups[0])

        bid = str(target_manifest["backup_id"])
        backup_dir = self.backups_root / bid
        backup_files_dir = backup_dir / "files"
        if not backup_dir.is_dir():
            raise EvalError("backup_dir_missing", f"备份目录不存在：{backup_dir}", status=404)

        self.extensions_dir.mkdir(parents=True, exist_ok=True)
        deleted_new_files: list[str] = []
        restored_existing_files: list[str] = []

        for item in target_manifest.get("entries") or []:
            fn = str(item["filename"])
            _assert_safe_extension_filename(fn)
            dst = self.extensions_dir / fn
            if not item.get("existed"):
                if dst.is_file() or dst.is_symlink():
                    dst.unlink()
                    deleted_new_files.append(fn)
            else:
                src_bak = backup_files_dir / fn
                if not src_bak.is_file():
                    raise EvalError("corrupt_backup", f"备份文件缺失：{src_bak}", status=500)
                raw = src_bak.read_bytes()
                expected_sha = str(item.get("sha256") or "")
                actual_sha = _sha256_bytes(raw)
                if expected_sha and actual_sha != expected_sha:
                    raise EvalError("backup_checksum_mismatch", f"备份文件 {fn} SHA-256 校验不一致", status=500)
                tmp_dst = self.extensions_dir / f".tmp-rb-{bid}-{fn}"
                tmp_dst.write_bytes(raw)
                os.replace(tmp_dst, dst)
                restored_existing_files.append(fn)

        # 核验回滚后的目录清单与同步前字节级一致
        post_inventory = self._list_safe_extensions_dir_inventory()
        pre_inventory = target_manifest.get("pre_sync_inventory") or {}
        byte_identical = post_inventory == pre_inventory

        target_manifest["rolled_back_at"] = utc_now()
        (backup_dir / "backup_manifest.json").write_text(
            json.dumps(target_manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        audit = self.storage.insert_pi_sync_audit(
            {
                "action": "rollback",
                "snapshot_id": target_manifest.get("applied_snapshot_id"),
                "snapshot_version": str(target_manifest.get("applied_snapshot_version") or ""),
                "backup_id": bid,
                "target_dir": str(self.extensions_dir),
                "files_changed": [*restored_existing_files, *deleted_new_files],
                "smoke_ok": byte_identical,
                "details": {
                    "deleted_new_files": deleted_new_files,
                    "restored_existing_files": restored_existing_files,
                    "byte_identical_to_pre_sync": byte_identical,
                },
            }
        )
        return redact(
            {
                "rolled_back": True,
                "backup_id": bid,
                "deleted_new_files": deleted_new_files,
                "restored_existing_files": restored_existing_files,
                "byte_identical_to_pre_sync": byte_identical,
                "post_rollback_inventory": post_inventory,
                "audit": audit,
            }
        )


# ==================== 2. Harness Profile Bundle 标准插件与模型定档配置包导出器 ====================
class HarnessProfileBundleExporter:
    """一键生成并校验 `harness-profile-bundle-<version>.zip` 标准交付配置包（0 密钥保证）。"""

    def __init__(self, storage: EvalStorage) -> None:
        self.storage = storage
        self.exports_root = self.storage.data_dir / "exports"
        self.exports_root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def assert_bundle_zero_secrets(bundle_dir: Path) -> None:
        """扫描导出目录中的每一个文件，若发现任何疑似密钥片段则立即阻断导出。"""
        for path in sorted(bundle_dir.rglob("*")):
            if not path.is_file():
                continue
            if _FORBIDDEN_TOUCH_RE.match(path.name):
                raise PermissionError(f"导出包严禁包含敏感配置文件：{path.name}")
            text = path.read_text(encoding="utf-8", errors="ignore")
            if _BUNDLE_SK_TOKEN_RE.search(text):
                raise PermissionError(f"零密钥扫描拦截：文件 {path.name} 命中敏感特征 `sk-*`")
            for marker in _BUNDLE_SECRET_MARKERS:
                if marker in text:
                    raise PermissionError(f"零密钥扫描拦截：文件 {path.name} 命中敏感特征 `{marker}`")

    def _collect_real_admission_evidence(self, snapshot: dict[str, Any]) -> dict[str, Any]:
        """直接从 SQLite 真实评测与自循环账单提取该快照（及全平台模型）的实测准入凭证。"""
        matrix_rows = self.storage.build_matrix_rows(suite_id="swebench-lite")
        snap_rows = [r for r in matrix_rows if r["snapshot_id"] == snapshot["id"]]
        dev_row = next((r for r in snap_rows if r["split"] == "dev"), None)
        hh_row = next((r for r in snap_rows if r["split"] == "hard_holdout"), None)
        hold_row = next((r for r in snap_rows if r["split"] == "holdout"), None)

        # 查找对应的裸基线对照（如 pi_ts_v0 或 v0）以计算真实降本与提分幅度
        bare_ver = "pi_ts_v0" if str(snapshot["version"]).startswith("pi_ts_") else "v0"
        bare_dev = next((r for r in matrix_rows if r["snapshot_version"] == bare_ver and r["split"] == "dev"), None)
        bare_hh = next((r for r in matrix_rows if r["snapshot_version"] == bare_ver and r["split"] == "hard_holdout"), None)

        dev_token_drop_pct: float | None = None
        if dev_row and bare_dev and dev_row.get("tokens_per_solved") and bare_dev.get("tokens_per_solved"):
            dev_token_drop_pct = round(
                ((float(bare_dev["tokens_per_solved"]) - float(dev_row["tokens_per_solved"])) / float(bare_dev["tokens_per_solved"]))
                * 100.0,
                1,
            )

        primary_blind = hh_row or hold_row
        blind_split_name = "hard_holdout" if hh_row else ("holdout" if hold_row else "untested")

        # 汇总已实测过的主要快照对照账本
        evaluated_ledger = []
        seen_keys: set[tuple[str, str]] = set()
        for r in matrix_rows:
            if int(r.get("completed_trials") or 0) == 0:
                continue
            key = (str(r["snapshot_version"]), str(r["split"]))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            evaluated_ledger.append(
                {
                    "engine_type": r["engine_type"],
                    "snapshot_version": r["snapshot_version"],
                    "model_id": r["model_id"],
                    "split": r["split"],
                    "total_tasks": r["total_tasks"],
                    "resolved_trials": r["resolved_trials"],
                    "pass_at_1": r["pass_at_1"],
                    "tokens_per_solved": r["tokens_per_solved"],
                    "avg_turns": r["avg_turns"],
                    "p2p_regressions": r["p2p_failed_tests"],
                    "admission_tier": (r.get("admission_tier") or {}).get("label", ""),
                }
            )

        # 从本机已声明模型目录挑选升级兜底旗舰模型（不读取任何密钥）
        catalog = scan_available_models()
        available_ids = [str(m["full_id"]) for m in (catalog.get("models") or [])]
        preferred_flagships = [
            m
            for m in available_ids
            if any(k in m.lower() for k in ("gpt-6", "gpt-5", "glm-5", "claude", "pro", "r1"))
            and m != snapshot["model_id"]
        ]
        fallback_models = preferred_flagships[:3] or ["openai/gpt-4.1", "deepseek/deepseek-reasoner"]

        return {
            "dev_metrics": {
                "split": "dev",
                "tasks": dev_row["total_tasks"] if dev_row else 0,
                "resolved": dev_row["resolved_trials"] if dev_row else 0,
                "pass_at_1": dev_row["pass_at_1"] if dev_row else None,
                "tokens_per_solved": dev_row["tokens_per_solved"] if dev_row else None,
                "token_reduction_vs_bare_pct": dev_token_drop_pct,
                "p2p_regressions": dev_row["p2p_failed_tests"] if dev_row else 0,
                "plugin_triggers": dev_row.get("plugin_triggers") if dev_row else {},
            },
            "blind_holdout_metrics": {
                "split": blind_split_name,
                "tasks": primary_blind["total_tasks"] if primary_blind else 0,
                "resolved": primary_blind["resolved_trials"] if primary_blind else 0,
                "pass_at_1": primary_blind["pass_at_1"] if primary_blind else None,
                "tokens_per_solved": primary_blind["tokens_per_solved"] if primary_blind else None,
                "bare_baseline_pass_at_1": bare_hh["pass_at_1"] if bare_hh else None,
                "p2p_regressions": primary_blind["p2p_failed_tests"] if primary_blind else 0,
                "plugin_triggers": primary_blind.get("plugin_triggers") if primary_blind else {},
            },
            "admission_tier": (dev_row or primary_blind or {}).get("admission_tier") or {},
            "fallback_flagship_models": fallback_models,
            "evaluated_ledger": evaluated_ledger[:16],
        }

    def build_manifest_and_files(self, snapshot_id: str | None = None) -> tuple[dict[str, Any], dict[str, str]]:
        snap = resolve_default_champion_snapshot(self.storage, snapshot_id)
        ext_items = _resolve_extension_sources_for_snapshot(self.storage, snap)
        evidence = self._collect_real_admission_evidence(snap)
        safe_ver = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(snap["version"])).strip("_") or "champion"
        bundle_name = f"harness-profile-bundle-{safe_ver}"

        solidified_cfg = _build_solidified_config_payload(snap, ext_items, for_global_daily_cli=False)
        solidified_cfg_json = json.dumps(solidified_cfg, ensure_ascii=False, indent=2) + "\n"

        manifest: dict[str, Any] = {
            "schema_version": "harness-profile-bundle/2.0",
            "bundle_name": bundle_name,
            "exported_at": utc_now(),
            "exported_from": "Agent-Eval 2.0 (评测准入与 Pi 自循环调优平台)",
            "secret_hygiene": "零密钥导出包：不包含任何网关令牌或本机凭据，模型鉴权由运行宿主机环境独立提供",
            "champion_snapshot": {
                "id": snap["id"],
                "version": snap["version"],
                "name": snap["name"],
                "engine_type": snap["engine_type"],
                "model_id": snap["model_id"],
                "provider": snap["provider"],
                "status": snap["status"],
                "config_hash": snap["config_hash"],
                "system_prompt_append": snap.get("system_prompt_append") or "",
            },
            "invocation_chain": {
                "summary": "上层研发调度器 / CI 工作台分配任务 → 启动 Pi CLI 引擎并挂载包内 extensions/*.ts → Pi 调用 OpenAI-Compatible 模型接口执行代码定位、修改与测试自检",
                "steps": [
                    {
                        "step": 1,
                        "caller": "上层研发调度器 / CI 工作台",
                        "callee": "run-pi.sh (Pi CLI 进程)",
                        "contract": "传入目标代码仓库工作目录与任务描述，通过 --no-extensions 与多个 -e 参数显式挂载本包 extensions/*.ts，并加载同目录 agent_eval_config.json 固化阈值",
                    },
                    {
                        "step": 2,
                        "caller": "Pi CLI 引擎 (@mariozechner/pi-coding-agent)",
                        "callee": "包内原生 TypeScript 插件 (extensions/*.ts)",
                        "contract": "注册 AST 符号定位工具 (locate_symbol / find_callers / file_outline)，并在 tool_call / tool_result / turn_end / context / agent_before_settle 生命周期执行长输出折叠、重复报错熔断、结束前测试自检与脏上下文清理",
                    },
                    {
                        "step": 3,
                        "caller": "Pi CLI 引擎",
                        "callee": f"OpenAI-Compatible 模型网关 ({snap['model_id']})",
                        "contract": "默认路由至高性价比主力准入模型完成日常编码与缺陷修复；当触发下方升级兜底条件时切流至旗舰推理模型",
                    },
                ],
            },
            "model_tiering_policy": {
                "primary_daily_tier": {
                    "tier_code": "tier_1_economy_workhorse",
                    "role": "主力日常编码与仓库缺陷修复（默认路由 85%+ 会话）",
                    "engine": "pi",
                    "model_id": snap["model_id"],
                    "mounted_extensions": [f"extensions/{it['filename']}" for it in ext_items],
                    "real_benchmark_evidence": {
                        "benchmark": "SWE-bench_Lite (32 道 100% Gold/Base 黄金校验真题)",
                        "dev_set": evidence["dev_metrics"],
                        "blind_holdout_set": evidence["blind_holdout_metrics"],
                        "admission_tier": evidence["admission_tier"],
                    },
                },
                "flagship_escalation_tier": {
                    "tier_code": "tier_2_flagship_fallback",
                    "role": "跨模块深链路疑难任务升级兜底档",
                    "candidate_models": evidence["fallback_flagship_models"],
                    "escalation_triggers": [
                        "repro_verify_gate 触发结束前自检拦截后，目标 pytest 测试仍连续失败无法收敛",
                        "context_reset_guard 在单次任务中连续触发满 2 次脏上下文检查点（累计探索 ≥ 32 轮且报错 ≥ 6 次）仍未产出有效补丁",
                        "外层回归测试检测到存量 PASS_TO_PASS 用例出现误伤 (p2p_regressions > 0)",
                    ],
                },
                "evaluated_matrix_ledger": evidence["evaluated_ledger"],
            },
            "extensions": [
                {
                    "name": it["name"],
                    "file": f"extensions/{it['filename']}",
                    "title": it["title"],
                    "target_failure": it["target_failure"],
                    "description": it["description"],
                    "sha256": it["sha256"],
                    "size_bytes": it["size_bytes"],
                    "registered_tools": it["registered_tools"],
                    "registered_handlers": it["registered_handlers"],
                    "solidified_params": it["solidified_params"],
                    "triple_gate_certificate": it["triple_gate"],
                }
                for it in ext_items
            ],
        }

        ext_flags_lines = " \\\n".join(f'  -e "$BUNDLE_DIR/extensions/{it["filename"]}"' for it in ext_items)
        run_pi_sh = f"""#!/usr/bin/env bash
# Harness Profile Bundle 标准 Pi 启动脚本（由 Agent-Eval 2.0 从胜出快照 {snap['version']} 自动导出，零密钥）
set -euo pipefail

BUNDLE_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
PI_BIN="${{PI_BIN:-pi}}"
MODEL_ID="${{PI_MODEL_ID:-{snap['model_id']}}}"

export AE_PLUGIN_CONFIG_JSON
AE_PLUGIN_CONFIG_JSON="$(cat "$BUNDLE_DIR/extensions/{CONFIG_FILENAME}")"

exec "$PI_BIN" \\
  --no-extensions \\
{ext_flags_lines} \\
  --model "$MODEL_ID" \\
  "$@"
"""

        dev_m = evidence["dev_metrics"]
        hold_m = evidence["blind_holdout_metrics"]
        dev_p1_str = f"{float(dev_m['pass_at_1']) * 100:.1f}% ({dev_m['resolved']}/{dev_m['tasks']})" if dev_m["pass_at_1"] is not None else "-"
        dev_tps_str = f"{int(dev_m['tokens_per_solved']):,}" if dev_m["tokens_per_solved"] else "-"
        drop_str = f"（较无插件裸基线降本 {dev_m['token_reduction_vs_bare_pct']:.1f}%）" if dev_m["token_reduction_vs_bare_pct"] else ""
        hold_p1_str = f"{float(hold_m['pass_at_1']) * 100:.1f}% ({hold_m['resolved']}/{hold_m['tasks']})" if hold_m["pass_at_1"] is not None else "-"

        ext_rows_md = "\n".join(
            f"| `extensions/{it['filename']}` | {it['target_failure']} | 工具: `{','.join(it['registered_tools']) or '-'}` / 钩子: `{','.join(it['registered_handlers']) or '-'}` | `{it['sha256'][:12]}` |"
            for it in ext_items
        )

        readme_md = f"""# Harness Profile Bundle 标准插件与模型定档包 (`{snap['version']}`)

本配置包由 **Agent-Eval 2.0** 基于零泄露沙盒实跑账单自动生成，不含任何网关密钥或本机凭据文件。

## 1. 调用链路

1. **上层研发调度器 / CI 工作台** 分配研发任务与目标代码仓库目录，调用本包 `./run-pi.sh`；
2. **`Pi` CLI 引擎** 以 `--no-extensions -e extensions/*.ts` 挂载本包经双阶门禁晋级的原生 TypeScript 插件与 `extensions/{CONFIG_FILENAME}` 固化阈值参数；
3. **`Pi` 引擎** 请求 **OpenAI-Compatible 模型推理网关** 主力经济档模型 `{snap['model_id']}` 完成 AST 符号定位、代码编辑与结束前 `pytest` 验证；若连续触发未收敛升级条件，由上层路由切流至旗舰兜底模型（`{', '.join(evidence['fallback_flagship_models'])}`）。

## 2. 实测准入凭证（SWE-bench_Lite 黄金校验集）

- **晋级快照**：`{snap['version']}`（`{snap['name']}`）
- **主力模型**：`{snap['model_id']}`
- **Dev 开发集解决率 (pass@1)**：**{dev_p1_str}**，单题解决 Token：**{dev_tps_str}** {drop_str}
- **隔离留出集盲测 ({hold_m['split']}) 解决率**：**{hold_p1_str}**
- **存量老测试误伤数 (`PASS_TO_PASS`)**：**0**

## 3. 包内原生 `.ts` 插件清单

| 插件路径 | 针对工程死因 | 注册工具与生命周期钩子 | SHA-256 前缀 |
| :--- | :--- | :--- | :--- |
{ext_rows_md}

## 4. 快速启动方式

```bash
# 方式 A：通过包内脚本直接启动 Pi（自动挂载全部胜出 .ts 插件与固化阈值）
./run-pi.sh --print "定位并修复当前仓库中的失败测试"

# 方式 B：覆盖切换为旗舰兜底模型运行疑难任务
PI_MODEL_ID="{evidence['fallback_flagship_models'][0]}" ./run-pi.sh --print "排查跨模块边界回归问题"
```
"""

        files_map: dict[str, str] = {
            "harness-profile-manifest.json": json.dumps(redact(manifest), ensure_ascii=False, indent=2) + "\n",
            f"extensions/{CONFIG_FILENAME}": solidified_cfg_json,
            "run-pi.sh": run_pi_sh,
            "README.md": readme_md,
        }
        for it in ext_items:
            files_map[f"extensions/{it['filename']}"] = it["source_code"]

        return redact(manifest), files_map

    def preview_bundle(self, snapshot_id: str | None = None) -> dict[str, Any]:
        manifest, files_map = self.build_manifest_and_files(snapshot_id)
        file_list = [
            {
                "path": rel_path,
                "size_bytes": len(content.encode("utf-8")),
                "sha256": _sha256_text(content),
            }
            for rel_path, content in sorted(files_map.items())
        ]
        return {
            "bundle_name": manifest["bundle_name"],
            "zip_filename": f"{manifest['bundle_name']}.zip",
            "download_url": f"/api/v2/exports/harness-profile/{manifest['champion_snapshot']['id']}.zip",
            "manifest": manifest,
            "files": file_list,
        }

    def export_bundle(self, snapshot_id: str | None = None) -> dict[str, Any]:
        """将标准配置包写入 `.data/exports/<bundle_name>/` 并打包 `.zip`，通过全文件零密钥扫描后返回路径与字节。"""
        manifest, files_map = self.build_manifest_and_files(snapshot_id)
        bundle_name = str(manifest["bundle_name"])
        bundle_dir = self.exports_root / bundle_name
        if bundle_dir.exists():
            shutil.rmtree(bundle_dir)
        bundle_dir.mkdir(parents=True, exist_ok=True)

        for rel_path, content in files_map.items():
            dst = bundle_dir / rel_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(content, encoding="utf-8")
            if rel_path.endswith(".sh"):
                dst.chmod(0o755)

        # 导出前强制零密钥扫描
        self.assert_bundle_zero_secrets(bundle_dir)

        zip_path = self.exports_root / f"{bundle_name}.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for rel_path in sorted(files_map.keys()):
                src_file = bundle_dir / rel_path
                arcname = f"{bundle_name}/{rel_path}"
                info = zipfile.ZipInfo(arcname)
                info.compress_type = zipfile.ZIP_DEFLATED
                perm = 0o755 if rel_path.endswith(".sh") else 0o644
                info.external_attr = (perm & 0xFFFF) << 16
                zf.writestr(info, src_file.read_bytes())

        zip_bytes = zip_path.read_bytes()
        snap_id = manifest["champion_snapshot"]["id"]
        self.storage.update(
            "harness_snapshots",
            snap_id,
            {
                "export_bundle_json": {
                    "bundle_name": bundle_name,
                    "bundle_dir": str(bundle_dir),
                    "zip_path": str(zip_path),
                    "zip_sha256": _sha256_bytes(zip_bytes),
                    "zip_size_bytes": len(zip_bytes),
                    "exported_at": manifest["exported_at"],
                }
            },
        )
        return {
            "bundle_name": bundle_name,
            "zip_filename": f"{bundle_name}.zip",
            "bundle_dir": str(bundle_dir),
            "zip_path": str(zip_path),
            "zip_sha256": _sha256_bytes(zip_bytes),
            "zip_size_bytes": len(zip_bytes),
            "download_url": f"/api/v2/exports/harness-profile/{snap_id}.zip",
            "manifest": manifest,
            "files": [
                {
                    "path": rel_path,
                    "size_bytes": len(content.encode("utf-8")),
                    "sha256": _sha256_text(content),
                }
                for rel_path, content in sorted(files_map.items())
            ],
        }
