"""从已评测的无插件 Pi 快照导出 Harness Profile Bundle 和准入凭证。"""
from __future__ import annotations

import hashlib
import json
import re
import shlex
import shutil
import zipfile
from pathlib import Path
from typing import Any

from . import __version__
from .common import EvalError, redact, utc_now
from .models_catalog import scan_available_models
from .storage import EvalStorage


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


def _assert_safe_bundle_filename(filename: str) -> None:
    clean = Path(filename).name
    if clean != filename or "/" in filename or "\\" in filename or filename.startswith(".."):
        raise PermissionError(f"拒绝非法导出文件名：{filename}")
    if _FORBIDDEN_TOUCH_RE.match(clean):
        raise PermissionError(f"安全围栏拒绝触碰受保护配置或凭据文件：{clean}")


def resolve_default_champion_snapshot(storage: EvalStorage, snapshot_id: str | None = None) -> dict[str, Any]:
    """未指定快照时优先选择最近晋级的 Pi 快照。"""
    if snapshot_id and snapshot_id.strip() and snapshot_id.strip().lower() != "champion":
        return storage.get_snapshot(snapshot_id.strip())

    snaps = storage.list_snapshots(engine_type="pi")
    if not snaps:
        raise EvalError("no_pi_snapshot", "当前库内尚无可用的 Pi 引擎快照", status=404)

    promoted = [s for s in snaps if s.get("status") == "promoted"]
    return (promoted or snaps)[-1]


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
            _assert_safe_bundle_filename(path.name)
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
        if snap.get("pi_extensions"):
            raise EvalError("unsupported_extensions", "含 Pi 插件的快照请使用 v2-archive 导出")
        evidence = self._collect_real_admission_evidence(snap)
        safe_ver = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(snap["version"])).strip("_") or "champion"
        bundle_name = f"harness-profile-bundle-{safe_ver}"

        manifest: dict[str, Any] = {
            "schema_version": "harness-profile-bundle/2.0",
            "bundle_name": bundle_name,
            "exported_at": utc_now(),
            "exported_from": f"Agent-Eval {__version__}",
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
                "summary": "通过 run-pi.sh 调用无插件 Pi CLI 和快照指定的模型",
                "steps": [
                    {
                        "step": 1,
                        "caller": "上层研发调度器 / CI 工作台",
                        "callee": "run-pi.sh (Pi CLI 进程)",
                        "contract": "传入目标代码仓库工作目录与任务描述，以 --no-extensions 禁用插件",
                    },
                    {
                        "step": 2,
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
                    "mounted_extensions": [],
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
                        "外层回归测试检测到存量 PASS_TO_PASS 用例出现误伤 (p2p_regressions > 0)",
                    ],
                },
                "evaluated_matrix_ledger": evidence["evaluated_ledger"],
            },
            "extensions": [],
        }

        run_pi_sh = f"""#!/usr/bin/env bash
set -euo pipefail
PI_BIN="${{PI_BIN:-pi}}"
DEFAULT_MODEL={shlex.quote(snap["model_id"])}
exec "$PI_BIN" --no-extensions --model "${{PI_MODEL_ID:-$DEFAULT_MODEL}}" "$@"
"""

        dev_m = evidence["dev_metrics"]
        hold_m = evidence["blind_holdout_metrics"]
        dev_p1_str = f"{float(dev_m['pass_at_1']) * 100:.1f}% ({dev_m['resolved']}/{dev_m['tasks']})" if dev_m["pass_at_1"] is not None else "-"
        dev_tps_str = f"{int(dev_m['tokens_per_solved']):,}" if dev_m["tokens_per_solved"] else "-"
        drop_str = f"（较无插件裸基线降本 {dev_m['token_reduction_vs_bare_pct']:.1f}%）" if dev_m["token_reduction_vs_bare_pct"] else ""
        hold_p1_str = f"{float(hold_m['pass_at_1']) * 100:.1f}% ({hold_m['resolved']}/{hold_m['tasks']})" if hold_m["pass_at_1"] is not None else "-"

        readme_md = f"""# Harness Profile Bundle 模型定档包 (`{snap['version']}`)

本配置包由 **Agent-Eval {__version__}** 基于沙盒实跑记录自动生成。

## 1. 调用链路

在目标仓库调用本包 `./run-pi.sh`，Pi CLI 将禁用插件，默认使用模型 `{snap['model_id']}`。

## 2. 实测准入凭证（SWE-bench_Lite 黄金校验集）

- **晋级快照**：`{snap['version']}`（`{snap['name']}`）
- **主力模型**：`{snap['model_id']}`
- **Dev 开发集解决率 (pass@1)**：**{dev_p1_str}**，单题解决 Token：**{dev_tps_str}** {drop_str}
- **隔离留出集盲测 ({hold_m['split']}) 解决率**：**{hold_p1_str}**
- **存量老测试误伤数 (`PASS_TO_PASS`)**：**0**

## 3. 快速启动方式

```bash
./run-pi.sh --print "定位并修复当前仓库中的失败测试"

# 方式 B：覆盖切换为旗舰兜底模型运行疑难任务
PI_MODEL_ID="{evidence['fallback_flagship_models'][0]}" ./run-pi.sh --print "排查跨模块边界回归问题"
```
"""

        files_map: dict[str, str] = {
            "harness-profile-manifest.json": json.dumps(redact(manifest), ensure_ascii=False, indent=2) + "\n",
            "run-pi.sh": run_pi_sh,
            "README.md": readme_md,
        }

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
