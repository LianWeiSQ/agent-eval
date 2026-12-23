"""Agent-Eval 2.0 M3 单元测试与 HTTP 接口集成测试：
1. PiLocalSyncManager：干跑预览、原子备份、全局无环境变量固化阈值自动加载、字节级回滚与 auth.json 零触碰验证；
2. HarnessProfileBundleExporter：.zip 配置包结构、harness-profile-manifest.json 契约、可执行权限与全文件零密钥扫描拦截；
3. 自包含裸仓库与零外部用户路径依赖校验（含 macOS sandbox-exec 内核级隔离判分实测）；
4. M3 新增 HTTP REST API 完整闭环测试。
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import threading
import unittest
import urllib.request
import zipfile
from pathlib import Path

from agent_eval.api import ApiV2Handler, EvaluationHTTPServer
from agent_eval.benchmarks_ingestor import (
    DEFAULT_SELF_CONTAINED_REPOS_DIR,
    ensure_builtin_suites,
    has_local_bare_repo,
)
from agent_eval.eval_engine import AgentEvalPlatform
from agent_eval.evolver import PI_LOADER_JS, sync_builtin_extensions
from agent_eval.exporter import (
    CONFIG_FILENAME,
    HarnessProfileBundleExporter,
    PiLocalSyncManager,
    _assert_safe_extension_filename,
)
from agent_eval.storage import EvalStorage


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _seed_promoted_champion_snapshot(storage: EvalStorage) -> dict:
    """在隔离测试库中写入挂载四大 .ts 插件的晋级冠军快照 pi_ts_v5 及真实结构跑分记录。"""
    ensure_builtin_suites(storage)
    sync_builtin_extensions(storage, run_cli_probe=False)
    storage.upsert_task(
        {
            "id": "demo__repo-1",
            "suite_id": "swebench-lite",
            "split": "dev",
            "repo": "demo/repo",
            "title": "demo dev task",
            "base_commit": "abc1234",
            "problem_statement": "fix bug",
        }
    )
    storage.upsert_task(
        {
            "id": "demo__repo-2",
            "suite_id": "swebench-lite",
            "split": "hard_holdout",
            "repo": "demo/repo",
            "title": "demo hard holdout task",
            "base_commit": "def5678",
            "problem_statement": "fix deep bug",
        }
    )
    storage.upsert_target(
        {
            "id": "pi",
            "name": "Pi Coding Agent",
            "engine_type": "pi",
            "binary_path": "pi",
        }
    )
    bare = storage.upsert_snapshot(
        {
            "id": "snap-test-pi-ts-v0",
            "engine_type": "pi",
            "target_id": "pi",
            "name": "Pi · 无插件裸基线 (pi_ts_v0)",
            "version": "pi_ts_v0",
            "model_id": "openai-compatible/deepseek-v3",
            "provider": "openai-compatible",
            "pi_extensions": [],
            "status": "baseline",
        }
    )
    champ = storage.upsert_snapshot(
        {
            "id": "snap-test-pi-ts-v5",
            "parent_snapshot_id": bare["id"],
            "engine_type": "pi",
            "target_id": "pi",
            "name": "Pi · TS插件组合 (pi_ts_v5)",
            "version": "pi_ts_v5",
            "model_id": "openai-compatible/deepseek-v3",
            "provider": "openai-compatible",
            "pi_extensions": [
                "extensions/ast_navigator.ts",
                "extensions/output_loop_guard.ts",
                "extensions/repro_verify_gate.ts",
                "extensions/context_reset_guard.ts",
            ],
            "extra_config": {
                "plugin_params": {
                    "output_loop_guard": {"max_output_lines": 100, "repeat_fail_limit": 2},
                    "repro_verify_gate": {"max_gate_retries": 2, "require_non_empty_diff": True},
                }
            },
            "status": "promoted",
        }
    )

    for run_id, snap, split, tokens in (
        ("run-t-v0-dev", bare, "dev", 680_000),
        ("run-t-v5-dev", champ, "dev", 490_000),
        ("run-t-v5-hh", champ, "hard_holdout", 540_000),
    ):
        task_id = "demo__repo-1" if split == "dev" else "demo__repo-2"
        storage.upsert_eval_run(
            {
                "id": run_id,
                "name": run_id,
                "suite_id": "swebench-lite",
                "split_filter": split,
                "snapshot_ids": [snap["id"]],
                "task_ids": [task_id],
                "repetitions_k": 1,
                "max_concurrency": 1,
                "status": "completed",
                "progress_completed": 1,
                "progress_total": 1,
            }
        )
        storage.upsert_trial_result(
            {
                "id": f"trial-{run_id}",
                "eval_run_id": run_id,
                "suite_id": "swebench-lite",
                "task_id": task_id,
                "split": split,
                "engine_type": "pi",
                "snapshot_id": snap["id"],
                "snapshot_version": snap["version"],
                "model_id": snap["model_id"],
                "repetition_index": 1,
                "status": "completed",
                "resolved": True,
                "failure_class": None,
                "turns": 15,
                "tool_calls_count": 14,
                "total_tokens": tokens,
                "duration_s": 42.0,
                "f2p_pass": 1,
                "f2p_total": 1,
                "p2p_pass": 10,
                "p2p_total": 10,
                "p2p_regressions": 0,
                "verdict": {"plugin_triggers": {"output_loop_guard": 4, "repro_verify_gate": 1}},
            }
        )
    return champ


class AgentEvalM3ExportSyncTest(unittest.TestCase):
    def test_filename_guard_blocks_credentials_and_traversal(self) -> None:
        for forbidden in (
            "auth.json",
            "AUTH.JSON",
            "auth.bak.json",
            "models.json",
            "settings.json",
            ".env",
            ".credentials.json",
            "../auth.json",
            "sub/ext.ts",
        ):
            with self.assertRaises(PermissionError, msg=f"未拦截敏感路径: {forbidden}"):
                _assert_safe_extension_filename(forbidden)

    def test_pi_local_sync_preview_apply_solidified_autoload_and_byte_rollback(self) -> None:
        """在隔离模拟的 ~/.pi/agent 目录完整验证：预览 -> 备份应用 -> 无环境变量加载固化阈值 -> 一键字节级回滚 -> 零触碰 auth.json。"""
        with tempfile.TemporaryDirectory() as data_tmp, tempfile.TemporaryDirectory() as pi_tmp:
            storage = EvalStorage(Path(data_tmp))
            champ = _seed_promoted_champion_snapshot(storage)
            fake_pi_dir = Path(pi_tmp) / ".pi" / "agent"
            fake_ext_dir = fake_pi_dir / "extensions"
            fake_ext_dir.mkdir(parents=True, exist_ok=True)

            # 1. 放置金丝雀 auth.json、models.json、第三方插件与旧版同名插件
            auth_file = fake_pi_dir / "auth.json"
            canary_secret = "sk-CANARY-NEVER-TOUCH-9988"
            auth_file.write_text(json.dumps({"openai-compatible": {"apiKey": canary_secret}}), encoding="utf-8")
            auth_sha_before = _sha256(auth_file)
            auth_mtime_before = auth_file.stat().st_mtime_ns

            models_file = fake_pi_dir / "models.json"
            models_file.write_text(
                json.dumps({"providers": {"openai-compatible": {"apiKey": "sk-MODELS-CANARY-1122", "models": []}}}),
                encoding="utf-8",
            )
            models_sha_before = _sha256(models_file)

            third_party_plugin = fake_ext_dir / "custom-third-party.ts"
            third_party_plugin.write_text("export default function (pi: any) { /* user custom */ }\n", encoding="utf-8")
            third_party_sha_before = _sha256(third_party_plugin)

            legacy_ast = fake_ext_dir / "ast_navigator.ts"
            legacy_ast.write_text("export default function (pi: any) { /* old v0 ast */ }\n", encoding="utf-8")
            legacy_ast_sha_before = _sha256(legacy_ast)

            sync_mgr = PiLocalSyncManager(storage, pi_agent_dir=fake_pi_dir)

            # 2. 干跑预览校验
            preview = sync_mgr.preview_sync(champ["id"])
            preview_raw = json.dumps(preview, ensure_ascii=False)
            self.assertNotIn(canary_secret, preview_raw)
            self.assertNotIn("sk-", preview_raw)
            self.assertNotIn("auth.json", preview_raw)
            self.assertEqual(preview["untouched_third_party_files"], ["custom-third-party.ts"])
            self.assertEqual(preview["summary_counts"]["modified"], 1)  # ast_navigator.ts
            self.assertEqual(preview["summary_counts"]["added"], 4)  # 其余 3 个 .ts + agent_eval_config.json

            # 3. 执行原子备份与同步（模拟目录无真实鉴权，关闭 live LLM CLI 探针，保留 Jiti 全局自动发现探针）
            applied = sync_mgr.apply_sync(champ["id"], run_live_cli_probe=False)
            self.assertTrue(applied["applied"])
            self.assertTrue(applied["smoke_probe"]["ok"])
            backup_id = applied["backup_id"]

            # 校验备份目录中绝不包含 auth.json 或 models.json
            backup_dir = Path(applied["backup_dir"])
            backed_names = {p.name for p in backup_dir.rglob("*") if p.is_file()}
            self.assertNotIn("auth.json", backed_names)
            self.assertNotIn("models.json", backed_names)
            self.assertIn("backup_manifest.json", backed_names)
            self.assertIn("ast_navigator.ts", backed_names)

            # 校验固化配置已写入且针对全局日常 CLI 关闭了空 diff 强拦
            cfg_path = fake_ext_dir / CONFIG_FILENAME
            self.assertTrue(cfg_path.is_file())
            cfg_json = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(cfg_json["mode"], "global_daily_cli")
            self.assertFalse(cfg_json["plugin_params"]["repro_verify_gate"]["require_non_empty_diff"])

            # 4. 验证在无 AE_PLUGIN_CONFIG_JSON 环境变量时，插件自动从同目录 agent_eval_config.json 读取固化阈值 (max_output_lines=30 < 默认95) 生效
            if PI_LOADER_JS.is_file():
                cfg_json["plugin_params"]["output_loop_guard"].update(
                    {"max_output_lines": 30, "head_lines": 5, "tail_lines": 5}
                )
                cfg_path.write_text(json.dumps(cfg_json, ensure_ascii=False, indent=2), encoding="utf-8")
                node_bin = shutil.which("node") or "/opt/homebrew/bin/node"
                js_probe = (
                    f"import {{ discoverAndLoadExtensions }} from {json.dumps(str(PI_LOADER_JS))};"
                    f"const res = await discoverAndLoadExtensions([], {json.dumps(str(fake_pi_dir))}, {json.dumps(str(fake_pi_dir))});"
                    "if (res.errors.length) { console.error(res.errors); process.exit(2); }"
                    "const ext = res.extensions.find(e => (e.resolvedPath || e.path).endsWith('output_loop_guard.ts'));"
                    "const handlers = ext.handlers.get('tool_result') || [];"
                    "const bigText = Array.from({length: 60}, (_, i) => `line-${i}`).join('\\n');"
                    "const out = await handlers[0]({ toolName: 'bash', input: { command: 'seq 60' }, content: [{ type: 'text', text: bigText }], isError: false }, {});"
                    "console.log(JSON.stringify({ extCount: res.extensions.length, foldedText: out?.content?.[0]?.text || '' }));"
                )
                clean_env = {k: v for k, v in os.environ.items() if k != "AE_PLUGIN_CONFIG_JSON"}
                proc = subprocess.run(
                    [node_bin, "--no-warnings", "--input-type=module", "-e", js_probe],
                    env=clean_env,
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=True,
                )
                probe_out = json.loads(proc.stdout.strip().splitlines()[-1])
                self.assertEqual(probe_out["extCount"], 5)  # custom-third-party.ts + 4 synced plugins
                self.assertIn("output_loop_guard", probe_out["foldedText"])

            # 5. 一键原子回滚并核验 100% 字节级一致还原
            rb = sync_mgr.rollback_sync(backup_id=backup_id)
            self.assertTrue(rb["rolled_back"])
            self.assertTrue(rb["byte_identical_to_pre_sync"])

            remaining_files = sorted(p.name for p in fake_ext_dir.iterdir())
            self.assertEqual(remaining_files, ["ast_navigator.ts", "custom-third-party.ts"])
            self.assertEqual(_sha256(legacy_ast), legacy_ast_sha_before)
            self.assertEqual(_sha256(third_party_plugin), third_party_sha_before)

            # 核验 auth.json 与 models.json 从头到尾零修改、零触碰
            self.assertEqual(_sha256(auth_file), auth_sha_before)
            self.assertEqual(auth_file.stat().st_mtime_ns, auth_mtime_before)
            self.assertEqual(_sha256(models_file), models_sha_before)

            audits = storage.list_pi_sync_audits()
            self.assertEqual([a["action"] for a in audits[:2]], ["rollback", "apply"])

    def test_harness_profile_bundle_exporter_manifest_zip_and_secret_scanner(self) -> None:
        with tempfile.TemporaryDirectory() as data_tmp, tempfile.TemporaryDirectory() as unzip_tmp:
            storage = EvalStorage(Path(data_tmp))
            champ = _seed_promoted_champion_snapshot(storage)
            exporter = HarnessProfileBundleExporter(storage)
            exported = exporter.export_bundle(champ["id"])

            zip_path = Path(exported["zip_path"])
            self.assertTrue(zip_path.is_file())
            self.assertEqual(exported["zip_filename"], "harness-profile-bundle-pi_ts_v5.zip")

            with zipfile.ZipFile(zip_path, "r") as zf:
                names = zf.namelist()
                self.assertIn("harness-profile-bundle-pi_ts_v5/harness-profile-manifest.json", names)
                self.assertIn("harness-profile-bundle-pi_ts_v5/run-pi.sh", names)
                self.assertIn("harness-profile-bundle-pi_ts_v5/README.md", names)
                self.assertIn("harness-profile-bundle-pi_ts_v5/extensions/agent_eval_config.json", names)
                self.assertIn("harness-profile-bundle-pi_ts_v5/extensions/ast_navigator.ts", names)

                run_info = zf.getinfo("harness-profile-bundle-pi_ts_v5/run-pi.sh")
                self.assertEqual((run_info.external_attr >> 16) & 0o755, 0o755)
                zf.extractall(unzip_tmp)

            bundle_root = Path(unzip_tmp) / "harness-profile-bundle-pi_ts_v5"
            HarnessProfileBundleExporter.assert_bundle_zero_secrets(bundle_root)

            manifest = json.loads((bundle_root / "harness-profile-manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema_version"], "harness-profile-bundle/2.0")
            self.assertEqual(len(manifest["invocation_chain"]["steps"]), 3)
            tier_policy = manifest["model_tiering_policy"]
            self.assertEqual(
                tier_policy["primary_daily_tier"]["model_id"],
                "openai-compatible/deepseek-v3",
            )
            self.assertAlmostEqual(
                tier_policy["primary_daily_tier"]["real_benchmark_evidence"]["dev_set"]["pass_at_1"],
                1.0,
            )
            self.assertAlmostEqual(
                tier_policy["primary_daily_tier"]["real_benchmark_evidence"]["dev_set"]["token_reduction_vs_bare_pct"],
                27.9,
            )
            self.assertEqual(len(manifest["extensions"]), 4)
            for ext_entry in manifest["extensions"]:
                packaged_file = bundle_root / ext_entry["file"]
                self.assertEqual(_sha256(packaged_file), ext_entry["sha256"])
                self.assertTrue(ext_entry["triple_gate_certificate"]["security_ok"])

            # 反向测试：若包内混入 sk- 密钥或 auth.json，零密钥扫描器必须立即抛出 PermissionError
            poison_dir = Path(unzip_tmp) / "poisoned_bundle"
            poison_dir.mkdir(parents=True, exist_ok=True)
            (poison_dir / "leak.txt").write_text("token = sk-SYNTHETIC_TEST_TOKEN_987", encoding="utf-8")
            with self.assertRaises(PermissionError):
                HarnessProfileBundleExporter.assert_bundle_zero_secrets(poison_dir)

            poison_dir2 = Path(unzip_tmp) / "poisoned_auth"
            poison_dir2.mkdir(parents=True, exist_ok=True)
            (poison_dir2 / "auth.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(PermissionError):
                HarnessProfileBundleExporter.assert_bundle_zero_secrets(poison_dir2)

    def test_zero_external_path_dependency_and_sandbox_blocked_verification(self) -> None:
        """确保源码与脚本无任何硬编码本机用户绝对路径，且自包含裸仓库沙盒判分独立通过。"""
        code_files = [
            *sorted((PROJECT_ROOT / "agent_eval").rglob("*.py")),
            *sorted((PROJECT_ROOT / "scripts").rglob("*.py")),
        ]
        home_prefix = "/Users/"
        for fpath in code_files:
            txt = fpath.read_text(encoding="utf-8", errors="ignore")
            self.assertNotIn(home_prefix, txt, f"发现残留本机绝对路径：{fpath}")

        if not DEFAULT_SELF_CONTAINED_REPOS_DIR.is_dir() or not has_local_bare_repo("pylint-dev/pylint"):
            self.skipTest("当前环境未包含 .data/repos 自包含裸仓库缓存")

        with tempfile.TemporaryDirectory() as forbidden_ext_tmp:
            forbidden_real = os.path.realpath(forbidden_ext_tmp)
            sb_profile = f'(version 1)(allow default)(deny file-read* (subpath "{forbidden_real}"))'
            py_code = (
                "from pathlib import Path\n"
                "from agent_eval.storage import EvalStorage\n"
                "from agent_eval.verifier import verify_local_git_task\n"
                "st = EvalStorage(Path('.data'))\n"
                "task = st.get_task_internal('pylint-dev__pylint-5859')\n"
                "assert Path(task['repo_path']).resolve().is_relative_to((Path('.data') / 'repos').resolve()), task['repo_path']\n"
                "res = verify_local_git_task(task=task, model_patch=task['gold_patch'], data_dir=Path('.data'), timeout_s=120)\n"
                "assert res['resolved'] is True, res\n"
            )
            proc = subprocess.run(
                ["/usr/bin/sandbox-exec", "-p", sb_profile, str(PROJECT_ROOT / ".venv" / "bin" / "python"), "-c", py_code],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"自包含沙盒判分失败: {proc.stderr or proc.stdout}")

    def test_m3_http_endpoints_for_pi_sync_and_zip_download(self) -> None:
        with tempfile.TemporaryDirectory() as data_tmp, tempfile.TemporaryDirectory() as pi_tmp:
            platform = AgentEvalPlatform(Path(data_tmp), auto_seed=False)
            fake_pi_dir = Path(pi_tmp) / ".pi" / "agent"
            (fake_pi_dir / "extensions").mkdir(parents=True, exist_ok=True)
            (fake_pi_dir / "auth.json").write_text('{"secret":"sk-HTTP-NEVER-LEAK-5555"}', encoding="utf-8")
            (fake_pi_dir / "extensions" / "user-helper.ts").write_text("export default function(){}\n", encoding="utf-8")

            champ = _seed_promoted_champion_snapshot(platform.storage)
            platform.pi_sync = PiLocalSyncManager(platform.storage, pi_agent_dir=fake_pi_dir)

            handler = type(
                "TestM3ApiHandler",
                (ApiV2Handler,),
                {"platform": platform, "log_message": lambda *args: None},
            )
            server = EvaluationHTTPServer(("127.0.0.1", 0), handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base_url = f"http://127.0.0.1:{server.server_port}"

            def _json_req(method: str, path: str, body: dict | None = None, expected_code: int = 200) -> dict:
                req = urllib.request.Request(
                    base_url + path,
                    data=(json.dumps(body).encode("utf-8") if body is not None else None),
                    headers={"Content-Type": "application/json"} if body is not None else {},
                    method=method,
                )
                with urllib.request.urlopen(req, timeout=20) as resp:
                    self.assertEqual(resp.status, expected_code)
                    parsed = json.loads(resp.read().decode("utf-8"))
                raw_str = json.dumps(parsed, ensure_ascii=False)
                for marker in ("sk-", "apiKey", "api_key", "Bearer ", "auth.json"):
                    self.assertNotIn(marker, raw_str)
                self.assertTrue(parsed["ok"])
                return parsed["data"]

            try:
                prev = _json_req("GET", f"/api/v2/pi-sync/preview?snapshot_id={champ['id']}")
                self.assertEqual(prev["snapshot"]["version"], "pi_ts_v5")
                self.assertEqual(prev["untouched_third_party_files"], ["user-helper.ts"])

                applied = _json_req(
                    "POST",
                    "/api/v2/pi-sync/apply",
                    {"snapshot_id": champ["id"], "run_live_cli_probe": False},
                    expected_code=200,
                )
                self.assertTrue(applied["applied"])

                backups = _json_req("GET", "/api/v2/pi-sync/backups")
                self.assertEqual(len(backups["backups"]), 1)

                rolled = _json_req(
                    "POST",
                    "/api/v2/pi-sync/rollback",
                    {"backup_id": applied["backup_id"]},
                    expected_code=200,
                )
                self.assertTrue(rolled["byte_identical_to_pre_sync"])
                self.assertEqual(
                    sorted(p.name for p in (fake_pi_dir / "extensions").iterdir()),
                    ["user-helper.ts"],
                )

                exp_prev = _json_req("GET", "/api/v2/exports/harness-profile/preview?snapshot_id=champion")
                self.assertEqual(exp_prev["bundle_name"], "harness-profile-bundle-pi_ts_v5")

                exp_post = _json_req("POST", "/api/v2/exports/harness-profile", {"snapshot_id": "champion"}, expected_code=201)
                self.assertGreater(exp_post["zip_size_bytes"], 1000)

                with urllib.request.urlopen(base_url + "/api/v2/exports/harness-profile/champion.zip", timeout=20) as zresp:
                    self.assertEqual(zresp.status, 200)
                    self.assertEqual(zresp.headers.get("Content-Type"), "application/zip")
                    zbytes = zresp.read()
                self.assertTrue(zbytes.startswith(b"PK\x03\x04"))
                with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
                    self.assertIn("harness-profile-bundle-pi_ts_v5/harness-profile-manifest.json", zf.namelist())
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)
                platform.close()


if __name__ == "__main__":
    unittest.main()
