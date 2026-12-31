"""无插件快照导出、密钥拦截、HTTP 下载与沙盒隔离验证。"""
from __future__ import annotations

import io
import json
import os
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
from agent_eval.common import EvalError
from agent_eval.eval_engine import AgentEvalPlatform
from agent_eval.exporter import HarnessProfileBundleExporter, _assert_safe_bundle_filename
from agent_eval.storage import EvalStorage


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _seed_promoted_champion_snapshot(storage: EvalStorage) -> dict:
    """在隔离测试库中写入无插件晋级快照 pi_ts_v5 及真实结构跑分记录。"""
    ensure_builtin_suites(storage)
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
            "name": "Pi · 无插件快照 (pi_ts_v5)",
            "version": "pi_ts_v5",
            "model_id": "openai-compatible/deepseek-v3",
            "provider": "openai-compatible",
            "pi_extensions": [],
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
                "verdict": {},
            }
        )
    return champ


class AgentEvalM3ExportTest(unittest.TestCase):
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
                _assert_safe_bundle_filename(forbidden)

    def test_plugin_snapshot_cannot_be_exported_without_its_plugins(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            storage = EvalStorage(Path(tmp))
            champ = _seed_promoted_champion_snapshot(storage)
            storage.update("harness_snapshots", champ["id"], {"pi_extensions_json": ["legacy.ts"]})
            with self.assertRaises(EvalError) as ctx:
                HarnessProfileBundleExporter(storage).export_bundle(champ["id"])
            self.assertEqual(ctx.exception.code, "unsupported_extensions")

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
                self.assertFalse(any("/extensions/" in name for name in names))

                run_info = zf.getinfo("harness-profile-bundle-pi_ts_v5/run-pi.sh")
                self.assertEqual((run_info.external_attr >> 16) & 0o755, 0o755)
                zf.extractall(unzip_tmp)

            bundle_root = Path(unzip_tmp) / "harness-profile-bundle-pi_ts_v5"
            HarnessProfileBundleExporter.assert_bundle_zero_secrets(bundle_root)

            manifest = json.loads((bundle_root / "harness-profile-manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema_version"], "harness-profile-bundle/2.0")
            self.assertEqual(len(manifest["invocation_chain"]["steps"]), 2)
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
            self.assertEqual(manifest["extensions"], [])
            self.assertEqual(tier_policy["primary_daily_tier"]["mounted_extensions"], [])
            self.assertIn("--no-extensions", (bundle_root / "run-pi.sh").read_text())

            # 反向测试：若包内混入 sk- 密钥或受保护文件名，零密钥扫描器必须立即抛出 PermissionError
            poison_dir = Path(unzip_tmp) / "poisoned_bundle"
            poison_dir.mkdir(parents=True, exist_ok=True)
            (poison_dir / "leak.txt").write_text("token = sk-SYNTHETIC_TEST_TOKEN_987", encoding="utf-8")
            with self.assertRaises(PermissionError):
                HarnessProfileBundleExporter.assert_bundle_zero_secrets(poison_dir)

            poison_dir2 = Path(unzip_tmp) / "poisoned_auth"
            poison_dir2.mkdir(parents=True, exist_ok=True)
            (poison_dir2 / "settings.json").write_text("{}", encoding="utf-8")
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

    def test_m3_http_endpoints_for_zip_download(self) -> None:
        with tempfile.TemporaryDirectory() as data_tmp:
            platform = AgentEvalPlatform(Path(data_tmp), auto_seed=False)
            _seed_promoted_champion_snapshot(platform.storage)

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
