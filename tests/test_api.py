"""Agent-Eval REST API 集成测试。"""
from __future__ import annotations

import json
import subprocess
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from agent_eval import __version__
from agent_eval.api import ApiV2Handler, EvaluationHTTPServer
from offline_seed import seeded_platform


class AgentEvalV2ApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = tempfile.TemporaryDirectory()
        cls.platform = seeded_platform(Path(cls.temp.name))
        handler = type(
            "TestApiV2Handler",
            (ApiV2Handler,),
            {"platform": cls.platform, "log_message": lambda *args: None},
        )
        cls.server = EvaluationHTTPServer(("127.0.0.1", 0), handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)
        cls.platform.close()
        cls.temp.cleanup()

    def _get(self, path: str) -> dict:
        with urllib.request.urlopen(self.base_url + path, timeout=15) as resp:
            self.assertEqual(resp.status, 200)
            body = json.loads(resp.read().decode("utf-8"))
        self.assertTrue(body["ok"])
        return body["data"]

    def _post(self, path: str, payload: dict, expected_status: int = 201) -> dict:
        req = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            self.assertEqual(resp.status, expected_status)
            body = json.loads(resp.read().decode("utf-8"))
        self.assertTrue(body["ok"])
        return body["data"]

    def test_health(self) -> None:
        health = self._get("/health")
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["service"], "agent-eval")
        self.assertEqual(health["version"], __version__)

    def test_archived_routes_return_json_not_found(self) -> None:
        for method, path in (
            ("GET", "/"),
            ("GET", "/index.html"),
            ("GET", "/styles.css"),
            ("GET", "/app.js"),
            ("GET", "/api/v2/extensions"),
            ("POST", "/api/v2/extensions/validate"),
            ("GET", "/api/v2/pi-sync/preview"),
            ("POST", "/api/v2/pi-sync/apply"),
            ("POST", "/api/v2/evolution"),
            ("POST", "/api/v2/evolution/start"),
            ("POST", "/api/v2/evolution/example/decide"),
        ):
            with self.subTest(method=method, path=path):
                req = urllib.request.Request(self.base_url + path, method=method)
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req, timeout=10)
                with ctx.exception as resp:
                    self.assertEqual(resp.status, 404)
                    self.assertEqual(resp.headers.get_content_type(), "application/json")
                    self.assertEqual(json.load(resp)["error"]["code"], "not_found")

    def test_overview_and_models_expose_zero_secrets(self) -> None:
        overview = self._get("/api/v2/overview")
        self.assertEqual(overview["version"], __version__)
        models = self._get("/api/v2/models")
        raw_overview = json.dumps(overview, ensure_ascii=False)
        raw_models = json.dumps(models, ensure_ascii=False)

        for secret_marker in ("apiKey", "api_key", "Bearer ", "sk-", "auth.json", "appSecret"):
            self.assertNotIn(secret_marker, raw_overview)
            self.assertNotIn(secret_marker, raw_models)

        self.assertGreaterEqual(overview["counts"]["suites"], 3)
        self.assertGreaterEqual(overview["counts"]["trial_results"], 68)
        engine_types = {e["engine_type"] for e in overview["engines"]}
        self.assertEqual(engine_types, {"pi", "codex", "dsh", "claude-code", "openharness"})

    def test_migrated_matrix_and_four_generation_evolution_ledger(self) -> None:
        matrix = self._get("/api/v2/matrix?suite_id=swebench-lite&split=dev")
        rows = matrix["rows"]
        self.assertEqual(len(rows), 4)
        by_ver = {r["snapshot_version"]: r for r in rows}
        self.assertAlmostEqual(by_ver["v0"]["pass_at_1"], 0.25)
        self.assertAlmostEqual(by_ver["v1"]["pass_at_1"], 0.625)
        self.assertAlmostEqual(by_ver["v2_rejected"]["pass_at_1"], 0.50)
        self.assertAlmostEqual(by_ver["v2"]["pass_at_1"], 0.625)
        self.assertEqual(by_ver["v1"]["admission_tier"]["code"], "tier_a_admitted")
        self.assertEqual(by_ver["v2"]["admission_tier"]["code"], "tier_b_cost_watch")

        evo = self._get("/api/v2/evolution")
        self.assertEqual(len(evo["experiments"]), 1)
        exp = evo["experiments"][0]
        self.assertEqual([g["version_label"] for g in exp["generations"]], ["v0", "v1", "v2_rejected", "v2"])
        self.assertEqual(len(exp["m2_extension_slots"]), 4)

    def test_microscope_trial_detail_and_ab_cross_version_diff(self) -> None:
        ab_list = self._get("/api/v2/ab-tasks")
        self.assertGreaterEqual(ab_list["total"], 20)
        req_item = next(x for x in ab_list["items"] if x["task_id"] == "psf__requests-3362")
        self.assertTrue(req_item["flipped_v0_to_v1"])

        cmp_data = self._get(
            f"/api/v2/ab-compare?left={req_item['default_left_trial_id']}&right={req_item['default_right_trial_id']}"
        )
        self.assertEqual(cmp_data["delta"]["outcome_transition"], "FAIL → PASS")
        self.assertFalse(cmp_data["left"]["resolved"])
        self.assertTrue(cmp_data["right"]["resolved"])
        self.assertGreater(len(cmp_data["right"]["trajectory"]["steps"]), 10)
        self.assertIn("stream_decode_response_unicode", cmp_data["right"]["model_patch"])

    def test_suites_public_tasks_never_leak_test_or_gold_patches(self) -> None:
        suites = {s["id"]: s for s in self._get("/api/v2/suites")}
        self.assertGreaterEqual(suites["swebench-lite"]["task_count"], 20)
        self.assertEqual(suites["terminal-bench-2"]["task_count"], 89)

        tasks_resp = self._get("/api/v2/tasks?suite_id=swebench-lite")
        for task in tasks_resp["items"]:
            self.assertNotIn("test_patch", task)
            self.assertNotIn("gold_patch", task)
            self.assertTrue(task["has_test_patch"])

        tb2_resp = self._get("/api/v2/tasks?suite_id=terminal-bench-2&limit=10")
        self.assertEqual(len(tb2_resp["items"]), 10)

    def test_hf_parquet_catalog_and_import_and_custom_git_importer(self) -> None:
        cat = self._get("/api/v2/swebench/catalog?repo=psf/requests&limit=10")
        if cat["parquet_available"]:
            unimported = [x["instance_id"] for x in cat["items"] if not x["imported"]]
            if unimported:
                imported = self._post(
                    "/api/v2/swebench/import",
                    {"instance_ids": [unimported[0]], "split": "regression"},
                )
                self.assertEqual(imported["imported_count"], 1)

        # 测试自定义 Git 仓库 Bug 导入（含校验成功与非法 commit 拦截）
        with tempfile.TemporaryDirectory() as repo_tmp:
            rdir = Path(repo_tmp)
            (rdir / "app.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
            (rdir / "test_app.py").write_text("from app import add\ndef test_add():\n    assert add(2, 3) == 5\n", encoding="utf-8")
            subprocess.run(["git", "init", "-q"], cwd=rdir, check=True)
            subprocess.run(["git", "config", "user.email", "t@local"], cwd=rdir, check=True)
            subprocess.run(["git", "config", "user.name", "tester"], cwd=rdir, check=True)
            subprocess.run(["git", "add", "-A"], cwd=rdir, check=True)
            subprocess.run(["git", "commit", "-qm", "buggy base"], cwd=rdir, check=True)
            sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rdir, text=True).strip()

            created_task = self._post(
                "/api/v2/tasks/custom-git",
                {
                    "repo_path": str(rdir),
                    "base_commit": sha[:8],
                    "problem_statement": "add(2, 3) returns -1 instead of 5",
                    "test_command": "pytest -q test_app.py",
                    "split": "dev",
                },
            )
            self.assertEqual(created_task["base_commit"], sha)
            self.assertEqual(created_task["suite_id"], "custom-git")

            # 非法 commit 必须返回 400
            bad_req = urllib.request.Request(
                self.base_url + "/api/v2/tasks/custom-git",
                data=json.dumps(
                    {
                        "repo_path": str(rdir),
                        "base_commit": "deadbeef9999999",
                        "problem_statement": "bug",
                        "test_command": "pytest",
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad_req, timeout=10)
            self.assertEqual(ctx.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
