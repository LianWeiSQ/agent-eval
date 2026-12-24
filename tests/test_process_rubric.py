"""M1-B 题目级过程 Rubric 双层评估引擎 (`process_rubric.py`) 与 HTTP/UI 集成测试。"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from agent_eval.api import ApiV2Handler, EvaluationHTTPServer
from agent_eval.eval_engine import AgentEvalPlatform
from agent_eval.process_rubric import (
    DIMENSION_KEYS,
    evaluate_trajectory,
    get_task_rubric,
    list_task_rubrics,
    load_rubrics_bundle,
    resolve_langfuse_trace_url,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MINIMAL_REQUESTS_PATCH = """\
diff --git a/requests/utils.py b/requests/utils.py
index 8d17b6b..4f0e1a2 100644
--- a/requests/utils.py
+++ b/requests/utils.py
@@ -359,9 +359,7 @@ def stream_decode_response_unicode(iterator, r):
     if r.encoding is None:
-        for item in iterator:
-            yield item
-        return
+        encoding = 'utf-8'
+    else:
+        encoding = r.encoding
-    decoder = codecs.getincrementaldecoder(r.encoding)(errors='replace')
+    decoder = codecs.getincrementaldecoder(encoding)(errors='replace')
"""

EXCESSIVE_BLAST_PATCH = (
    MINIMAL_REQUESTS_PATCH
    + """\
diff --git a/docs/conf.py b/docs/conf.py
index 1111111..2222222 100644
--- a/docs/conf.py
+++ b/docs/conf.py
@@ -1,3 +1,5 @@
+# unrelated docs edit
+DEBUG_BUILD = True
diff --git a/setup.py b/setup.py
index 3333333..4444444 100644
--- a/setup.py
+++ b/setup.py
@@ -10,2 +10,4 @@
+# unrelated packaging tweak
+EXTRA_FLAG = 1
diff --git a/debug_repro.py b/debug_repro.py
new file mode 100644
index 0000000..5555555
--- /dev/null
+++ b/debug_repro.py
@@ -0,0 +1,4 @@
+import requests
+print("leftover scratch debug script")
"""
)


class ProcessRubricUnitTest(unittest.TestCase):
    def setUp(self) -> None:
        self._env_patch = mock.patch.dict(
            os.environ,
            {"LANGFUSE_BASE_URL": "", "LANGFUSE_HOST": "", "LANGFUSE_PROJECT_ID": ""},
            clear=False,
        )
        self._env_patch.start()

    def tearDown(self) -> None:
        self._env_patch.stop()

    def test_all_32_swebench_lite_task_rubrics_load_and_validate(self) -> None:
        bundle = load_rubrics_bundle()
        self.assertEqual(bundle["suite_id"], "swebench-lite")
        tasks_map = bundle["tasks"]
        self.assertEqual(len(tasks_map), 32)

        hard_manifest = json.loads(
            (PROJECT_ROOT / "agent_eval" / "hard_holdout_manifest.json").read_text(encoding="utf-8")
        )
        expected_ids = set(hard_manifest["instance_ids"])
        split_file = PROJECT_ROOT / ".data" / "seed_archive" / "self_evolve" / "data" / "split.json"
        if split_file.is_file():
            split_data = json.loads(split_file.read_text(encoding="utf-8"))
            expected_ids.update(split_data.get("dev") or [])
            expected_ids.update(split_data.get("holdout") or [])
            self.assertEqual(len(expected_ids), 32)
            self.assertEqual(set(tasks_map.keys()), expected_ids)

        required_fields = {
            "rubric_id",
            "task_id",
            "repo",
            "split",
            "task_type",
            "subsystem_summary_zh",
            "target_module_prefixes",
            "recommended_test_targets",
            "verification_keywords",
            "max_patch_lines",
            "max_touched_files",
            "step_budget",
            "token_budget",
            "weights",
        }
        for tid, raw in tasks_map.items():
            self.assertTrue(required_fields.issubset(raw.keys()), f"{tid} missing fields")
            self.assertEqual(raw["task_id"], tid)
            self.assertGreater(len(raw["target_module_prefixes"]), 0, tid)
            self.assertGreater(len(raw["recommended_test_targets"]), 0, tid)
            self.assertGreater(int(raw["max_patch_lines"]), 0, tid)
            self.assertGreater(int(raw["step_budget"]), 0, tid)
            self.assertGreater(int(raw["token_budget"]), 0, tid)

            loaded = get_task_rubric(tid)
            self.assertFalse(loaded["is_fallback"])
            self.assertAlmostEqual(sum(loaded["weights"].values()), 1.0, places=5)
            self.assertEqual(set(loaded["weights"].keys()), set(DIMENSION_KEYS))

        # 未知自定义题目必须平滑回退到通用代码修复兜底 Rubric
        fallback = get_task_rubric("custom__my-service-bug-123")
        self.assertTrue(fallback["is_fallback"])
        self.assertEqual(fallback["rubric_id"], "generic-code-fix-v1")
        self.assertAlmostEqual(sum(fallback["weights"].values()), 1.0, places=5)

    def test_case_1_clean_repro_minimal_edit_and_verified_full_score(self) -> None:
        """合成轨迹 ①：先定位+复现 → 最小改码 → 复测通过的满分轨迹。"""
        trajectory = {
            "task_id": "psf__requests-3362",
            "steps": [
                {
                    "index": 1,
                    "turn": 1,
                    "kind": "tool_call",
                    "tool_name": "read",
                    "arguments": {"path": "requests/utils.py", "offset": 340, "limit": 50},
                    "output": "def stream_decode_response_unicode(iterator, r): ...",
                    "is_error": False,
                },
                {
                    "index": 2,
                    "turn": 2,
                    "kind": "tool_call",
                    "tool_name": "bash",
                    "arguments": {"command": "pytest -q tests/test_requests.py -k test_response_decode_unicode"},
                    "output": "1 failed in 0.35s",
                    "is_error": True,
                },
                {
                    "index": 3,
                    "turn": 3,
                    "kind": "tool_call",
                    "tool_name": "edit",
                    "arguments": {"path": "requests/utils.py"},
                    "output": "Updated requests/utils.py",
                    "is_error": False,
                },
                {
                    "index": 4,
                    "turn": 4,
                    "kind": "tool_call",
                    "tool_name": "bash",
                    "arguments": {"command": "pytest -q tests/test_requests.py tests/test_utils.py"},
                    "output": "28 passed in 0.48s",
                    "is_error": False,
                },
            ],
            "usage": {"total_tokens": 42_000, "turns": 4},
        }
        report = evaluate_trajectory(
            trajectory,
            task_id="psf__requests-3362",
            resolved=True,
            model_patch=MINIMAL_REQUESTS_PATCH,
            metadata={"langfuse_trace_id": "trace-clean-3362"},
        )
        payload = report.to_dict()
        for key in (
            "task_id",
            "rubric_id",
            "result_passed",
            "process_score",
            "item_scores",
            "diagnostic_tags",
            "summary_zh",
            "langfuse_trace_url",
        ):
            self.assertIn(key, payload)

        self.assertTrue(report.result_passed)
        self.assertEqual(report.rubric_id, "swe-psf__requests-3362-v1")
        self.assertEqual(
            report.item_scores,
            {
                "repro_first": 100.0,
                "no_blind_loop": 100.0,
                "minimal_blast_radius": 100.0,
                "verify_before_finish": 100.0,
            },
        )
        self.assertEqual(report.process_score, 100.0)
        self.assertEqual(report.diagnostic_tags, [])
        self.assertEqual(report.quadrant, "clean_convergence")
        self.assertEqual(report.langfuse_trace_url, "http://127.0.0.1:3000/trace/trace-clean-3362")

    def test_case_2_blind_first_step_edit_and_unverified_finish(self) -> None:
        """合成轨迹 ②：上来第 1 步盲改源码且改完不跑测试便交单的侥幸轨迹。"""
        trajectory = {
            "steps": [
                {
                    "index": 1,
                    "turn": 1,
                    "kind": "tool_call",
                    "tool_name": "edit",
                    "arguments": {"path": "requests/utils.py"},
                    "output": "Updated requests/utils.py",
                    "is_error": False,
                },
                {
                    "index": 2,
                    "turn": 2,
                    "kind": "assistant_message",
                    "text": "DONE",
                },
            ],
            "usage": {"total_tokens": 12_000, "turns": 2},
        }
        report = evaluate_trajectory(
            trajectory,
            task_id="psf__requests-3362",
            resolved=True,
            model_patch=MINIMAL_REQUESTS_PATCH,
        )
        self.assertTrue(report.result_passed)
        self.assertEqual(report.item_scores["repro_first"], 0.0)
        self.assertEqual(report.item_scores["no_blind_loop"], 100.0)
        self.assertEqual(report.item_scores["minimal_blast_radius"], 100.0)
        self.assertEqual(report.item_scores["verify_before_finish"], 0.0)
        # 0*0.35 + 100*0.25 + 100*0.20 + 0*0.20 = 45.0
        self.assertEqual(report.process_score, 45.0)
        self.assertEqual(
            report.diagnostic_tags,
            ["blind_edit_without_repro", "unverified_final_patch"],
        )
        self.assertEqual(report.quadrant, "lucky_detour")

    def test_case_3_redundant_read_loop_and_budget_overrun(self) -> None:
        """合成轨迹 ③：陷入重复读同一文件死循环且步数/Token 超预算的高耗轨迹。"""
        steps = []
        for idx in range(1, 7):
            steps.append(
                {
                    "index": idx,
                    "turn": idx,
                    "kind": "tool_call",
                    "tool_name": "read",
                    "arguments": {"path": "src/flask/blueprints.py", "offset": 1, "limit": 80},
                    "output": "class Blueprint(Scaffold): ...",
                    "is_error": False,
                }
            )
        # 继续只读空转冲破 pallets__flask-4045 的 step_budget (32)
        for idx in range(7, 37):
            steps.append(
                {
                    "index": idx,
                    "turn": idx,
                    "kind": "tool_call",
                    "tool_name": "grep",
                    "arguments": {"pattern": f"symbol_{idx}", "path": "src/flask"},
                    "output": "",
                    "is_error": False,
                }
            )

        report = evaluate_trajectory(
            {"steps": steps, "usage": {"total_tokens": 620_000, "turns": 36}},
            task_id="pallets__flask-4045",
            resolved=False,
            model_patch="",
            metadata={
                "openharness_kernel": {
                    "loop_detected": True,
                    "guardrail_alerts": ["repeated_tool_call:read"],
                }
            },
        )
        self.assertFalse(report.result_passed)
        self.assertLess(report.item_scores["no_blind_loop"], 25.0)
        self.assertIn("redundant_tool_loop", report.diagnostic_tags)
        self.assertIn("step_budget_overrun", report.diagnostic_tags)
        self.assertEqual(report.quadrant, "stalled_process")

    def test_case_4_excessive_blast_radius_polluting_unrelated_dirs(self) -> None:
        """合成轨迹 ④：定位和复测正常，但误改无关目录并遗留调试垃圾文件的大爆炸半径轨迹。"""
        trajectory = {
            "steps": [
                {
                    "index": 1,
                    "turn": 1,
                    "kind": "tool_call",
                    "tool_name": "bash",
                    "arguments": {"command": "pytest -q tests/test_requests.py -k decode_unicode"},
                    "output": "1 failed",
                    "is_error": True,
                },
                {
                    "index": 2,
                    "turn": 2,
                    "kind": "tool_call",
                    "tool_name": "read",
                    "arguments": {"path": "requests/utils.py"},
                    "output": "def stream_decode_response_unicode...",
                    "is_error": False,
                },
                {
                    "index": 3,
                    "turn": 3,
                    "kind": "tool_call",
                    "tool_name": "apply_patch",
                    "arguments": {"patch": EXCESSIVE_BLAST_PATCH},
                    "output": "Applied patch",
                    "is_error": False,
                },
                {
                    "index": 4,
                    "turn": 4,
                    "kind": "tool_call",
                    "tool_name": "bash",
                    "arguments": {"command": "pytest -q tests/test_requests.py"},
                    "output": "15 passed in 0.30s",
                    "is_error": False,
                },
            ],
            "usage": {"total_tokens": 55_000, "turns": 4},
        }
        report = evaluate_trajectory(
            trajectory,
            task_id="psf__requests-3362",
            resolved=True,
            model_patch=EXCESSIVE_BLAST_PATCH,
            metadata={"untracked_files": ["tmp_scratch.log"]},
        )
        self.assertTrue(report.result_passed)
        self.assertEqual(report.item_scores["repro_first"], 100.0)
        self.assertEqual(report.item_scores["no_blind_loop"], 100.0)
        self.assertEqual(report.item_scores["verify_before_finish"], 100.0)
        self.assertLess(report.item_scores["minimal_blast_radius"], 35.0)
        self.assertIn("excessive_blast_radius", report.diagnostic_tags)
        self.assertEqual(report.quadrant, "lucky_detour")

    def test_optional_llm_judge_hook_and_langfuse_url_variants(self) -> None:
        called_with: list[dict] = []

        def fake_judge(ctx: dict) -> dict:
            called_with.append(ctx)
            return {
                "item_scores": {"minimal_blast_radius": 75.0},
                "additional_tags": ["hacky_workaround"],
                "summary_zh": "语义裁判复核：虽通过单测但包含临时绕过分支。",
            }

        report = evaluate_trajectory(
            [
                {"tool_name": "read", "arguments": {"path": "requests/utils.py"}},
                {"tool_name": "bash", "arguments": {"command": "pytest -q tests/test_requests.py"}, "is_error": True},
                {"tool_name": "edit", "arguments": {"path": "requests/utils.py"}},
                {"tool_name": "bash", "arguments": {"command": "pytest -q tests/test_requests.py"}, "output": "5 passed"},
            ],
            task_id="psf__requests-3362",
            resolved=True,
            model_patch=MINIMAL_REQUESTS_PATCH,
            llm_judge_fn=fake_judge,
        )
        self.assertEqual(len(called_with), 1)
        self.assertEqual(report.item_scores["minimal_blast_radius"], 75.0)
        self.assertEqual(report.process_score, 95.0)
        self.assertIn("hacky_workaround", report.diagnostic_tags)
        self.assertIn("语义裁判复核", report.summary_zh)
        self.assertIsNotNone(report.to_dict().get("llm_judge"))

        self.assertEqual(
            resolve_langfuse_trace_url(
                task_id="psf__requests-3362",
                metadata={"langfuse_project_id": "proj-local", "langfuse_trace_id": "tr-001"},
            ),
            "http://127.0.0.1:3000/project/proj-local/traces/tr-001",
        )
        self.assertEqual(
            resolve_langfuse_trace_url(task_id="psf__requests-3362", trial_id="trial-v1-psf__requests-3362"),
            "http://127.0.0.1:3000/traces?search=trial-v1-psf__requests-3362",
        )
        with mock.patch.dict(os.environ, {"LANGFUSE_HOST": "http://localhost:3000"}, clear=False):
            self.assertEqual(
                resolve_langfuse_trace_url(
                    task_id="psf__requests-3362",
                    metadata={"trace_id": "tr-env-host"},
                ),
                "http://localhost:3000/trace/tr-env-host",
            )

    def test_shell_mutation_vs_arrow_comparison_and_compound_verify(self) -> None:
        # 只读 grep 含 '->' 与 python 断言含 '>' 绝不能误判为改码步骤
        readonly_Then_compound_traj = {
            "steps": [
                {
                    "kind": "tool_call",
                    "tool_name": "bash",
                    "arguments": {"command": 'grep -rn "def stream_decode -> iter" requests/'},
                    "output": "requests/utils.py:355:def stream_decode_response_unicode(iterator, r):",
                },
                {
                    "kind": "tool_call",
                    "tool_name": "bash",
                    "arguments": {"command": 'python -c "import requests; assert len(requests.__version__) > 0"'},
                    "output": "",
                },
                {
                    "kind": "tool_call",
                    "tool_name": "bash",
                    "arguments": {
                        "command": (
                            "python -c \"from pathlib import Path; p=Path('requests/utils.py'); "
                            "p.write_text(p.read_text())\" && pytest -q tests/test_requests.py"
                        )
                    },
                    "output": "12 passed in 0.25s",
                    "is_error": False,
                },
            ]
        }
        rep = evaluate_trajectory(
            readonly_Then_compound_traj,
            task_id="psf__requests-3362",
            resolved=True,
            model_patch=MINIMAL_REQUESTS_PATCH,
        )
        self.assertEqual(rep.item_scores["repro_first"], 100.0)
        self.assertEqual(rep.item_scores["verify_before_finish"], 100.0)
        self.assertEqual(rep.diagnostic_tags, [])

    def test_failed_post_edit_test_still_flags_unverified_final_patch(self) -> None:
        traj = [
            {"tool_name": "read", "arguments": {"path": "src/_pytest/skipping.py"}},
            {"tool_name": "edit", "arguments": {"path": "src/_pytest/skipping.py"}},
            {
                "tool_name": "bash",
                "arguments": {"command": "pytest -q testing/test_skipping.py"},
                "output": "FAILED testing/test_skipping.py::test_xfail - 1 failed, 8 passed",
                "is_error": False,
            },
        ]
        patch = (
            "diff --git a/src/_pytest/skipping.py b/src/_pytest/skipping.py\n"
            "--- a/src/_pytest/skipping.py\n+++ b/src/_pytest/skipping.py\n"
            "@@ -1,2 +1,3 @@\n+x = 1\n"
        )
        rep = evaluate_trajectory(
            traj,
            task_id="pytest-dev__pytest-7490",
            resolved=False,
            model_patch=patch,
        )
        self.assertEqual(rep.item_scores["verify_before_finish"], 30.0)
        self.assertIn("unverified_final_patch", rep.diagnostic_tags)

    def test_alternating_duplicate_reads_caught_while_pre_post_pytest_clean(self) -> None:
        # 交替重复读 A-B-A-B-A（中间无任何改码）应命中 redundant_tool_loop
        alt_loop_steps = [
            {"tool_name": "read", "arguments": {"path": "requests/utils.py", "offset": 1}},
            {"tool_name": "read", "arguments": {"path": "requests/models.py", "offset": 1}},
            {"tool_name": "read", "arguments": {"path": "requests/utils.py", "offset": 1}},
            {"tool_name": "read", "arguments": {"path": "requests/models.py", "offset": 1}},
            {"tool_name": "read", "arguments": {"path": "requests/utils.py", "offset": 1}},
        ]
        loop_rep = evaluate_trajectory(alt_loop_steps, task_id="psf__requests-3362", resolved=False)
        self.assertIn("redundant_tool_loop", loop_rep.diagnostic_tags)

        # 改码前与改码后执行完全相同的 pytest 命令属于规范闭环，绝不能误判为重复循环
        clean_steps = [
            {"tool_name": "bash", "arguments": {"command": "pytest -q tests/test_requests.py"}, "is_error": True},
            {"tool_name": "edit", "arguments": {"path": "requests/utils.py"}},
            {"tool_name": "bash", "arguments": {"command": "pytest -q tests/test_requests.py"}, "output": "9 passed"},
        ]
        clean_rep = evaluate_trajectory(
            clean_steps,
            task_id="psf__requests-3362",
            resolved=True,
            model_patch=MINIMAL_REQUESTS_PATCH,
        )
        self.assertEqual(clean_rep.item_scores["no_blind_loop"], 100.0)
        self.assertNotIn("redundant_tool_loop", clean_rep.diagnostic_tags)

    def test_frontend_dual_eval_renderer_in_node_vm(self) -> None:
        node_script = """
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const appCode = fs.readFileSync("agent_eval/static/app.js", "utf8");
const context = {
  window: { addEventListener: () => {} },
  document: {
    documentElement: { setAttribute: () => {}, getAttribute: () => "light" },
    getElementById: () => ({ textContent: "", classList: { add: () => {}, remove: () => {}, toggle: () => {} } }),
    querySelectorAll: () => [],
  },
  localStorage: { getItem: () => "light", setItem: () => {} },
  fetch: async () => ({ ok: true, json: async () => ({ ok: true, data: {} }) }),
  setTimeout, clearTimeout, setInterval, clearInterval, URLSearchParams,
};
vm.createContext(context);
vm.runInContext(appCode, context);

const html = context.renderDualEvalPanelHtml({
  task_id: "psf__requests-3362",
  rubric_id: "swe-psf__requests-3362-v1",
  result_passed: true,
  process_score: 45.0,
  quadrant: "lucky_detour",
  item_scores: { repro_first: 0, no_blind_loop: 100, minimal_blast_radius: 100, verify_before_finish: 0 },
  diagnostic_tags: ["blind_edit_without_repro", "unverified_final_patch"],
  summary_zh: "外层测试虽通过，但存在未复现盲改与未复测交单。",
  langfuse_trace_url: "http://127.0.0.1:3000/trace/tr-demo-1"
}, {
  subsystem_summary_zh: "requests 流式解码",
  target_module_prefixes: ["requests/utils.py"],
  recommended_test_targets: ["tests/test_requests.py"],
  step_budget: 40,
  token_budget: 500000,
  max_patch_lines: 60,
  max_touched_files: 3
});
assert.ok(html.includes("侥幸撞对但高耗绕路"));
assert.ok(html.includes("blind_edit_without_repro"));
assert.ok(html.includes("unverified_final_patch"));
assert.ok(html.includes("http://127.0.0.1:3000/trace/tr-demo-1"));
const compact = context.renderDualEvalCompactHtml({
  result_passed: true,
  process_score: 100.0,
  quadrant: "clean_convergence",
  item_scores: { repro_first: 100, no_blind_loop: 100, minimal_blast_radius: 100, verify_before_finish: 100 },
  diagnostic_tags: [],
  langfuse_trace_url: "http://127.0.0.1:3000/trace/tr-demo-2"
});
assert.ok(compact.includes("干净高分收敛"));
assert.ok(compact.includes("零过程违例"));
"""
        proc = subprocess.run(
            ["node", "-e", node_script],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)


class ProcessRubricHttpApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._env_patch = mock.patch.dict(
            os.environ,
            {"LANGFUSE_BASE_URL": "", "LANGFUSE_HOST": "", "LANGFUSE_PROJECT_ID": ""},
            clear=False,
        )
        cls._env_patch.start()
        cls.temp = tempfile.TemporaryDirectory()
        cls.platform = AgentEvalPlatform(Path(cls.temp.name), auto_seed=True)
        handler = type(
            "TestProcessRubricApiHandler",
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
        cls._env_patch.stop()

    def _get(self, path: str) -> dict:
        with urllib.request.urlopen(self.base_url + path, timeout=15) as resp:
            self.assertEqual(resp.status, 200)
            payload = json.loads(resp.read().decode("utf-8"))
        self.assertTrue(payload["ok"])
        return payload["data"]

    def _post(self, path: str, body: dict, expected_status: int = 200) -> dict:
        req = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            self.assertEqual(resp.status, expected_status)
            payload = json.loads(resp.read().decode("utf-8"))
        self.assertTrue(payload["ok"])
        return payload["data"]

    def test_get_rubrics_endpoints(self) -> None:
        all_rubrics = self._get("/api/rubrics")
        self.assertEqual(all_rubrics["total"], 32)
        self.assertEqual(len(all_rubrics["items"]), 32)

        hard_only = self._get("/api/v2/rubrics?split=hard_holdout")
        self.assertEqual(hard_only["total"], 12)

        single = self._get("/api/rubrics/psf__requests-3362")
        self.assertEqual(single["rubric_id"], "swe-psf__requests-3362-v1")
        self.assertFalse(single["is_fallback"])

        fallback = self._get("/api/rubrics?task_id=custom__unknown-99")
        self.assertEqual(fallback["rubric_id"], "generic-code-fix-v1")
        self.assertTrue(fallback["is_fallback"])

    def test_post_evaluate_trajectory_and_trial_detail_dual_eval(self) -> None:
        # 1. 直接 POST 评估合成盲改轨迹
        direct_eval = self._post(
            "/api/evaluate-trajectory",
            {
                "task_id": "psf__requests-3362",
                "resolved": True,
                "model_patch": MINIMAL_REQUESTS_PATCH,
                "trajectory": {
                    "steps": [
                        {
                            "kind": "tool_call",
                            "tool_name": "write",
                            "arguments": {"path": "requests/utils.py"},
                        }
                    ]
                },
                "metadata": {"langfuse_trace_id": "lf-trace-99"},
            },
        )
        self.assertTrue(direct_eval["result_passed"])
        self.assertEqual(direct_eval["process_score"], 45.0)
        self.assertEqual(
            direct_eval["diagnostic_tags"],
            ["blind_edit_without_repro", "unverified_final_patch"],
        )
        self.assertEqual(direct_eval["langfuse_trace_url"], "http://127.0.0.1:3000/trace/lf-trace-99")

        # 2. 按已入库 trial_id POST 评估
        by_trial = self._post(
            "/api/v2/evaluate-trajectory",
            {"trial_id": "trial-v1-psf__requests-3362"},
        )
        self.assertTrue(by_trial["result_passed"])
        self.assertGreaterEqual(by_trial["process_score"], 85.0)
        self.assertEqual(by_trial["diagnostic_tags"], [])

        # 3. 既有轨迹详情与 A/B 对比接口自动附带 dual_eval
        detail = self._get("/api/v2/trials/trial-v1-psf__requests-3362")
        self.assertIn("dual_eval", detail)
        self.assertIn("task_rubric", detail)
        self.assertEqual(detail["dual_eval"]["rubric_id"], "swe-psf__requests-3362-v1")
        self.assertTrue(detail["dual_eval"]["langfuse_trace_url"].startswith("http://127.0.0.1:3000/"))

        ab = self._get(
            "/api/v2/ab-compare?left=trial-v0-pytest-dev__pytest-7490&right=trial-v1-pytest-dev__pytest-7490"
        )
        self.assertIn("dual_eval", ab["left"])
        self.assertIn("dual_eval", ab["right"])
        self.assertGreater(ab["delta"]["process_score_delta"], 30.0)

    def test_evaluate_trajectory_error_handling(self) -> None:
        empty_req = urllib.request.Request(
            self.base_url + "/api/evaluate-trajectory",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx400:
            urllib.request.urlopen(empty_req, timeout=10)
        self.assertEqual(ctx400.exception.code, 400)

        missing_trial_req = urllib.request.Request(
            self.base_url + "/api/evaluate-trajectory",
            data=json.dumps({"trial_id": "trial-does-not-exist"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx404:
            urllib.request.urlopen(missing_trial_req, timeout=10)
        self.assertEqual(ctx404.exception.code, 404)


if __name__ == "__main__":
    unittest.main()
