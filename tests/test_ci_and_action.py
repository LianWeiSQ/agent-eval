"""Exercise the composite's real shell steps and installed CLI without GitHub or a model."""

import json
import os
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
MARKER = "<!-- agent-eval-gate-verdict -->"


def read_yaml(path):
    # GitHub reads "on" as a key, unlike PyYAML's YAML 1.1 boolean resolver.
    return yaml.load((ROOT / path).read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


ACTION = read_yaml("action.yml")
STEPS = ACTION["runs"]["steps"]


@pytest.mark.parametrize("name", ["ci", "nightly-mock-gate"])
def test_workflow(name):
    workflow = read_yaml(f".github/workflows/{name}.yml")
    assert workflow["permissions"] == {"contents": "read"}
    jobs = workflow["jobs"]
    for job in jobs.values():
        assert job["runs-on"] == "ubuntu-latest"
        assert "permissions" not in job
        checkout = job["steps"][0]
        assert checkout["uses"].startswith("actions/checkout@")
        assert checkout["with"]["persist-credentials"] == "false"
    if name == "ci":
        assert workflow["on"] == {"push": {"branches": ["main"]}, "pull_request": ""}
        tests = jobs["tests"]
        assert tests["strategy"]["matrix"]["python-version"] == ["3.10", "3.12"]
        setup, install, run = tests["steps"][1:]
        assert setup["uses"].startswith("actions/setup-python@")
        assert setup["with"]["python-version"] == "${{ matrix.python-version }}"
        assert "pip install '.[test]'" in install["run"] and "pip download" in install["run"]
        assert run["run"] == "pytest -q" and run["env"]["UV_OFFLINE"] == "1"
        smoke, verify = jobs["action-smoke"]["steps"][1:]
        assert verify["env"]["HTML"] == "${{ steps.gate.outputs.report-html }}"
        assert "SHIP" in verify["run"]
    else:
        assert set(workflow["on"]) == {"schedule", "workflow_dispatch"}
        assert workflow["on"]["schedule"] == [{"cron": "17 2 * * *"}]
        smoke = jobs["mock-gate"]["steps"][1]
    assert smoke["uses"] == "./"
    assert smoke["with"]["agent"] == "mock"
    assert smoke["with"]["baseline"] == "mock:fail"
    assert smoke["with"]["candidate"] == "mock:pass"
    assert smoke["with"]["comment-on-pr"] == "false"
    assert "secrets." not in str(workflow)


def test_composite_contract():
    assert ACTION["runs"]["using"] == "composite"
    inputs = ACTION["inputs"]
    assert {k for k, v in inputs.items() if v["required"] == "true"} == {"baseline", "candidate"}
    assert {k: v["default"] for k, v in inputs.items() if "default" in v} == {
        "suite": "swe-lite-32", "runs": "3", "aa-runs": "2", "agent": "openharness",
        "report-dir": "agent-eval-report", "artifact-name": "agent-eval-report",
        "comment-on-pr": "auto", "github-token": "${{ github.token }}",
        "fail-on-inconclusive": "false", "python-version": "3.12",
    }
    assert set(ACTION["outputs"]) == {"decision", "exit-code", "report-dir", "report-html", "verdict-json"}
    for name, spec in ACTION["outputs"].items():
        assert spec["value"] == "${{ steps.gate.outputs." + name + " }}"
    setup, install, gate, upload, enforce = STEPS
    assert setup["if"] == "inputs.python-version != ''"
    assert setup["with"]["python-version"] == "${{ inputs.python-version }}"
    assert install["env"]["AE_ACTION_PATH"] == "${{ github.action_path }}"
    assert 'pip install "$AE_ACTION_PATH"' in install["run"]
    assert gate["id"] == "gate"
    assert upload["uses"] == "actions/upload-artifact@v4"
    assert upload["if"] == enforce["if"] == "always()"
    assert upload["with"]["name"] == "${{ inputs.artifact-name }}"
    assert upload["with"]["path"].splitlines() == [
        "${{ steps.gate.outputs.report-html }}", "${{ steps.gate.outputs.verdict-json }}",
        "${{ steps.gate.outputs.error-summary }}",
    ]
    for step in STEPS:
        if "run" in step:
            assert step["shell"] == "bash"
            assert "${{" not in step["run"]


@pytest.fixture
def workspace(tmp_path):
    caller = tmp_path / "caller checkout"
    caller.mkdir()
    return caller


def run_action(workspace, *, event="push", api="", **overrides):
    # Resolve the action's declared input defaults and step env bindings. Bash
    # runs outside both repositories, so an accidental reliance on cwd fails.
    inputs = {k: v.get("default", "") for k, v in ACTION["inputs"].items()}
    inputs.update({"baseline": "mock:fail", "candidate": "mock:pass", "agent": "mock", "github-token": ""})
    inputs.update(overrides)
    runner = workspace.parent
    summary = runner / "summary"
    output = runner / "output"
    event_file = runner / "event.json"
    event_file.write_text('{"number": 42}')
    output.write_text("")
    summary.write_text("")
    env = {
        "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
        "HOME": str(runner), "RUNNER_TEMP": str(runner),
        "GITHUB_ACTION_PATH": str(ROOT), "GITHUB_WORKSPACE": str(workspace),
        "GITHUB_OUTPUT": str(output), "GITHUB_STEP_SUMMARY": str(summary),
        "GITHUB_EVENT_NAME": event, "GITHUB_EVENT_PATH": str(event_file),
        "GITHUB_API_URL": api, "GITHUB_REPOSITORY": "example/caller", "no_proxy": "127.0.0.1",
    }

    def step(spec, outputs):
        bindings = {}
        for key, expression in spec["env"].items():
            source, name = re.fullmatch(r"\$\{\{ (inputs|steps\.gate\.outputs)\.([a-z-]+) \}\}", expression).groups()
            bindings[key] = (inputs if source == "inputs" else outputs)[name]
        return subprocess.run(
            ["bash", "-eo", "pipefail", "-c", spec["run"]], cwd=runner, env={**env, **bindings},
            text=True, capture_output=True, timeout=20,
        )

    gate = step(STEPS[2], {})
    assert gate.returncode == 0, gate.stderr
    outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
    final = step(STEPS[-1], outputs)
    return outputs, summary.read_text(), final.returncode, gate.stdout + gate.stderr


@pytest.mark.parametrize("base,cand,strict,decision,code,status", [
    ("fail", "pass", "false", "SHIP", 0, 0),
    ("pass", "fail", "false", "REJECT", 1, 1),
    ("pass", "pass", "false", "INCONCLUSIVE", 3, 0),
    ("pass", "pass", "true", "INCONCLUSIVE", 3, 3),
])
def test_cli_verdict_before_enforcement(workspace, base, cand, strict, decision, code, status):
    outputs, summary, final, log = run_action(
        workspace, baseline=f"mock:{base}", candidate=f"mock:{cand}", **{"fail-on-inconclusive": strict},
    )
    assert final == status
    assert "256 estimated calls" in log and "Proceed?" not in log
    report = workspace.resolve() / "agent-eval-report"
    assert outputs == {
        "decision": decision, "exit-code": str(code), "report-dir": str(report),
        "report-html": str(report / "report.html"), "verdict-json": str(report / "verdict.json"),
    }
    verdict = json.loads(Path(outputs["verdict-json"]).read_text())
    assert decision == verdict["decision"] and code == verdict["exit_code"]
    assert decision in Path(outputs["report-html"]).read_text()
    assert f"## agent-eval · {decision}" in summary
    assert f"| 退出码 | {code} |" in summary
    assert f"| 基线 → 候选 | mock:{base} → mock:{cand} |" in summary
    assert "| 有效盲测题数 | 24 / 24 |" in summary
    assert f"| 建议追加运行次数 | {int(code == 3)} |" in summary
    assert all(f"- {reason}" in summary for reason in verdict["reasons"])
    if decision == "SHIP":
        assert "| 通过率 | 0.00% → 100.00% |" in summary
        assert "| 通过率差值 | +100.00% |" in summary
        assert "[+100.00%, +100.00%] (aa_repeat_noise_band)" in summary
        assert "unknown 160 (100.00%)" in summary
        assert "| 每解成本变化 | — |" in summary


def test_relative_inputs_costs_uncertainty_and_literal_arguments(workspace):
    baseline = "base $(touch injected) | config.json"
    (workspace / baseline).write_text(json.dumps({
        "solved": True, "cost": 2, "tasks": {"a": [{"solved": False}, {"solved": True}]},
    }))
    (workspace / "candidate.bundle").write_text('{"solved":true,"cost":1}')
    (workspace / "tasks.json").write_text(json.dumps([
        {"id": "a", "split": "holdout"}, {"id": "b", "split": "holdout"},
    ]))
    outputs, summary, final, _ = run_action(
        workspace, baseline=baseline, candidate="candidate.bundle", suite="tasks.json", runs="1",
        **{"aa-runs": "1", "report-dir": "results/gate report"},
    )
    assert not list(workspace.parent.rglob("injected"))
    assert outputs["decision"] == "SHIP" and final == 0
    assert outputs["report-dir"] == str(workspace.resolve() / "results/gate report")
    assert "base $(touch injected) &#124; config.json → candidate.bundle" in summary
    assert "| 有效盲测题数 | 2 / 2 |" in summary
    assert "| 通过率差值 | +25.00% |" in summary
    assert "[-25.00%, +75.00%]" in summary and "| 噪声带 | 50.00% |" in summary
    assert "| 每解成本 (cost) | 2.66667 → 1 |" in summary
    assert "| 每解成本变化 | -62.50% |" in summary


def test_cli_error_never_republishes_stale_evidence(workspace):
    run_action(workspace)
    outputs, summary, final, log = run_action(workspace, runs="0")
    assert final == 2 and outputs["decision"] == "ERROR" and outputs["exit-code"] == "2"
    assert outputs["report-html"] == outputs["verdict-json"] == ""
    assert Path(outputs["error-summary"]).read_text() == summary
    assert "--runs must be positive" in log
    assert "## agent-eval · ERROR" in summary and "| 退出码 | 2 |" in summary
    assert "SHIP" not in summary and "agent-eval run exited with 2" in summary


def test_bootstrap_and_missing_blind_data(workspace):
    options = {"runs": "1", "aa-runs": "0"}
    _, summary, status, _ = run_action(workspace, **options)
    assert status == 0
    assert "| 95% 置信区间 | [+100.00%, +100.00%] (paired_task_bootstrap) |" in summary
    (workspace / "dev.json").write_text('[{"id":"t","split":"dev"}]')
    outputs, summary, status, _ = run_action(workspace, suite="dev.json", **options)
    assert status == 0 and outputs["exit-code"] == "3"
    assert "| 有效盲测题数 | 0 / 0 |" in summary
    assert "| 通过率差值 | — |" in summary and "[—, —] (unavailable)" in summary
    assert "- Missing holdout data." in summary


@pytest.mark.parametrize("path", ["..", ".", "reports/*", "out\ndecision=SHIP", "outside/subdir"])
def test_report_paths_cannot_expand_or_inject_outputs(workspace, path):
    (workspace / "outside").symlink_to(workspace.parent, target_is_directory=True)
    outputs, summary, final, _ = run_action(workspace, **{"report-dir": path})
    assert final == 2 and outputs["decision"] == "ERROR" and outputs["report-dir"] == ""
    assert "literal report subdirectory" in summary


def test_pr_create_update_and_read_only_fallback(workspace):
    token = uuid4().hex
    comments = [{"id": i, "body": "Unrelated"} for i in range(100)]
    comments[0] = {"id": 0, "body": MARKER, "user": {"login": "contributor"}}
    calls = []
    forbidden = False

    class GitHub(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self):
            calls.append((self.command, self.path))
            if self.headers.get("Authorization") != f"Bearer {token}":
                self.send_error(401)
                return
            if self.path == "/user":
                self.send_error(403)
                return
            if self.command == "GET":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(comments[:100] if "page=1" == self.path.split("&")[-1]
                                            else comments[100:]).encode())
                return
            if forbidden:
                self.send_error(403)
                return
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.command == "POST":
                comments.append({"id": 123, "user": {"login": "github-actions[bot]"}, **payload})
                self.send_response(201)
            else:
                comments[-1].update(payload)
                self.send_response(200)
            self.end_headers()

        do_GET = do_POST = do_PATCH = respond

    with ThreadingHTTPServer(("127.0.0.1", 0), GitHub) as server:
        api = f"http://127.0.0.1:{server.server_port}"
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            options = {"api": api, "event": "pull_request", "github-token": token}
            _, first, status, log = run_action(workspace, **options)
            assert status == 0 and token not in log
            assert calls[-1] == ("POST", "/repos/example/caller/issues/42/comments")
            assert comments[-1]["body"] == MARKER + "\n" + first
            _, second, status, _ = run_action(
                workspace, baseline="mock:pass", candidate="mock:fail", **options, **{"comment-on-pr": "true"},
            )
            assert status == 1 and "REJECT" in second
            assert calls[-1] == ("PATCH", "/repos/example/caller/issues/comments/123")
            assert len(comments) == 101 and comments[-1]["body"] == MARKER + "\n" + second
            forbidden = True
            outputs, summary, status, log = run_action(workspace, **options)
            assert "403" in log and "pull-requests: write" in log and token not in log
            assert status == 0 and outputs["decision"] == "SHIP" and summary == first
            calls.clear()
            for extra in ({"event": "push"}, {"comment-on-pr": "false"}, {"github-token": ""}):
                run_action(workspace, **{**options, **extra})
            assert not calls
        finally:
            server.shutdown()
            thread.join(timeout=2)
