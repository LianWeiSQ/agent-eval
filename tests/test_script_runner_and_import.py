"""Exercise the script protocol, outer Git verifier and both offline imports."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from agent_eval.attribution import attribute_trial
from agent_eval.trajectory import standard_trajectory
from agent_eval.trajectory_importer import import_trajectories

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = "examples/fixed_patch_runner.py"


def invoke(*args, stdin=""):
    return subprocess.run(
        [sys.executable, "-m", "agent_eval", *args], cwd=ROOT, text=True, encoding="utf-8",
        input=stdin, capture_output=True, timeout=45,
    )


def write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")
    return str(path)


def patch(answer):
    return ("diff --git a/calc.py b/calc.py\n--- a/calc.py\n+++ b/calc.py\n@@ -1 +1 @@\n"
            f"-answer = 0\n+answer = {answer}\n")


@pytest.fixture
def suite(tmp_path):
    repo = tmp_path / "origin"
    repo.mkdir()
    (repo / "calc.py").write_text("answer = 0\n", encoding="utf-8")
    (repo / "test_calc.py").write_text(
        "from calc import answer\ndef test_fix(): assert answer == 42\ndef test_keep(): assert answer >= 0\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@local", "commit",
                    "--no-gpg-sign", "-qm", "initial"], cwd=repo, check=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    return write(tmp_path / "suite.json", [{
        "id": "calc", "split": "holdout", "prompt": "修正计算", "base_commit": commit, "repo_path": str(repo),
        "gold_patch": "private", "test_patch": "", "test_command": "pytest -q", "private_notes": "secret",
        "fail_to_pass": ["test_calc.py::test_fix"], "pass_to_pass": ["test_calc.py::test_keep"],
    }])


def gate(tmp_path, suite, script=EXAMPLE, base="base", candidate="new", *args, stdin=""):
    return invoke("run", "--agent", f"script:{script}", "--baseline", base, "--candidate", candidate,
                  "--suite", suite, "--report", str(tmp_path / "out"), "--runs", "1",
                  "--data-dir", str(tmp_path / "data"), *args, stdin=stdin)


def verdict(tmp_path):
    return json.loads((tmp_path / "out/verdict.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("baseline,candidate,code,decision", [(1, 42, 0, "SHIP"), (42, -1, 1, "REJECT")])
def test_fixed_patch_git_gate(tmp_path, suite, baseline, candidate, code, decision):
    example = (ROOT / EXAMPLE).read_text(encoding="utf-8")
    assert len(example.splitlines()) <= 20
    assert example in (ROOT / "docs/script-runner-and-import.md").read_text(encoding="utf-8")
    base = write(tmp_path / "base.json", {"patch": patch(baseline), "variant": "old-runner"})
    new = write(tmp_path / "new.json", {"patch": patch(candidate), "variant": "new-runner"})
    p = gate(tmp_path, suite, EXAMPLE, base, new, "--yes")
    assert p.returncode == code and decision in p.stdout, (p.stdout, p.stderr)
    report = verdict(tmp_path)
    assert report["decision"] == decision
    assert report["config_diff"] == [{"key": "variant", "baseline": "old-runner", "candidate": "new-runner"}]
    html = (tmp_path / "out/report.html").read_text(encoding="utf-8")
    assert "variant</td><td>&quot;old-runner&quot;</td><td>&quot;new-runner&quot;" in html
    b, c = report["trials"]
    assert b["p2p_passed"] == 1 and c["p2p_failed"] == int(candidate < 0)
    assert (b["f2p_passed"], c["f2p_passed"]) == (int(baseline == 42), int(candidate == 42))
    assert (tmp_path / "origin/calc.py").read_text() == "answer = 0\n"
    assert not (tmp_path / "origin/trace.json").exists()


def test_preflight_and_confirmation(tmp_path, suite):
    script = tmp_path / "start.py"
    script.write_text("from pathlib import Path\nPath(__file__).with_suffix('.ran').touch()\n")
    other = tmp_path / "other.sh"
    other.write_text("exit 1\n")
    config = write(tmp_path / "a.json", {"budget": {"max_tokens": 32}})
    for name in ("", tmp_path, tmp_path / "missing.py", other):
        p = gate(tmp_path, suite, name, config, config, "--yes")
        assert p.returncode == 2 and "script" in p.stderr.lower() and "Budget" not in p.stdout
    bad = write(tmp_path / "b.json", {"budget": {"timeout_sec": 0}})
    assert gate(tmp_path, suite, script, config, bad, "--yes").returncode == 2
    p = gate(tmp_path, suite, script, config, config, "--aa-runs", "1", stdin="n\n")
    assert p.returncode == 2 and "Cancelled" in p.stderr
    assert p.stdout.index("3 estimated calls, 96 estimated tokens") < p.stdout.index("Proceed? [y/N]")
    assert not script.with_suffix(".ran").exists() and not (tmp_path / "out").exists()


def test_stdin_workspace_claims_and_turns(tmp_path, suite):
    script = tmp_path / "agent with spaces.py"
    script.write_text("""
import json, sys, tempfile
from pathlib import Path

req = json.load(sys.stdin)
assert set(req) == {"task_id", "description", "workspace", "arm", "config_path", "budget", "config"}
assert req["task_id"] == "calc" and req["description"] == "修正计算"
assert req["budget"] == {"max_steps": 3, "max_tokens": 500, "timeout_sec": 7}
assert str(Path.cwd()) == req["workspace"] and (Path.cwd() / ".git").is_dir()
assert Path(req["config_path"]).stem == req["arm"]
assert Path("calc.py").read_text() == "answer = 0\\n"
turns = [
    {"schema_version": "2.0", "usage": {"total_tokens": 3, "duration_s": 2, "cost": 0.25},
     "tool_results": [{"error_class": "guard.hook_veto"}]},
    {"schema_version": "2.1", "usage": {"input_tokens": 3, "output_tokens": 5, "duration_s": 1, "cost": 0},
     "kernel_protection": {"tool_error_classes": {"usage.invalid_args": 1},
                           "harness_config_summary": {"arm": req["arm"], "password": "never-show"}}},
]
path = Path(tempfile.gettempdir()) / "turns.jsonl"
path.write_text("".join(json.dumps(t) + "\\n" for t in turns))
print("progress")
print(json.dumps({"status": "completed", "trajectory_path": str(path), "patch": req["config"]["patch"],
                  "solved": True, "p2p_passed": 99, "failure_category": "environment"}))
""", encoding="utf-8")
    configs = [write(tmp_path / f"{arm}.json", {
        "budget": {"max_steps": 3, "max_tokens": 500, "timeout_sec": 7}, "patch": patch(answer),
    }) for arm, answer in (("baseline", 1), ("candidate", 42))]
    p = gate(tmp_path, suite, script, *configs, "--yes")
    assert p.returncode == 0, (p.stdout, p.stderr)
    report = verdict(tmp_path)
    b, c = report["trials"]
    assert not b["solved"] and b["p2p_passed"] == 1 and c["solved"]
    assert (b["tokens"], b["duration"], b["cost"]) == (11, 3, 0.25)
    assert b["failure_category"] == "harness" and b["attribution_confidence"] == "high"
    assert b["error_class_counts"] == {"guard.hook_veto": 1, "usage.invalid_args": 1}
    assert "never-show" not in json.dumps(report)


def test_wall_timeout_and_nonzero_exit(tmp_path, suite):
    script = tmp_path / "sleep.py"
    script.write_text("""
import json, sys, time
if json.load(sys.stdin)["arm"] == "candidate":
    time.sleep(60)
print('{"status":"completed","solved":true}')
sys.exit(7)
""")
    config = write(tmp_path / "limits.json", {"budget": {"timeout_sec": 0.3}})
    p = gate(tmp_path, suite, script, "base", config, "--yes")
    assert p.returncode == 3, (p.stdout, p.stderr)
    b, c = verdict(tmp_path)["trials"]
    assert not b["solved"] and b["runner_exit_code"] == 7 and "code 7" in b["runner_error"]
    assert c["runner_status"] == "timeout" and c["env_failure"] and not c["solved"]
    assert c["failure_category"] == "environment" and c["error_class_counts"] == {"env.timeout": 1}


def test_terminal_timeout_evidence_and_failed_run_with_passing_patch(tmp_path, suite):
    script = tmp_path / "reported.py"
    script.write_text("""
import json, sys
from pathlib import Path
req = json.load(sys.stdin)
if req["arm"] == "baseline":
    trace = {"tool_results": [{"error_class": "env.timeout"}],
             "kernel_protection": {"tool_error_classes": {"env.timeout": 1}}}
    Path("trial.json").write_text(json.dumps(trace))
    print(json.dumps({"status": "timeout", "trajectory_path": "trial.json"}))
else:
    Path("calc.py").write_text("answer = 42\\n")
    print(json.dumps({"status": "failed", "tokens": 77, "cost": 0.25, "duration_sec": 0.5,
                      "error": "closeout failed", "solved": True}, indent=2))
""")
    p = gate(tmp_path, suite, script, "base", "new", "--yes")
    assert p.returncode == 3
    b, c = verdict(tmp_path)["trials"]
    assert b["env_failure"] and b["error_class_counts"] == {"env.timeout": 1}
    assert (c["tokens"], c["cost"], c["duration"]) == (77, 0.25, 0.5)
    assert c["f2p_passed"] == c["p2p_passed"] == 1
    assert not c["solved"] and c["runner_error"] == "closeout failed"


@pytest.mark.skipif(os.name != "posix", reason="POSIX executable runner")
def test_executable_and_bad_stdout(tmp_path, suite):
    script = tmp_path / "runner.sh"
    script.write_text("#!/bin/sh\necho 'bad stdout'\n")
    script.chmod(0o700)
    p = gate(tmp_path, suite, script, stdin="yes\n")
    assert p.returncode == 3
    assert all(not t["solved"] and "JSON" in t["runner_error"] for t in verdict(tmp_path)["trials"])


def test_credential_trajectory_rejected_even_through_symlink(tmp_path, suite):
    script = tmp_path / "bad_path.py"
    script.write_text("""
import json
from pathlib import Path
fake = Path("auth.json")
fake.write_text('{"usage":{"total_tokens":12345}}')
Path("alias.json").symlink_to(fake)
print(json.dumps({"status":"completed","trajectory_path":"alias.json"}))
""")
    assert gate(tmp_path, suite, script, stdin="y\n").returncode == 3
    assert all(t["runner_status"] == "error" and t["tokens"] == 0 for t in verdict(tmp_path)["trials"])


def convert(tmp_path, raw, fmt="auto"):
    source, target = tmp_path / "input", tmp_path / "sub/out.jsonl"
    source.write_text(raw, encoding="utf-8")
    p = invoke("import-trajectories", "--input", source, "--output", target, "--format", fmt)
    assert p.returncode == 0, p.stderr
    rows = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
    assert f"Imported {len(rows)} StandardTrajectory 2.1" in p.stdout
    for row in rows:
        assert row["schema_version"] == "2.1"
        attribute_trial({"solved": False}, standard_trajectory(row.copy()))
    return rows, p.stdout


def test_otlp_trace_order_timing_and_mapping(tmp_path):
    def attrs(**values):
        return [{"key": k, "value": {"intValue" if isinstance(v, int) else "stringValue": str(v)}}
                for k, v in values.items()]

    tool = {
        "traceId": "trace-a", "name": "execute_tool", "startTimeUnixNano": "2000000000",
        "endTimeUnixNano": "2250000000", "status": {"code": 2},
        "attributes": attrs(**{"gen_ai.tool.name": "read", "gen_ai.tool.call.id": "call-1",
                               "error.type": "env.network"}),
    }
    model = {
        "traceId": "trace-a", "startTimeUnixNano": "1000000000", "endTimeUnixNano": "3000000000",
        "attributes": attrs(**{"gen_ai.request.model": "small", "gen_ai.operation.name": "chat",
                               "gen_ai.usage.prompt_tokens": 11, "gen_ai.usage.completion_tokens": 7}),
    }
    doc = {"resourceSpans": [{"resource": {"attributes": attrs(**{"gen_ai.system": "demo"})},
                              "scopeSpans": [{"spans": [tool, model, dict(model, traceId="trace-b")]}]}]}
    (row, second), stdout = convert(tmp_path, json.dumps(doc))
    assert (row["session_id"], second["session_id"]) == ("trace-a", "trace-b")
    assert (row["provider"], row["model_id"]) == ("demo", "small")
    assert row["usage"]["duration_s"] == 2 and row["usage"]["total_tokens"] == 18
    chat, read = row["steps"]
    assert chat["operation"] == "chat" and read["tool_call_id"] == "call-1"
    assert read["error_class"] == "env.network" and read["duration_ms"] == 250
    assert row["tool_results"][0]["error_class"] == "env.network"
    assert attribute_trial({"solved": False}, row).category == "environment"
    assert row["kernel_protection"] == {"harness_config_sha256": "", "harness_config_summary": {},
                                        "tool_error_classes": {"env.network": 1}}
    assert "Mapping" in stdout and "Unmapped" in stdout and "kernel_protection.harness_config_sha256" in stdout
    assert "kernel_protection.harness_config_summary" in stdout


@pytest.mark.parametrize("fmt", ["auto", "otel"])
def test_flat_span_and_event(tmp_path, fmt):
    span = {
        "traceId": "tr", "name": "chat", "attributes": {
            "gen_ai.provider.name": "demo", "gen_ai.response.model": "small",
            "gen_ai.usage.input_tokens": 9, "gen_ai.usage.output_tokens": 0,
        },
        "events": [{"name": "gen_ai.tool", "attributes": {"gen_ai.tool.name": "edit",
                    "gen_ai.tool.call.id": "e", "error.type": "env.not_a_class"}}],
    }
    (row,), stdout = convert(tmp_path, json.dumps(span if fmt == "auto" else [span]), fmt)
    assert row["usage"]["total_tokens"] == 9 and row["usage"]["duration_s"] is None
    assert row["provider"] == "demo" and row["model_id"] == "small"
    assert row["kernel_protection"]["tool_error_classes"] == {"unknown": 1}
    assert "unknown" in stdout and "env.not_a_class" not in json.dumps(row)


def test_jsonl_messages_steps_and_events(tmp_path):
    raw = "\n".join(json.dumps(row) for row in [
        {"session_id": "s", "messages": [{"role": "assistant", "content": "checking", "tool_calls": [
            {"id": "e", "type": "function", "function": {"name": "edit", "arguments": '{"password":"hidden"}'}}
        ]}], "tokens": 12, "duration": 0.1},
        {"session_id": "s", "type": "tool_result", "call_id": "e", "error_class": "usage.invalid_args",
         "output": "bad arguments"},
        {"session_id": "s", "steps": [{"kind": "tool_call", "tool_name": "read", "call_id": "r"}],
         "tool_results": [{"call_id": "r", "error_class": "guard.policy_block"}], "status": "failed",
         "usage": {"prompt_tokens": 4, "completion_tokens": 3}, "duration": 0.4},
        {"task_id": "other", "messages": [{"role": "assistant", "content": "done"}]},
    ])
    (row, empty), stdout = convert(tmp_path, raw)
    assert row["usage"]["total_tokens"] == 19 and row["usage"]["duration_s"] == 0.5
    assert row["usage"]["tool_calls"] == 2 and row["steps"][1]["output"] == "bad arguments"
    assert "hidden" not in json.dumps(row)
    assert attribute_trial({"solved": False}, row).category == "harness"
    assert empty["task_id"] == "other" and empty["usage"]["total_tokens"] is None
    assert "usage.total_tokens" in stdout


def test_jsonl_separate_turns_and_nested_usage(tmp_path):
    message = {"role": "assistant", "content": "done", "usage": {"input_tokens": 5, "output_tokens": 2}}
    raw = "\n".join(json.dumps({"session_id": "s", "messages": [message], **turn}) for turn in [
        {"turn_id": "1", "tokens": 7, "status": "completed"},
        {"turn_id": "2", "duration_ms": 500, "status": "timeout"},
    ])
    (first, second), _ = convert(tmp_path, raw, "jsonl")
    assert (first["turn_id"], second["turn_id"]) == ("1", "2")
    assert first["usage"]["total_tokens"] == second["usage"]["total_tokens"] == 7
    assert second["usage"]["duration_s"] == 0.5
    assert attribute_trial({"solved": False}, [first, second]).env_failure


@pytest.mark.parametrize("bad", ["", "{}", "[]", '{"resourceSpans": [null]}',
                                 '{"tool_results":[{"function":"private-invalid"}]}',
                                 '{"task_id":"t"}\nprivate-invalid', '{"steps":"private-invalid"}'])
def test_invalid_input_is_atomic_and_sanitized(tmp_path, bad):
    source, target = tmp_path / "input", tmp_path / "output"
    source.write_text(bad)
    target.write_text("previous")
    p = invoke("import-trajectories", "--input", source, "--output", target)
    assert p.returncode == 2 and p.stderr and "Traceback" not in p.stderr and "private-invalid" not in p.stderr
    assert target.read_text() == "previous"


def test_explicit_jsonl_import_preserves_provided_config(tmp_path):
    source, target = tmp_path / "in", tmp_path / "out"
    write(source, {"task_id": "a", "tokens": {"input": 5, "output": 8}, "kernel_protection": {
        "harness_config_sha256": "a" * 64, "harness_config_summary": {"steps": 3, "secret": "hidden"}}})
    import_trajectories(source, target, "jsonl")
    row = json.loads(target.read_text())
    assert row["usage"]["total_tokens"] == 13
    assert row["kernel_protection"]["harness_config_sha256"] == "a" * 64
    assert row["kernel_protection"]["harness_config_summary"] == {"steps": 3, "secret": "[REDACTED]"}
    assert invoke("import-trajectories", "--in", source, "--output", target).returncode == 2
