"""Contracts and real-process regressions for the OpenHarness adapter."""
from __future__ import annotations

import json
import os
import re
import subprocess
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

import pytest

from agent_eval import engine_adapters, openharness_driver as driver
from agent_eval.common import EvalError, redact
from agent_eval.engine_adapters import AdapterUnavailableError, OpenHarnessAdapter, get_engine_adapter
from scripts.smoke_openharness_m1 import make_task, mock_openai, run_smoke


def test_discovery_and_unavailable_error(tmp_path, monkeypatch):
    adapter = get_engine_adapter("openharness")
    assert isinstance(adapter, OpenHarnessAdapter)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("OPENHARNESS_BIN", raising=False)
    assert adapter.probe_health()["ready"] is False
    with pytest.raises(AdapterUnavailableError, match="OPENHARNESS_BIN") as error:
        adapter.execute_git_task(snapshot={}, task={}, data_dir=tmp_path, cancel_event=threading.Event())
    assert error.value.code == "engine_unavailable"
    for name in ("openharness", "pinned"):
        binary = tmp_path / name
        binary.write_text("#!/bin/sh\necho test-version\n")
        binary.chmod(0o755)
    assert driver.find_binary() == str(tmp_path / "openharness")
    monkeypatch.setenv("OPENHARNESS_BIN", str(tmp_path / "pinned"))
    assert adapter.probe_health() == {
        "engine_type": "openharness", "binary_path": str(tmp_path / "pinned"),
        "version": "test-version", "ready": True, "message": "test-version",
    }


def test_profiles_keep_equal_budgets_and_distinct_guards():
    snapshot = {"budget": {"max_steps": 17}, "model_id": "openai/example"}
    assert driver.resolve_profile({}) == "G1"
    assert driver.resolve_profile({"profile": "bare_loop"}) == "G0"
    assert driver.resolve_profile({"mode": "hard_guard"}) == "G1"
    assert driver.resolve_profile({"experience_pack_path": "pack"}) == "G2"
    bare, guarded, pack = [driver.session_options(name, {}, snapshot) for name in ("G0", "G1", "G2")]
    assert guarded == pack
    assert guarded["model"] == "example"
    assert guarded["max_steps"] == bare["max_steps"] == 17
    assert guarded["permission_ruleset"] == bare["permission_ruleset"] == "none"
    for key, expected in {
        "fold_max_bytes": 16384, "fold_max_lines": 200, "context_token_budget": 128_000,
        "compaction_high_watermark_tokens": 128_000, "compaction_low_watermark_tokens": 80_000,
        "repeat_call_threshold": 3, "inspection_loop_threshold": 8,
    }.items():
        assert bare[key] > guarded[key] == expected
    assert bare["remaining_step_warn_threshold"] == 0 < guarded["remaining_step_warn_threshold"]
    assert bare["check_git_hygiene"] is False and guarded["check_git_hygiene"] is True
    assert driver.session_options("G1", {"context_token_budget": 12000}, {})["context_token_budget"] == 12000
    for config in ({"profile": "G9"}, {"profile": "G0", "experience_pack_path": "pack"}):
        with pytest.raises(EvalError) as exc:
            driver.resolve_profile(config)
        assert exc.value.code == "invalid_config"


def test_coding_session_options_and_snapshot_precedence():
    for profile in ("G0", "G1", "G2"):
        options = driver.session_options(profile, {}, {})
        assert options["max_steps"] == 48 and options["max_output_tokens"] == 16_384
        assert options["allow_test_file_edits"] is False
        assert not {"thinking", "reasoning_effort", "temperature", "preset", "max_tokens"} & options.keys()

    overrides = {
        "max_steps": 9, "thinking": {"type": "enabled", "budget_tokens": 2048},
        "reasoning_effort": "high", "temperature": 0, "check_git_hygiene": False,
        "allow_test_file_edits": True, "system_prompt": "Keep the patch small.", "preset": "coding-sandbox",
        "compaction_high_watermark_tokens": 60_000, "compaction_low_watermark_tokens": 40_000,
    }
    snapshot = {
        "budget": {"max_steps": 17}, "extra_config": {"temperature": 1, "max_output_tokens": 4096},
        "config": {"max_tokens": 8192, "max_steps": 12}, **overrides,
    }
    config = driver.snapshot_config(snapshot, {"max_steps": 4})
    options = driver.session_options("G1", config, snapshot)
    assert overrides.items() <= options.items()
    assert options["max_output_tokens"] == 8192 and "max_tokens" not in options
    assert driver.session_options("G1", {"max_steps": 12}, snapshot)["max_steps"] == 12
    assert driver.session_options("G1", {"max_tokens": 321}, {})["max_output_tokens"] == 321
    bare = driver.session_options("G0", {"max_output_tokens": 512, "max_tokens": 32,
                                        "check_git_hygiene": True, "thinking": False}, {})
    assert bare["check_git_hygiene"] is True and bare["thinking"] is False
    assert bare["max_output_tokens"] == 512


def test_high_override_drops_only_the_default_low_watermark():
    options = driver.session_options("G1", {"compaction_high_watermark_tokens": 64_000}, {})
    assert options["context_token_budget"] == 128_000
    assert options["compaction_high_watermark_tokens"] == 64_000
    assert "compaction_low_watermark_tokens" not in options


@pytest.mark.parametrize("config,snapshot", [
    ({"context_token_budget": 32_000}, {}),
    ({"context_budget": 32_000}, {}),
    ({}, {"context_budget": 32_000}),
    ({}, {"budget": {"context_token_budget": 32_000}}),
    ({}, {"config": {"context_token_budget": 32_000}}),
])
def test_budget_override_drops_default_watermarks(config, snapshot):
    options = driver.session_options("G1", config, snapshot)
    assert options["context_token_budget"] == 32_000
    assert "context_budget" not in options
    assert "compaction_high_watermark_tokens" not in options
    assert "compaction_low_watermark_tokens" not in options


def test_pack_budget_keeps_only_explicit_watermarks(tmp_path):
    (tmp_path / ".openharness.toml").write_text("context_budget = 32000\n")
    config = {}
    driver.configure_experience(tmp_path, "G2", config)
    options = driver.session_options("G2", config, {})
    assert options["context_token_budget"] == 32_000
    assert "compaction_high_watermark_tokens" not in options
    assert "compaction_low_watermark_tokens" not in options
    config["compaction_low_watermark_tokens"] = 16_000
    options = driver.session_options("G2", config, {})
    assert "compaction_high_watermark_tokens" not in options
    assert options["compaction_low_watermark_tokens"] == 16_000


def test_staged_pack_cleanup_restores_base_and_preserves_source_patch(tmp_path):
    repo, pack = tmp_path / "repo", tmp_path / "pack"
    make_task(repo)
    (pack / ".openharness").mkdir(parents=True)
    (pack / ".openharness.toml").write_text("context_budget = 12345\n")
    (pack / ".openharness/experiences.jsonl").write_text('{"id":"exp-1"}\n')

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True)

    original = repo / ".openharness.toml"
    original.write_text('preset = "repo-doctor"\n')
    git("add", "-f", original.name)
    git("-c", "user.name=test", "-c", "user.email=test@localhost", "commit", "--no-gpg-sign", "-qm", "config")
    with driver.trial_files(repo, None):
        assert not original.exists()
    with pytest.raises(RuntimeError, match="interrupted"):
        with driver.trial_files(repo, pack):
            assert original.read_text() == "context_budget = 12345\n"
            assert (repo / ".openharness/experiences.jsonl").read_text() == '{"id":"exp-1"}\n'
            (repo / "calc.py").write_text("def add(a, b): return a + b\n")
            git("add", "-f", ".openharness", ".openharness.toml", "calc.py")
            raise RuntimeError("interrupted")
    assert original.read_text() == 'preset = "repo-doctor"\n'
    assert not (repo / ".openharness").exists()
    assert git("status", "--porcelain").splitlines() == ["M  calc.py"]
    assert ".openharness" not in git("diff", "HEAD")
    assert "+def add" in git("diff", "HEAD")


def test_pack_never_writes_through_repository_symlinks(tmp_path):
    repo = tmp_path / "repo"
    make_task(repo)
    (repo / ".openharness").symlink_to(tmp_path, target_is_directory=True)
    pack = tmp_path / "pack.jsonl"
    pack.write_text("{}\n")
    with driver.trial_files(repo, pack):
        assert (repo / ".openharness/experiences.jsonl").is_file()
        assert not (tmp_path / "experiences.jsonl").exists()
    assert (repo / ".openharness").is_symlink()
    with pytest.raises(EvalError, match="Missing"):
        with driver.trial_files(repo, tmp_path / "missing"):
            pytest.fail("Missing pack should fail before startup")
    assert (repo / ".openharness").is_symlink()


def test_minimal_env_and_approval_scope(tmp_path, monkeypatch):
    for key in ("OPENAI_API_KEY", "OPENHARNESS_API_KEY", "LANGFUSE_SECRET_KEY", "GH_TOKEN"):
        monkeypatch.setenv(key, uuid4().hex)
    env = driver.trial_env(tmp_path, tmp_path, "trial-42", {"base_url": "http://127.0.0.1"}, True)
    assert env["OPENHARNESS_TRACE_ID"] == env["LANGFUSE_TRACE_ID"] == "trial-42"
    assert env["LANGFUSE_SECRET_KEY"] == os.environ["LANGFUSE_SECRET_KEY"]
    assert not {"OPENAI_API_KEY", "OPENHARNESS_API_KEY", "GH_TOKEN"} & env.keys()
    other = driver.trial_env(tmp_path, tmp_path, "trial-43", {"provider": "openai"}, False)
    assert other["OPENAI_API_KEY"] == os.environ["OPENAI_API_KEY"]
    assert "LANGFUSE_SECRET_KEY" not in other
    assert env["OPENHARNESS_SERVER_TOKEN"] != other["OPENHARNESS_SERVER_TOKEN"]


@pytest.mark.parametrize("command", [
    "python -m pytest -q", "pytest && echo extra", "pytest -k 'TestFoo' -q",
    'pytest -k "test_a or test_b"', 'python -c "import sys; print(1)"',
    "python3 - <<'PY'\nprint(1)\nPY", "pytest -k 'test_sum' && python -c 'print(1)'",
    "git status && git diff --check", "pytest -q | tail -n 20", "python repro.py; pytest -q",
    "ls; pwd; find . -name '*.py' | wc -l", "rg -n test_sum | head", "sed -n '1,10p' calc.py",
    "git log -1 && git show HEAD && git checkout -- calc.py", "rm -f repro.py", "bash -c 'pytest -q'",
    "python -c 'import math; print(math.pi)'",
    "pytest -k 'http' -q",
    "python -c \"from urllib.parse import urlsplit; print(urlsplit('http://example.com/a'))\"",
    "python -c \"assert url == 'https://docs.python.org'\"",
    "rg -n 'https://' sphinx/",
])
def test_sandbox_allows_local_verification(command):
    assert driver._approve({"tool_name": "bash", "input": {"command": command}})


@pytest.mark.parametrize("command", [
    "curl http://example.invalid", "pytest && wget example.invalid", "cat calc.py | nc host 80",
    "http https://example.com", "https example.com/api", "pytest && /usr/bin/http example.com",
    "ssh host", "scp file host:", "rsync src dst", "git push", "git -C . fetch",
    "git pull", "git clone repo", "git remote -v", "python -m pip install foo", "uv pip install foo",
    "npm install foo", "pip3 -q install foo", "brew install foo", "sudo ls", "mount disk", "shutdown now",
    "osascript -e x", "git reset HEAD --hard", "python -c \"open('../file').read()\"",
    "chmod 0777 file", "dd if=src of=dest", "kill -9 -1", "rm -rf /", "rm -rf ..", "rm -r '../other'",
    "rm -rf /tmp/other && echo done", "rm -rf ~", "cd ..; pwd", "cat ~/.ssh/id_rsa", "ls ~/.aws",
    "cat ~/.pi/agent/*", "ls ~/.claude", "ls ~/.gnupg", "cat /etc/shadow", "cat /etc/passwd",
    "git commit -m x", "git reset --hard HEAD", "git rebase main", "git config --global user.name x",
    "echo x > .git/hooks/pre-commit", "echo x >> .git/config", "sh", " bash ", "/bin/zsh", "fish",
    "pytest; dash", "python3 - <<'PY'\nprint(open('/etc/shadow').read())\nPY",
])
def test_sandbox_denies_unsafe_commands(command):
    assert not driver._approve({"tool_name": "bash", "input": {"command": command}})


def test_sandbox_validates_approval_input():
    for command in (None, [], 42, "", " \n", "ls\0pwd", "x" * 16_385):
        assert not driver._approve({"tool_name": "bash", "input": {"command": command}})
    assert driver._approve({"tool_name": "bash", "input": {"command": "x" * 16_384}})
    assert not driver._approve({"tool_name": "bash", "input": "ls"})
    assert not driver._approve({"tool_name": "other", "input": {"command": "ls"}})


def test_trajectory_preserves_kernel_usage_and_pairs_tools_by_id():
    protection = {
        "lease_fencing_token": 7, "compaction_runs": 4, "compacted_tokens_saved": 81,
        "redacted_secrets_count": 3, "effect_receipt_hits": 2, "failover_used": True,
    }
    usage = {
        "input_tokens": 110, "output_tokens": 21, "reasoning_tokens": 9, "cached_input_tokens": 11,
        "cache_creation_input_tokens": 5, "uncached_input_tokens": 94, "cost": 0.25, "latency_ms": 83,
    }
    turn = {
        "turn_id": "t", "status": "incomplete", "stop_reason": "step_budget_exhausted",
        "kernel_protection": protection, "steps": 2, "tool_calls": 2, "usage": usage,
    }
    session = {
        "session_id": "s", "artifacts": [{"artifact_id": "a", "lines": 300}],
        "messages": [
            {"role": "assistant", "content": "Checking", "metadata": {"tool_calls": [
                {"call_id": "r", "name": "read", "input": {"file_path": "a.py"}},
                {"call_id": "b", "name": "bash", "input": {"command": "pytest -q", "password": "sensitive"}},
            ]}},
            {"role": "tool", "tool_call_id": "b", "content": "[TOOL OUTPUT FOLDED]"},
            {"role": "tool", "tool_call_id": "r", "content": "folded", "metadata": {"artifact_id": "a"}},
        ],
    }
    traj = driver.trajectory_from_turn(
        turn, session, snapshot={"version": "v1", "model_id": "example"}, task_id="add",
        profile="G1", tool_events={(1, "b"): {"duration_ms": 22, "is_error": True}},
        trial_id="trial-1", trace_id="trace-1", duration_s=1.2,
    )
    assert traj["schema_version"] == "2.0" and traj["engine_type"] == "openharness"
    assert traj["ran_tests"] and traj["commands"] == ["pytest -q"]
    assert "sensitive" not in json.dumps(traj)
    assert traj["steps"][1]["output"] == "folded"
    assert traj["steps"][2]["is_error"] and traj["steps"][2]["duration_ms"] == 22
    assert usage.items() <= traj["usage"].items()
    assert traj["usage"]["total_tokens"] == 131
    assert traj["usage"]["turns"] == 2 and traj["usage"]["cache_read_tokens"] == 11
    kernel = traj["metadata"]["openharness_kernel"]
    assert protection.items() <= kernel.items()
    assert kernel["artifacts"] == session["artifacts"]
    assert kernel["stop_reason"] == "step_budget_exhausted"
    assert kernel["status"] == "incomplete" and kernel["reasoning_tokens"] == 9
    assert redact(kernel)["lease_fencing_value"] == 7


@pytest.fixture
def real_sidecar(monkeypatch):
    """Observe actual PIDs without relying on a machine-wide process name search."""
    try:
        binary = driver.find_binary()
    except AdapterUnavailableError:
        if os.getenv("OPENHARNESS_BIN"):
            pytest.fail("Configured OPENHARNESS_BIN is unavailable")
        pytest.skip("Install openharness or set OPENHARNESS_BIN for real sidecar tests")

    processes = []
    popen = subprocess.Popen

    def observe(cmd, *args, **kwargs):
        proc = popen(cmd, *args, **kwargs)
        if binary in cmd and "--session-root" in cmd:
            processes.append((proc, Path(cmd[cmd.index("--workspace") + 1]), Path(cmd[cmd.index("--session-root") + 1])))
        return proc

    monkeypatch.setattr(subprocess, "Popen", observe)
    yield binary
    assert len(processes) == 1
    proc, workspace, sessions = processes[0]
    assert not sessions.is_relative_to(workspace)
    assert not sessions.parent.exists() and not workspace.exists()
    assert proc.returncode is not None
    with pytest.raises(ProcessLookupError):
        os.killpg(proc.pid, 0)


def _completion(tool=None, args=None, *, reasoning=None, tokens=0, finish="stop"):
    message = {"role": "assistant", "content": "DONE" if finish == "stop" else "partial"}
    if reasoning:
        message["reasoning_content"] = reasoning
    if tool:
        finish = "tool_calls"
        message.update(content="", tool_calls=[{
            "id": "call_1", "type": "function", "function": {"name": tool, "arguments": json.dumps(args)},
        }])
    return {
        "choices": [{"message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 30, "completion_tokens": 20,
                  "completion_tokens_details": {"reasoning_tokens": tokens}},
    }


def _deepseek_trial(tmp_path, task, responses, **config):
    """Exercise the native sidecar with a scripted, credential-free chat endpoint."""
    bodies = []

    class DeepSeek(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            index = len(bodies)
            bodies.append(self.rfile.read(int(self.headers["Content-Length"])).decode())
            if self.path != "/v1/chat/completions" or self.headers.get("Authorization") or index >= len(responses):
                self.send_error(400)
                return
            body = json.dumps(responses[index]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), DeepSeek) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            snapshot = {
                "model_id": "deepseek/local-mock", "budget": {"timeout_s": 20},
                "config": {**config, "base_url": f"http://127.0.0.1:{server.server_port}/v1",
                           "wire_api": "chat_completions", "langfuse": False},
            }
            result = OpenHarnessAdapter().execute_git_task(
                snapshot=snapshot, task=task, data_dir=tmp_path, cancel_event=threading.Event(),
            )
        finally:
            server.shutdown()
            thread.join()
    assert len(bodies) == len(responses)
    return result, bodies


@pytest.mark.parametrize("overrides", [
    {"compaction_high_watermark_tokens": 64_000}, {"context_token_budget": 32_000},
])
def test_real_sidecar_budget_overrides(tmp_path, real_sidecar, monkeypatch, overrides):
    request = driver._Sidecar.request
    statuses = []

    @contextmanager
    def observe(self, path, body=None, **kwargs):
        with request(self, path, body, **kwargs) as response:
            if path == "/v1/sessions":
                assert "compaction_low_watermark_tokens" not in body
                high = "compaction_high_watermark_tokens"
                assert body.get(high) == overrides.get(high)
                statuses.append(response.status)
            elif path.startswith("/v1/sessions/") and body is None:
                statuses.append(response.status)
            yield response

    monkeypatch.setattr(driver._Sidecar, "request", observe)
    result, _ = _deepseek_trial(tmp_path, make_task(tmp_path / "source"), [_completion()], **overrides)
    assert statuses == [201, 200]  # POST creates the session, GET reads it after the turn.
    kernel = result["trajectory"]["metadata"]["openharness_kernel"]
    assert kernel["status"] == kernel["stop_reason"] == "completed"
    assert kernel["context_token_budget"] == overrides.get("context_token_budget", 128_000)


def _wire_tools(body):
    # Compare the exact array on the wire, including order, whitespace and escaping.
    start = re.search(r'"tools"\s*:\s*(?=\[)', body).end()
    tools, end = json.JSONDecoder().raw_decode(body, start)
    assert tools
    return body[start:end].encode()


def test_deepseek_reasoning_replay_and_bash_timeout(tmp_path, real_sidecar):
    repo = tmp_path / "source"
    task = make_task(repo)
    # Ensure the selected test passes and takes longer than 120 ms even on a warm machine.
    (repo / "calc.py").write_text("import time\ndef add(a, b):\n    time.sleep(0.25)\n    return a + b\n")
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@localhost",
                    "commit", "--no-gpg-sign", "-qam", "Slow passing addition"], cwd=repo, check=True)
    task["base_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    command = "pytest -k 'test_sum' && python -c 'print(1)'"
    reasoning = "Run the focused test.\nThen verify the interpreter."
    result, (first, second) = _deepseek_trial(tmp_path, task, [
        _completion("bash", {"command": command, "timeout": 120}, reasoning=reasoning, tokens=13),
        _completion(tokens=3),
    ])
    assert _wire_tools(first) == _wire_tools(second)
    for body in (first, second):
        payload = json.loads(body)
        assert "thinking" not in payload and "max_output_tokens" not in payload
        assert payload["max_tokens"] == 16_384 and payload["stream"] is False
    assistant, = [m for m in json.loads(second)["messages"] if m["role"] == "assistant"]
    assert assistant["reasoning_content"] == reasoning
    trajectory = result["trajectory"]
    assert trajectory["schema_version"] == "2.0" and trajectory["final_text"] == "DONE"
    assert trajectory["commands"] == [command] and trajectory["ran_tests"]
    tool, = [s for s in trajectory["steps"] if s["kind"] == "tool_call"]
    assert not tool["is_error"] and "1 passed" in tool["output"]
    assert tool["output"].splitlines()[-1] == "1"
    kernel = trajectory["metadata"]["openharness_kernel"]
    assert trajectory["usage"]["reasoning_tokens"] == kernel["reasoning_tokens"] == 16
    assert kernel["status"] == kernel["stop_reason"] == "completed"
    assert result["pre_submit_checks"] == []


def test_deepseek_budget_closeout_keeps_tools(tmp_path, real_sidecar):
    result, (first, last) = _deepseek_trial(tmp_path, make_task(tmp_path / "source"), [
        _completion("read", {"file_path": "calc.py"}), _completion(),
    ], max_steps=2, thinking=True, temperature=0, reasoning_effort="high", max_tokens=4096)
    assert _wire_tools(first) == _wire_tools(last)
    assert json.loads(first)["tool_choice"] == "auto" and json.loads(last)["tool_choice"] == "none"
    for body in (first, last):
        payload = json.loads(body)
        assert payload["thinking"] == {"type": "enabled"} and payload["reasoning_effort"] == "high"
        assert payload["temperature"] == 0 and payload["max_tokens"] == 4096
    kernel = result["trajectory"]["metadata"]["openharness_kernel"]
    assert kernel["status"] == "completed" and kernel["guard_metrics"]["budget_exhausted"]
    assert kernel["stop_reason"] == result["attempts_meta"][0]["stop_reason"] == "step_budget_exhausted"


def test_deepseek_repeated_truncation_is_incomplete(tmp_path, real_sidecar):
    result, bodies = _deepseek_trial(tmp_path, make_task(tmp_path / "source"), [_completion(finish="length")] * 3)
    assert "[OUTPUT TRUNCATED]" in bodies[1]
    kernel = result["trajectory"]["metadata"]["openharness_kernel"]
    assert kernel["status"] == "incomplete" and kernel["stop_reason"] == "output_truncated"
    assert result["attempts_meta"][0]["exit_code"] != 0
    assert [w["code"] for w in kernel["warnings"]] == ["output_truncated"] * 3
    assert result["pre_submit_checks"] == []


@pytest.mark.parametrize("filename,metric", [
    ("repro.py", "untracked_temp_files"), ("test_calc.py", "modified_test_files"),
])
def test_deepseek_handover_warning_is_advisory_and_once(tmp_path, real_sidecar, filename, metric):
    result, bodies = _deepseek_trial(tmp_path, make_task(tmp_path / "source"), [
        _completion("bash", {"command": f"echo '# scratch' >> {filename}"}), _completion(), _completion(),
    ])
    assert "[HANDOVER HYGIENE CHECK]" not in bodies[1] and "[HANDOVER HYGIENE CHECK]" in bodies[2]
    kernel = result["trajectory"]["metadata"]["openharness_kernel"]
    assert kernel["status"] == kernel["stop_reason"] == "completed"
    warning, = [w for w in kernel["warnings"] if w["code"] == "handover_hygiene_warning"]
    assert warning["metrics"][metric] == [filename]
    checks, = result["pre_submit_checks"]
    assert checks["handover_hygiene_warning"] == {
        "ok": False, "detail": warning["message"], "metrics": warning["metrics"],
    }


@pytest.mark.parametrize("filename,options", [
    ("repro.py", {"profile": "G0"}), ("test_calc.py", {"allow_test_file_edits": True}),
])
def test_deepseek_handover_respects_exemptions(tmp_path, real_sidecar, filename, options):
    result, _ = _deepseek_trial(tmp_path, make_task(tmp_path / "source"), [
        _completion("bash", {"command": f"echo '# scratch' >> {filename}"}), _completion(),
    ], **options)
    assert filename in result["untracked_files"] or filename in result["model_patch"]
    assert result["pre_submit_checks"] == []
    assert result["trajectory"]["metadata"]["openharness_kernel"]["stop_reason"] == "completed"


@pytest.mark.parametrize("profile", ["G0", "G1"])
def test_real_sidecar_repairs_git_task_and_verifier_grades_patch(profile, real_sidecar, monkeypatch):
    extract = engine_adapters.extract_git_diff_head
    observed = []

    def inspect(workspace):
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=workspace, text=True)
        assert ".openharness" not in status
        assert " M calc.py" in status
        observed.append(workspace)
        return extract(workspace)

    monkeypatch.setattr(engine_adapters, "extract_git_diff_head", inspect)
    monkeypatch.setenv("OPENAI_API_KEY", uuid4().hex)
    result = run_smoke(profile)
    assert len(observed) == 1 and not observed[0].exists()
    assert "+    return a + b" in result["model_patch"]
    traj = result["trajectory"]
    kernel = traj["metadata"]["openharness_kernel"]
    assert kernel["profile"] == profile and kernel["lease_fencing_token"] == 1
    assert kernel["stop_reason"] == "completed" and traj["final_text"] == "DONE"
    assert result["pre_submit_checks"] == []
    assert traj["metadata"]["trace_id"] == traj["metadata"]["trial_id"] == f"smoke-{profile}"
    assert traj["ran_tests"] and traj["usage"]["tool_counts"] == {"read": 2, "bash": 2, "write": 1}
    assert traj["usage"]["turns"] == 6 and traj["usage"]["total_tokens"] == 96
    assert traj["usage"]["cached_input_tokens"] == 18 and traj["usage"]["reasoning_tokens"] == 6
    assert traj["steps"][1]["is_error"] and not traj["steps"][4]["is_error"]
    log = traj["steps"][2]
    assert log["metadata"]["folded"] == (profile == "G1")
    if profile == "G1":
        artifact, = kernel["artifacts"]
        assert artifact["bytes"] > 16384 and artifact["lines"] > 200
        assert artifact["artifact_id"] in log["output"]
    else:
        assert len(log["output"]) > 16384 and kernel["artifacts"] == []


def test_real_sidecar_g2_and_trace_correlation(tmp_path, real_sidecar, monkeypatch):
    events = []

    class Collector(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path != "/api/public/ingestion":
                self.send_error(400)
                return
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            events.extend(payload["batch"])
            self.send_response(200)
            self.end_headers()

    task = make_task(tmp_path / "original")
    task["trial_id"] = "trial-42"
    pack = tmp_path / "pack"
    (pack / ".openharness").mkdir(parents=True)
    (pack / ".openharness.toml").write_text("context_budget = 29000\n")
    (pack / ".openharness/experiences.jsonl").write_text('{"id":"sample"}\n')
    with ThreadingHTTPServer(("127.0.0.1", 0), Collector) as collector, mock_openai() as (url, requests):
        monkeypatch.setenv("OPENHARNESS_LANGFUSE_HOST", f"http://127.0.0.1:{collector.server_port}")
        for key in ("PUBLIC_KEY", "SECRET_KEY"):
            monkeypatch.setenv("OPENHARNESS_LANGFUSE_" + key, uuid4().hex)
        thread = threading.Thread(target=collector.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            adapter = OpenHarnessAdapter(config={"profile": "G2", "experience_pack_path": pack})
            result = adapter.execute_git_task(
                snapshot={"extra_config": {"base_url": url, "wire_api": "chat_completions", "provider": "openai"}},
                task=task, data_dir=tmp_path, cancel_event=threading.Event(),
            )
        finally:
            collector.shutdown()
            thread.join()
    kernel = result["trajectory"]["metadata"]["openharness_kernel"]
    assert kernel["status"] == "completed" and kernel["context_token_budget"] == 29000
    assert ".openharness" not in result["model_patch"] and not result["untracked_files"]
    assert kernel["session_id"] == "trial-42"
    # Older releases implement the turn API but predate the optional exporter.
    if "--langfuse-host" in subprocess.check_output([real_sidecar, "serve", "--help"], text=True):
        assert [e["body"]["id"] for e in events if e["type"] == "trace-create"] == ["trial-42"]
        assert kernel["telemetry"]["telemetry_exported_events"] == len(events)
    for key in ("PUBLIC_KEY", "SECRET_KEY"):
        assert os.environ["OPENHARNESS_LANGFUSE_" + key] not in json.dumps([requests, result, events])


@pytest.mark.parametrize("cancel", [False, True])
def test_real_sidecar_interrupt_during_silent_provider(tmp_path, real_sidecar, cancel):
    stop = threading.Event()
    started = threading.Event()
    release = threading.Event()

    class SilentProvider(BaseHTTPRequestHandler):
        def do_POST(self):
            started.set()
            if cancel:
                stop.set()
            release.wait(5)

    with ThreadingHTTPServer(("127.0.0.1", 0), SilentProvider) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            result = OpenHarnessAdapter().execute_git_task(
                snapshot={"budget": {"timeout_s": 3 if cancel else 1}, "config": {
                    "provider": "openai", "base_url": f"http://127.0.0.1:{server.server_port}/v1",
                    "wire_api": "chat_completions", "langfuse": False,
                }},
                task=make_task(tmp_path / "source"), data_dir=tmp_path, cancel_event=stop,
            )
        finally:
            release.set()
            server.shutdown()
            thread.join()
    assert started.is_set()
    assert result["canceled"] is cancel and result["timed_out"] is not cancel
    assert result["attempts_meta"][0]["stop_reason"] == ("cancelled" if cancel else "timed_out")


def test_real_sidecar_rejects_invalid_config_and_cleans_up(tmp_path, real_sidecar):
    with pytest.raises(EvalError) as error:
        OpenHarnessAdapter(config={"max_steps": 0, "langfuse": False}).execute_git_task(
            snapshot={}, task=make_task(tmp_path / "source"), data_dir=tmp_path, cancel_event=threading.Event(),
        )
    assert error.value.code == "invalid_config" and error.value.status == 400
