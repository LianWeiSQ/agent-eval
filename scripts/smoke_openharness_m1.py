"""Offline G0/G1 smoke. Run python scripts/smoke_openharness_m1.py with OPENHARNESS_BIN set."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_eval.engine_adapters import get_engine_adapter
from agent_eval.verifier import verify_local_git_task


@contextmanager
def mock_openai():
    """Serve a deterministic tool loop over TCP. Only the provider is simulated."""
    calls = [
        ("read", {"file_path": "calc.py"}),
        ("bash", {"command": "python -m pytest -q"}),
        ("read", {"file_path": "build.log"}),
        ("write", {"file_path": "calc.py", "content": "def add(a, b):\n    return a + b\n"}),
        ("bash", {"command": "python -m pytest -q test_calc.py"}),
    ]
    requests = []

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path != "/v1/chat/completions" or self.headers.get("Authorization"):
                self.send_error(400)
                return
            idx = len(requests)
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            msg = {"role": "assistant", "content": "DONE"}
            if idx < len(calls):
                name, args = calls[idx]
                msg = {"role": "assistant", "content": "", "tool_calls": [{
                    "id": f"call_{idx}", "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }]}
            body = json.dumps({
                "choices": [{"message": msg, "finish_reason": "tool_calls" if idx < len(calls) else "stop"}],
                "usage": {
                    "prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16,
                    "prompt_tokens_details": {"cached_tokens": 3},
                    "completion_tokens_details": {"reasoning_tokens": 1},
                },
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", requests
        finally:
            server.shutdown()
            thread.join()


def make_task(repo: Path) -> dict:
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    (repo / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    (repo / "test_calc.py").write_text(
        "from calc import add\n\ndef test_sum():\n    assert add(2, 3) == 5\n\n"
        "def test_zero():\n    assert add(2, 0) == 2\n"
    )
    (repo / "build.log").write_text(("diagnostic " * 10 + "\n") * 320)
    git("init", "-q")
    git("add", "-f", "calc.py", "test_calc.py", "build.log")
    git("-c", "user.name=smoke", "-c", "user.email=smoke@localhost", "commit", "--no-gpg-sign", "-qm", "base")
    return {
        "id": "add-smoke", "repo": "example/calc", "repo_path": str(repo), "base_commit": git("rev-parse", "HEAD"),
        "problem_statement": "Fix addition in calc.py. Check build.log and run pytest before and after.",
        "fail_to_pass": ["test_calc.py::test_sum"], "pass_to_pass": ["test_calc.py::test_zero"],
        "test_command": "pytest -q",
    }


def run_smoke(profile: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp, mock_openai() as (url, requests):
        root = Path(tmp)
        task = make_task(root / "source")
        snapshot = {
            "version": profile, "model_id": "openai/local-mock", "budget": {"timeout_s": 30},
            "config": {"profile": profile, "base_url": url, "wire_api": "chat_completions", "langfuse": False},
            "trial_id": f"smoke-{profile}",
        }
        result = get_engine_adapter("openharness").execute_git_task(
            snapshot=snapshot, task=task, data_dir=root, cancel_event=threading.Event(),
        )
        traj = result["trajectory"]
        kernel = traj["metadata"]["openharness_kernel"]
        if kernel["status"] != "completed":
            raise RuntimeError((kernel["stop_reason"], traj["errors"]))
        tools = [s for s in traj["steps"] if s["kind"] == "tool_call"]
        if len(requests) != 6 or len(tools) != 5 or "1 failed" not in tools[1]["output"] or "2 passed" not in tools[4]["output"]:
            raise RuntimeError(f"Unexpected tool results: {[(s['tool_name'], s['output'][:200]) for s in tools]}")
        if bool(kernel["artifacts"]) != (profile == "G1"):
            raise RuntimeError(f"Unexpected folding for {profile}")
        patch = result["model_patch"]
        if ".openharness" in patch or any(p.startswith(".openharness") for p in result["untracked_files"]):
            raise RuntimeError("Trial configuration leaked into repository changes")
        verdict = verify_local_git_task(task=task, model_patch=patch, data_dir=root)
        if not verdict["resolved"] or verdict["f2p_pass"] != 1 or verdict["p2p_pass"] != 1:
            raise RuntimeError(verdict)
        return result


if __name__ == "__main__":
    for group in ("G0", "G1"):
        trajectory = run_smoke(group)["trajectory"]
        artifacts = trajectory["metadata"]["openharness_kernel"]["artifacts"]
        print(f"{group}  FAIL_TO_PASS 1/1  PASS_TO_PASS 1/1  folded={len(artifacts)}")
