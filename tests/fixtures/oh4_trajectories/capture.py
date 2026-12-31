"""Regenerate with OPENHARNESS_BIN pointing to OH-4 (ddf11c9), using loopback only.

Keep the emitted 2.0 JSONL intact, including the generated turn IDs and timings.
The model case writes a wrong patch after recovering from a short timeout.
"""
import json
import os
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


CASES = {
    "environment": [("bash", {"command": "ae3_missing_compiler"})],
    "harness": [
        ("write", {"file_path": "blocked.txt", "content": "attempt"}),
        ("read", {"file_path": "missing.py"}),
    ],
    "model": [
        ("bash", {"command": "sleep 3"}),
        ("read", {"file_path": "calc.py"}),
        ("edit", {"file_path": "calc.py", "old_string": "return 0", "new_string": "return a - b"}),
        ("read", {"file_path": "calc.py"}),
    ],
    "unknown": [("bash", {"command": "exit 1"})],
}


def capture(case, script):
    calls = iter(enumerate(script, 1))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            assert self.path == "/v1/chat/completions" and not self.headers.get("Authorization")
            self.rfile.read(int(self.headers["Content-Length"]))
            call = next(calls, None)
            message = {"role": "assistant", "content": "done"}
            if call:
                index, (name, arguments) = call
                message.update(content="", tool_calls=[{
                    "id": f"call_{index}", "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }])
            choice = {"finish_reason": "tool_calls" if call else "stop", "message": message}
            data = json.dumps({"choices": [choice]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with tempfile.TemporaryDirectory() as tmp, HTTPServer(("127.0.0.1", 0), Handler) as server:
        root = Path(tmp)
        workspace = root / "workspace"
        workspace.mkdir()
        (workspace / "calc.py").write_text("def add(a, b):\n    return 0\n")
        if case == "harness":
            (workspace / ".openharness.toml").write_text(
                '[command_policy]\nstrict_disable_shell = false\ndisabled_tools = ["write"]\n'
            )
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            subprocess.run([
                os.environ["OPENHARNESS_BIN"], "run", "Fix add in calc.py",
                "--workspace", str(workspace), "--session", case, "--session-root", str(root / "sessions"),
                "--base-url", f"http://127.0.0.1:{server.server_port}/v1", "--provider", "openai",
                "--wire-api", "chat_completions", "--model", "loopback", "--no-experience",
                "--default-bash-timeout-ms", "500", "--max-steps", "8", "--preset", "open-evolve",
            ], check=True, timeout=15, env={"HOME": tmp, "PATH": os.defpath}, cwd=workspace)
        finally:
            server.shutdown()
            thread.join()
        data = (root / "sessions" / case / "trajectory.jsonl").read_bytes()
        print(case, json.loads(data)["tool_results"], flush=True)
        if case == "model":
            assert "return a - b" in (workspace / "calc.py").read_text()
        (Path(__file__).parent / f"{case}.jsonl").write_bytes(data)


if __name__ == "__main__":
    for case, script in CASES.items():
        capture(case, script)
