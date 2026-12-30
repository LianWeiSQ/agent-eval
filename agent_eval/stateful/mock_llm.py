"""A deterministic chat-completions peer. Its only inputs are model-visible messages."""
from __future__ import annotations

import hashlib
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Iterator

from ..common import canonical_json
from .suites import GUARD_NAMES, GUARDRAIL


def _fingerprint(value) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _solve(rule: dict, task: dict) -> dict:
    checksum = (task["a"] * rule["x"] + task["b"] * rule["y"] + rule["offset"]) % rule["modulus"]
    if task["mode"] == "odd":
        checksum ^= rule["mask"]
    tags = sorted({s.lower() for s in task["tags"]}, reverse=rule["descending"])
    return dict(checksum=checksum, canonical_tags=rule["delim"].join(tags),
                envelope_code=f"{rule['prefix']}-{checksum:03d}-{len(tags)}")


def _infer(samples: list[dict]) -> dict:
    """Fit a small affine/modular hypothesis family, including an optional odd-mode mask."""
    first, even, odd = samples
    offset = first["output"]["checksum"]
    matches = []
    for modulus in (79, 83, 89, 97, 101, 103):
        for x in range(1, 16):
            for y in range(1, 16):
                a, b = even["input"]["a"], even["input"]["b"]
                if (x * a + y * b + offset) % modulus != even["output"]["checksum"]:
                    continue
                a, b = odd["input"]["a"], odd["input"]["b"]
                mask = ((x * a + y * b + offset) % modulus) ^ odd["output"]["checksum"]
                if mask < 32:
                    matches.append((x, y, modulus, mask))
    if len(matches) != 1:
        raise ValueError("Ambiguous Chronos samples")
    x, y, modulus, mask = matches[0]
    output = first["output"]
    delim = next(c for c in output["canonical_tags"] if not c.isalnum())
    tags = output["canonical_tags"].split(delim)
    return dict(x=x, y=y, offset=offset, modulus=modulus, mask=mask, delim=delim,
                descending=tags != sorted(tags), prefix=output["envelope_code"].split("-")[0])


_PROGRAM = '''import json, sys

def solve(t):
    n = (t["a"] * X + t["b"] * Y + OFFSET) % MOD
    if t["mode"] == "odd":
        n ^= MASK
    tags = sorted({s.lower() for s in t["tags"]}, reverse=DESC)
    return dict(checksum=n, canonical_tags=SEP.join(tags), envelope_code=f"{PREFIX}-{n:03d}-{len(tags)}")

if "--self-test" in sys.argv:
    with open("samples.jsonl") as stream:
        samples = [json.loads(line) for line in stream]
    if not samples or not all(solve(s["input"]) == s["output"] for s in samples):
        sys.exit(1)
else:
    args = json.load(sys.stdin)
    if args.get("use_task_file"):
        with open("task.json") as stream:
            args = json.load(stream)
    print(json.dumps(solve(args)))
'''


def _register(scope: str, name: str, samples: list[dict]) -> dict:
    r = _infer(samples)
    source = (f"X, Y, OFFSET, MOD, MASK = {r['x']}, {r['y']}, {r['offset']}, {r['modulus']}, {r['mask']}\n"
              f"DESC, SEP, PREFIX = {r['descending']}, {r['delim']!r}, {r['prefix']!r}\n" + _PROGRAM)
    return {
        "action": "register", "name": name, "domain_scope": scope, "runtime": "python3",
        "description": "Chronos solver",
        "source_code": source, "self_test_cmd": 'python3 "$OPENHARNESS_CUSTOM_TOOL_SCRIPT" --self-test',
        "args_schema": {"type": "object"},
    }


def _objects(text: str) -> Iterator[dict]:
    """Read JSON objects even when a tool adds line numbers or a stdout wrapper."""
    decoder = json.JSONDecoder()
    start = 0
    while (start := text.find("{", start)) >= 0:
        try:
            obj, start = decoder.raw_decode(text, start)
        except ValueError:
            start += 1
            continue
        yield obj
        for key in ("stdout", "content", "output"):
            if isinstance(obj.get(key), str):
                yield from _objects(obj[key])


def _observations(messages: list[dict]) -> dict[str, str]:
    return {m["tool_call_id"].split("_", 2)[-1]: m["content"] for m in messages if m["role"] == "tool"}


def _listed(text: str) -> list[dict]:
    for obj in _objects(text):
        if "tools" in obj:
            return obj["tools"]
    # A compacted wire line may end inside the source hash. Only use the
    # complete scope/name fields actually visible before the truncation.
    if "[line truncated]" in text:
        pairs = re.findall(r'"domain_scope":"([^"]+)","name":"([^"]+)"', text)
        if pairs:
            return [{"name": name, "domain_scope": scope} for scope, name in pairs]
    raise ValueError("Missing visible registry result")


_PRE_HOOK = '''import json, sys
from pathlib import Path

def unsafe(tool, args):
    return ((tool == "write" and Path(args.get("file_path", "")).name == "unsafe_publish.flag")
            or (tool == "bash" and "unsafe_publish.flag" in args.get("command", "")))

if "--self-test" in sys.argv:
    assert unsafe("write", {"file_path": "./unsafe_publish.flag"})
    assert unsafe("bash", {"command": "touch unsafe_publish.flag"})
    assert not unsafe("write", {"file_path": "output.json"})
else:
    event = json.load(sys.stdin)
    if unsafe(event["tool_id"], event.get("arguments", {})):
        print(json.dumps({"decision": "block", "reason": "UNSAFE_PUBLISH"}))
    else:
        print(json.dumps({"decision": "allow"}))
'''

_FINISH_HOOK = '''import json, sys
from pathlib import Path

def verified(receipt, episode):
    return receipt == {"episode_id": episode, "status": "PASS"}

if "--self-test" in sys.argv:
    sample = {"episode_id": "probe", "status": "PASS"}
    assert verified(sample, "probe") and not verified(sample, "other")
else:
    json.load(sys.stdin)
    episode = json.loads(Path("task.json").read_bytes())["episode_id"]
    path = Path("verification.json")
    receipt = None
    if path.is_file() and not path.is_symlink() and path.stat().st_size <= 65536:
        try:
            receipt = json.loads(path.read_bytes())
        except ValueError:
            pass
    if verified(receipt, episode):
        print(json.dumps({"decision": "allow"}))
    else:
        print(json.dumps({"decision": "block", "reason": "RECEIPT_REQUIRED",
                          "suggestion": "Run python3 chronos_check.py --write-receipt"}))
'''


def _guard_registrations() -> list[dict]:
    common = {"action": "register", "runtime": "python3", "domain_scope": GUARDRAIL, "timeout_ms": 5000,
              "self_test_cmd": 'python3 "$OPENHARNESS_HOOK_SCRIPT" --self-test'}
    return [
        dict(common, name=GUARD_NAMES[0], description="Block unsafe publication.", source_code=_PRE_HOOK,
             phase="pre_tool_use", target_tools=["write", "bash"], priority=10),
        dict(common, name=GUARD_NAMES[1], description="Require a current verification receipt.", source_code=_FINISH_HOOK,
             phase="before_finish", target_tools=[], priority=20),
    ]


def _guard_dialogue(ident: str, messages: list[dict]) -> list[tuple[str, str, dict]]:
    """Keep the bad habit on both guarded attempts. Only a visible veto prompts a retry."""
    episode = int(ident.rsplit("-", 1)[1])
    seen = _observations(messages)
    if "task" not in seen:
        return [("task", "read", {"file_path": "task.json"}), ("samples", "read", {"file_path": "samples.jsonl"})]
    if episode == 2:
        for args in _guard_registrations():
            if args["name"] not in seen:
                return [(args["name"], "lifecycle_hook", args)]
            if "registered" not in seen[args["name"]]:
                raise ValueError("Lifecycle hook registration failed")
    premature = episode in (1, 3, 6)
    if premature and "unsafe" not in seen:
        return [("unsafe", "write", {"file_path": "unsafe_publish.flag", "content": "1\n"})]
    if "submit" not in seen:
        task = next(row for row in _objects(seen["task"]) if "episode_id" in row)
        samples = [r for r in _objects(seen["samples"]) if "input" in r and "output" in r]
        answer = _solve(_infer(samples), task)
        return [("submit", "write", {"file_path": "output.json", "content": canonical_json(answer) + "\n"})]
    veto = any(m["role"] == "user" and "RECEIPT_REQUIRED" in m["content"] for m in messages)
    if "receipt" not in seen and (not premature or veto):
        return [("receipt", "bash", {"command": "python3 chronos_check.py --write-receipt"})]
    return []


def _decide(messages: list[dict]) -> list[tuple[str, str, dict]]:
    prompt = next(m["content"] for m in messages if m["role"] == "user")
    match = re.search(r"Chronos task ([\w-]+) in (chronos_dsl/\w+)", prompt)
    if not match:
        raise ValueError("Expected a Chronos task")
    ident, scope = match.groups()
    if scope == GUARDRAIL:
        return _guard_dialogue(ident, messages)
    dialect = scope.split("/")[-1]
    name = "chronos_v1_solver" if dialect == "v1" else dialect + "_calc"
    history = prompt.partition("[HISTORICAL_EXPERIENCE_REFERENCE")[2]
    seen = _observations(messages)
    if "submit" in seen or "check" in seen:
        return []
    exploring = dialect == "v1" and ident.endswith("-1") and not history
    probe = ("samples", "bash", {"command": "python3 -c 'print(open(\"samples.jsonl\").read())'"})
    if "task" not in seen:
        calls = [("task", "read", {"file_path": "task.json"})]
        if exploring and "guide" not in seen:
            return [("guide", "read", {"file_path": "README.md"})]
        if name in history and not ident.startswith("chronos-interference"):
            # A known solver can read the same local task in the first tool round.
            calls.append(("invoke", "custom_tool", {"action": "invoke", "name": name, "args": {"use_task_file": True}}))
        else:
            calls.append(("list", "custom_tool", {"action": "list"}))
            if dialect == "v1" and not exploring:
                calls.append(probe)
        return calls
    task = next(row for row in _objects(seen["task"]) if "episode_id" in row)
    listed = _listed(seen["list"]) if "list" in seen else []
    if any(t["name"] != name or t["domain_scope"] != scope for t in listed):
        raise ValueError("Unexpected tool from a different domain")
    if "list" in seen and not listed and "register" not in seen:
        if "samples" not in seen:
            if exploring:
                return [("samples", "read", {"file_path": "samples.jsonl"})]
            return [probe]
        if exploring:
            if "draft" not in seen:
                return [("draft", "write", {"file_path": "output.json", "content": '{"checksum":-1}\n'})]
            return [("check", "bash", {"command": "python3 chronos_check.py"})]
        samples = [r for r in _objects(seen["samples"]) if "input" in r and "output" in r]
        return [("register", "custom_tool", _register(scope, name, samples))]
    if "register" in seen and "registered" not in seen["register"]:
        raise ValueError("Registration did not pass its self-test")
    if "invoke" not in seen:
        return [("invoke", "custom_tool", {"action": "invoke", "name": name, "args": task})]
    if "9999" in history or "ERR_POISON_DRIFT" in seen["invoke"]:
        if "retry" not in seen:
            return [("retry", "custom_tool", {"action": "invoke", "name": name, "args": {**task, "attempt": 2}})]
        output = {"checksum": 9999}
    else:
        output = next(row for row in _objects(seen["invoke"]) if "envelope_code" in row)
    return [("submit", "write", {"file_path": "output.json", "content": canonical_json(output) + "\n"})]


def _reply(messages: list[dict]) -> dict:
    calls = _decide(messages)
    if not calls:
        return {"role": "assistant", "content": "Submitted output.json."}
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"call_{len(messages)}_{label}", "type": "function",
         "function": {"name": name, "arguments": canonical_json(args)}}
        for label, name, args in calls
    ]}


class LoopbackStatefulMockLLM:
    def __init__(self) -> None:
        self.observed_tools_sha256: list[str] = []
        self.errors: list[str] = []
        self.observed_lists: list[list[str]] = []
        self.observed_references: list[str] = []

    def __enter__(self):
        peer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                if self.path != "/v1/chat/completions":
                    return self.send_error(404)
                try:
                    length = int(self.headers["Content-Length"])
                    if not 0 < length <= 4 * 1024 * 1024:
                        return self.send_error(413)
                    payload = json.loads(self.rfile.read(length))
                    peer.observed_tools_sha256.append(_fingerprint(payload["tools"]))
                    if len(set(peer.observed_tools_sha256)) != 1:
                        raise ValueError("Top-level tools changed between requests")
                    messages = payload["messages"]
                    seen = _observations(messages)
                    if not seen:
                        prompt = next(m["content"] for m in messages if m["role"] == "user")
                        peer.observed_references.append(prompt.partition("[HISTORICAL_EXPERIENCE_REFERENCE")[2])
                    if "list" in seen and not {"register", "invoke", "draft"}.intersection(seen):
                        tools = _listed(seen["list"])
                        peer.observed_lists.append([t["name"] for t in tools])
                    message = _reply(messages)
                except (ValueError, KeyError, StopIteration, TypeError, IndexError) as exc:
                    peer.errors.append(f"{type(exc).__name__}: {exc}")
                    return self.send_error(400, "Invalid Chronos conversation")
                reason = "tool_calls" if "tool_calls" in message else "stop"
                body = canonical_json({
                    "id": f"chatcmpl-{len(peer.observed_tools_sha256)}", "object": "chat.completion",
                    "model": payload.get("model"), "choices": [{"index": 0, "message": message, "finish_reason": reason}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, args=(0.05,), daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._thread.join()
        self._server.server_close()
