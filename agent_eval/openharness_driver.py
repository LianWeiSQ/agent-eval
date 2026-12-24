"""Trial-scoped OpenHarness HTTP/SSE client and StandardTrajectory 2.0 projection."""
from __future__ import annotations

import http.client
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4

from .common import EvalError, redact
from .openharness_bundle import BANK, CONFIG, EXPERIENCE_DEFAULTS, MANIFEST, merge_experience_toml, verified_files
from .sandbox import SANDBOX_EXEC_BIN, build_sandbox_profile
from .trajectory import TEST_CMD_RE


class AdapterUnavailableError(EvalError):
    def __init__(self) -> None:
        super().__init__(
            "engine_unavailable",
            "OpenHarness executable unavailable. Set OPENHARNESS_BIN or install openharness on PATH.",
            status=409,
        )


def find_binary() -> str:
    configured = os.environ.get("OPENHARNESS_BIN", "").strip()
    binary = (configured and shutil.which(os.path.expanduser(configured))) or shutil.which("openharness")
    if not binary:
        raise AdapterUnavailableError()
    return str(Path(binary).resolve())


_PROFILES = {"G0": "bare_loop", "G1": "hard_guard", "G2": "experience_pack"}
SNAPSHOT_KEYS = ("profile", "mode", "experience_pack_path", "experience", "retrieval_policy",
                 "threshold", "enabled", *EXPERIENCE_DEFAULTS)
_GUARDS = {
    "fold_max_bytes": 16 * 1024,
    "fold_max_lines": 200,
    "context_token_budget": 32_000,
    "repeat_call_threshold": 3,
    "inspection_loop_threshold": 5,
    "remaining_step_warn_threshold": 2,
}


def resolve_profile(config: dict[str, Any]) -> str:
    pack = config.get("experience_pack_path")
    raw = str(config.get("profile") or config.get("mode") or ("G2" if pack else "G1")).strip()
    for code, name in _PROFILES.items():
        if raw.lower() in (code.lower(), name):
            if pack and code != "G2":
                raise EvalError("invalid_config", "experience_pack_path requires G2")
            return code
    raise EvalError("invalid_config", "OpenHarness profile must be G0, G1 or G2")


def snapshot_config(payload: dict, defaults: dict | None = None) -> dict:
    config = {**(defaults or {}), **(payload.get("extra_config") or {}), **(payload.get("config") or {})}
    for key in SNAPSHOT_KEYS:
        if key in payload:
            config[key] = payload[key]
    if config.get("experience_pack_path"):
        config["experience_pack_path"] = str(config["experience_pack_path"])
    return config


def configure_experience(workspace: Path, profile: str, config: dict) -> dict:
    """Resolve the pack once so startup and the asynchronous turn see the same settings."""
    if profile != "G2":
        return {"enabled": False}
    overrides = {**(config.get("retrieval_policy") or {}), **(config.get("experience") or {})}
    overrides.update({k: config[k] for k in ("enabled", "threshold", *EXPERIENCE_DEFAULTS) if k in config})
    if "threshold" in overrides:
        overrides.setdefault("min_similarity_threshold", overrides.pop("threshold"))
    path = workspace / CONFIG
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    try:
        merged, settings = merge_experience_toml(text, overrides)
    except (TypeError, ValueError) as exc:
        raise EvalError("invalid_config", "Invalid OpenHarness experience settings") from exc
    # A legacy, context-only pack remains readable by pre-experience sidecars.
    if overrides or "[experience]" in text or not text:
        path.write_text(merged, encoding="utf-8")
    return settings


def session_options(profile: str, config: dict[str, Any], snapshot: dict[str, Any]) -> dict[str, Any]:
    # Keep the same task budget and workspace/secret protections in both arms.
    # The CLI only accepts a small subset of these settings in workspace TOML.
    guards = dict(_GUARDS)
    if profile == "G0":
        guards = dict.fromkeys(guards, 1 << 30)
        guards["remaining_step_warn_threshold"] = 0
    if profile == "G2" and config.get("experience_pack_path"):
        # Let the mounted TOML supply its own context_budget, if present.
        guards.pop("context_token_budget")
    for key in _GUARDS:
        if key in config:
            guards[key] = config[key]
    budget = snapshot.get("budget") or {}
    options = {
        **guards,
        "max_steps": config.get("max_steps", budget.get("max_steps", 24)),
        "permission_ruleset": "none",
        "permission_rules": [
            {"tool": name, "action": "allow"}
            for name in ("read", "glob", "grep", "ls", "code_search", "read_artifact", "write", "edit", "apply_patch")
        ] + [{"tool": "bash", "action": "ask"}],
    }
    for key in ("provider", "base_url", "wire_api", "required_files", "required_commands"):
        if key in config:
            options[key] = config[key]
    model = str(config.get("model") or snapshot.get("model_id") or "").strip()
    if model and model != "default":
        prefix, _, short = model.partition("/")
        if short and prefix in ("openai", "anthropic", "gemini", "openrouter", "deepseek"):
            options.setdefault("provider", prefix)
            model = short
        options["model"] = model
    return options


def _mount_pack(workspace: Path, source: Path) -> None:
    if source.suffix == ".zip" or (source / MANIFEST).is_file():
        files = verified_files(source)
        for name in (BANK, CONFIG):
            dest = workspace / name
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(files[name])
        return
    if source.is_dir():
        files = [source / ".openharness.toml", source / ".openharness" / "experiences.jsonl"]
        if files[1].parent.is_symlink():
            raise EvalError("invalid_config", "Experience directory must not be a symlink")
    else:
        files = [source]
    mounted = False
    for path in files:
        if not path.exists():
            continue
        if path.is_symlink() or not path.is_file() or path.suffix not in (".toml", ".jsonl"):
            raise EvalError("invalid_config", "Expected a regular OpenHarness TOML or JSONL file")
        target = ".openharness.toml" if path.suffix == ".toml" else ".openharness/experiences.jsonl"
        dest = workspace / target
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(path, dest)
        mounted = True
    if not mounted:
        raise EvalError("invalid_config", "Missing .openharness.toml or .openharness/experiences.jsonl")


@contextmanager
def trial_files(workspace: Path, pack: str | Path | None) -> Iterator[None]:
    """Hide repository defaults even in G0 and restore tracked, ignored and staged files."""
    with tempfile.TemporaryDirectory(dir=workspace.parent) as backup:
        for path in workspace.glob(".openharness*"):
            path.rename(Path(backup) / path.name)
        try:
            if pack:
                _mount_pack(workspace, Path(pack).expanduser())
            yield
        finally:
            for path in workspace.glob(".openharness*"):
                if path.is_symlink() or not path.is_dir():
                    path.unlink()
                else:
                    shutil.rmtree(path)
            for path in Path(backup).iterdir():
                path.rename(workspace / path.name)
            # An agent may have staged the pack with "git add -A".
            subprocess.run(
                ["git", "reset", "-q", "HEAD", "--", ".openharness*"],
                cwd=workspace, check=True, timeout=10, capture_output=True,
            )


def trial_env(root: Path, venv: Path, trace_id: str, options: dict[str, Any], langfuse: bool) -> dict[str, str]:
    env = {
        "HOME": str(root),
        "TMPDIR": str(root),
        "PATH": os.pathsep.join([str(venv / "bin"), "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"]),
        "LANG": "en_US.UTF-8",
        "GIT_TERMINAL_PROMPT": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENHARNESS_SERVER_TOKEN": secrets.token_hex(32),
        "OPENHARNESS_TRACE_ID": trace_id,
    }
    # A snapshot-selected URL must never receive credentials for a host provider.
    provider = options.get("provider") or os.getenv("OPENHARNESS_PROVIDER", "openai")
    keys = ["OPENHARNESS_MODEL", "OPENHARNESS_WIRE_API"]
    if not options.get("base_url"):
        env["OPENHARNESS_PROVIDER"] = provider
        keys.extend(("OPENHARNESS_BASE_URL", "OPENHARNESS_API_KEY"))
        if provider in ("openai", "anthropic", "gemini", "deepseek", "openrouter"):
            keys.extend(f"{provider.upper()}_{suffix}" for suffix in ("API_KEY", "BASE_URL", "MODEL"))
    if langfuse:
        keys.extend(("LANGFUSE_BASE_URL", "LANGFUSE_ENVIRONMENT", "LANGFUSE_RELEASE"))
        for prefix in ("LANGFUSE_", "OPENHARNESS_LANGFUSE_"):
            keys.extend(prefix + suffix for suffix in ("HOST", "PUBLIC_KEY", "SECRET_KEY"))
        env["LANGFUSE_TRACE_ID"] = trace_id
        # Do not let a mounted pack redirect ambient Langfuse credentials.
        env["LANGFUSE_HOST"] = os.getenv("LANGFUSE_BASE_URL") or "http://127.0.0.1:3000"
    env.update({key: os.environ[key] for key in keys if os.environ.get(key)})
    return env


def _command(binary: str, workspace: Path, root: Path, venv: Path, deny_paths: list[Path]) -> list[str]:
    cmd = [
        binary, "serve", "--host", "127.0.0.1", "--port", "0",
        "--workspace", str(workspace), "--session-root", str(root / "sessions"),
    ]
    if sys.platform == "darwin":
        python_home = (venv / "bin/python").resolve().parent.parent
        profile = build_sandbox_profile(
            workdir=workspace,
            allow_read_extra=[root, venv, python_home, Path(binary)],
            allow_write_extra=[root],
            extra_deny_paths=[Path.home(), *deny_paths],
        )
        # uv can link to the interpreter through a minor-version directory symlink.
        if python_home.is_relative_to(Path.home()):
            profile += f'(allow file-read-metadata (subpath "{python_home.parent}"))\n'
        # Keep subprocess writes inside this trial, including a private HOME and TMPDIR.
        profile += (
            '(deny file-write*)\n'
            f'(allow file-write* (subpath "{workspace}") (subpath "{root}") (literal "/dev/null"))\n'
            f'(deny file-write* (subpath "{workspace / ".git"}"))\n'
        )
        cmd = [SANDBOX_EXEC_BIN, "-p", profile, *cmd]
    return cmd


def _reap(proc: subprocess.Popen) -> None:
    # The server may have exited before its test subprocesses.
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=1)
    except subprocess.TimeoutExpired:
        pass
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


# Shell approval is intentionally limited to simple test and inspection commands.
_TEST_COMMAND = re.compile(
    r"(?:pytest|py\.test|python3? -m (?:pytest|unittest)|git (?:status|diff))"
    r"(?: [a-zA-Z0-9_./:=,+-]+)*"
)


def _approve(request: dict[str, Any]) -> bool:
    command = (request.get("input") or {}).get("command", "")
    return request.get("tool_name") == "bash" and isinstance(command, str) and bool(_TEST_COMMAND.fullmatch(command))


class _Sidecar:
    def __init__(self, token: str, deadline: float, cancel: threading.Event):
        self.headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        self.deadline = deadline
        self.cancel = cancel
        self.port = 0
        self.observations = 0
        self.tool_events: dict[tuple[int, str], dict] = {}

    def remaining(self) -> float:
        seconds = self.deadline - time.monotonic()
        if seconds <= 0 or self.cancel.is_set():
            raise TimeoutError
        return seconds

    @contextmanager
    def request(self, path: str, body: dict | None = None, *, cleanup: bool = False) -> Iterator[http.client.HTTPResponse]:
        timeout = 0.5 if cleanup else min(5, self.remaining())
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            payload = json.dumps(body) if body is not None else None
            conn.request("POST" if body is not None else "GET", path, payload, self.headers)
            with conn.getresponse() as response:
                if not 200 <= response.status < 300:
                    code = "invalid_config" if response.status == 400 else "sidecar_http_error"
                    raise EvalError(code, f"OpenHarness HTTP {response.status} on {path}", status=response.status)
                yield response
        finally:
            conn.close()

    def json(self, path: str, body: dict | None = None, *, cleanup: bool = False) -> dict:
        with self.request(path, body, cleanup=cleanup) as response:
            return json.load(response)

    def ready(self, proc: subprocess.Popen, log: Path, workspace: Path) -> None:
        # --port 0 lets the kernel allocate and bind atomically, including under parallel trials.
        until = time.monotonic() + 10
        while True:
            self.remaining()
            with log.open("rb") as stream:
                banner = stream.read(8192)
            if proc.poll() is not None:
                if b".openharness.toml" in banner:
                    raise EvalError("invalid_config", "OpenHarness rejected .openharness.toml")
                raise EvalError("sidecar_start_failed", f"OpenHarness exited at startup ({proc.returncode})")
            match = re.search(rb"sidecar listening on http://127\.0\.0\.1:(\d+)", banner)
            if match:
                self.port = int(match[1])
                health = self.json("/healthz")
                if (health.get("ok") and health.get("auth_required") and health.get("service") == "openharness"
                        and health.get("workspace") == str(workspace)):
                    return
                raise EvalError("sidecar_health_error", "Unexpected OpenHarness health or workspace")
            if time.monotonic() >= until:
                raise EvalError("sidecar_start_failed", "OpenHarness did not announce its loopback port")
            self.cancel.wait(0.03)

    def follow(self, path: str) -> dict:
        cursor = 0
        starts = {}
        while True:
            # A short follow window bounds cancellation latency even with a silent provider.
            with self.request(f"{path}/events?cursor={cursor}&timeout_ms=300") as stream:
                for line in stream:
                    self.remaining()
                    if not line.startswith(b"data:"):
                        continue
                    event = json.loads(line[5:])
                    if event["sequence"] <= cursor:
                        continue
                    cursor = event["sequence"]
                    method, params = event["method"], event["params"]
                    if method == "turn/approval_requested":
                        decision = "approve" if _approve(params) else "deny"
                        self.json(f"{path}/approvals/{params['request_id']}", {"decision": decision})
                    elif method in ("turn/approval_resolved", "guard/warning"):
                        self.observations += 1
                    elif method.startswith("item/toolCall/"):
                        key = (params["step"], params["call_id"])
                        if method.endswith("/started"):
                            starts[key] = event["created_at_ms"]
                        else:
                            outcome = {"is_error": method.endswith("/failed")}
                            if key in starts:
                                outcome["duration_ms"] = event["created_at_ms"] - starts.pop(key)
                            self.tool_events[key] = outcome
                    elif method in ("turn/completed", "turn/failed", "turn/cancelled", "turn/interrupted"):
                        return self.json(path)

    def drain_telemetry(self, path: str, turn: dict) -> None:
        # Trace and turn span are queued last, after generations, tools and guard events.
        # The exporter acknowledges asynchronously. Never turn a grading success into
        # a failure when the optional collector is offline.
        expected = 2 + turn["steps"] + turn["tool_calls"] + self.observations
        until = min(self.deadline, time.monotonic() + 1.5)
        with suppress(OSError, ValueError, http.client.HTTPException, EvalError):
            while time.monotonic() < until:
                if turn["telemetry_exported_events"] + turn["telemetry_dropped_events"] >= expected:
                    break
                if self.cancel.wait(0.05):
                    break
                turn.update(self.json(path, cleanup=True))


def run_trial(
    *, binary: str, workspace_dir: Path, venv: Path, deny_paths: list[Path],
    snapshot: dict, task: dict, config: dict, profile: str, prompt: str, cancel_event: threading.Event,
) -> dict[str, Any]:
    options = session_options(profile, config, snapshot)
    trial_id = config.get("trial_id") or task.get("trial_id")
    trace_id = str(config.get("trace_id") or task.get("trace_id") or trial_id or uuid4().hex)
    # Older sidecars use session_id as the Langfuse trace when trace_id is absent.
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,127}", trace_id):
        raise EvalError("invalid_config", "Invalid OpenHarness trace_id")
    timeout = float((snapshot.get("budget") or {}).get("timeout_s") or config.get("timeout_s") or 240)
    started = time.monotonic()
    turn, session = {}, {}
    with tempfile.TemporaryDirectory(prefix="ae2-oh-session-") as tmp:
        root = Path(tmp).resolve()
        env = trial_env(root, venv, trace_id, options, config.get("langfuse", True))
        cmd = _command(binary, workspace_dir, root, venv, deny_paths)
        client = _Sidecar(env["OPENHARNESS_SERVER_TOKEN"], started + min(900, timeout), cancel_event)
        log = root / "server.log"
        try:
            with log.open("wb") as stderr:
                proc = subprocess.Popen(
                    cmd, cwd=workspace_dir, env=env, start_new_session=True,
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=stderr,
                )
        except OSError as exc:
            raise AdapterUnavailableError() from exc
        path = ""
        try:
            client.ready(proc, log, workspace_dir)
            session = client.json("/v1/sessions", {**options, "session_id": trace_id})
            session_path = f"/v1/sessions/{session['session_id']}"
            turn = client.json(f"{session_path}/turns", {
                "prompt": prompt, "async": True, "trace_id": trace_id, "experience": config["experience"],
            })
            path = f"/v1/turns/{turn['turn_id']}"
            turn = client.follow(path)
            session = client.json(session_path)
            if "telemetry_exported_events" in turn and any(k.endswith("LANGFUSE_SECRET_KEY") for k in env):
                client.drain_telemetry(path, turn)
        except TimeoutError:
            status = "cancelled" if cancel_event.is_set() else "timed_out"
            if path:
                with suppress(OSError, ValueError, http.client.HTTPException, EvalError):
                    client.json(f"{path}/cancel", {}, cleanup=True)
                    turn = client.json(path, cleanup=True)
                    session = client.json(session_path, cleanup=True)
            turn.update(status=status, stop_reason=status)
        except (OSError, http.client.HTTPException) as exc:
            raise EvalError("sidecar_io_error", "OpenHarness connection failed", status=502) from exc
        except (KeyError, ValueError, TypeError) as exc:
            raise EvalError("sidecar_protocol_error", "Invalid OpenHarness response", status=502) from exc
        finally:
            _reap(proc)
    return trajectory_from_turn(
        turn, session, tool_events=client.tool_events, snapshot=snapshot, task_id=str(task["id"]), profile=profile,
        trace_id=trace_id, trial_id=trial_id, duration_s=round(time.monotonic() - started, 3),
    )


def trajectory_from_turn(
    turn: dict, session: dict, *, tool_events: dict, snapshot: dict, task_id: str,
    profile: str, trace_id: str, trial_id: str | None, duration_s: float,
) -> dict[str, Any]:
    """Pair assistant calls and tool results, preserving the sidecar's cumulative accounting."""
    steps: list[dict] = []
    commands: list[str] = []
    counts: Counter[str] = Counter()
    pending = {}
    number = 0
    artifacts = turn.get("folded_artifacts") or session.get("artifacts", [])
    folded = {a["tool_call_id"]: a for a in artifacts if "tool_call_id" in a}

    def step(kind: str, **fields: Any) -> dict:
        item = {
            "index": len(steps) + 1, "turn": number, "attempt": 1, "kind": kind,
            "tool_name": None, "arguments": {}, "text": "", "output": "",
            "is_error": False, "duration_ms": None, **fields,
        }
        steps.append(item)
        return item

    for msg in session.get("messages", []):
        meta = msg.get("metadata") or {}
        content = msg.get("content") or ""
        if msg["role"] == "assistant":
            number += 1
            if content:
                step("assistant_message", text=content)
            for call in meta.get("tool_calls", []):
                name, ident, args = call["name"], call["call_id"], call.get("input") or {}
                counts[name] += 1
                if isinstance(args, dict) and isinstance(args.get("command"), str):
                    commands.append(args["command"])
                pending[ident] = step("tool_call", tool_call_id=ident, tool_name=name, arguments=args)
        elif msg["role"] == "tool":
            ident = msg["tool_call_id"]
            item = pending.pop(ident, None)
            if item is None:
                counts[msg["name"]] += 1
                item = step("tool_call", tool_call_id=ident, tool_name=msg["name"])
            # Ledger replay may nest a second copy of the entire output under tool_result
            # and omit the original folding fields. Use the durable artifact records.
            info = dict(meta)
            tool_result = info.pop("tool_result", None) or {}
            info.setdefault("folded", ident in folded or bool(info.get("artifact_id")))
            if ident in folded:
                record = folded[ident]
                info.update(artifact_id=record["artifact_id"], original_bytes=record.get("bytes"),
                            original_lines=record.get("lines"))
            # A failed command may itself be folded, hiding the error prefix.
            event = tool_events.get((number, ident), {})
            item.update(
                output=content, metadata=info, duration_ms=event.get("duration_ms"),
                is_error=event.get("is_error", bool(tool_result.get("error")) or content.startswith("ERROR:")),
            )

    usage = {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0, "reasoning_tokens": 0,
             **(turn.get("usage") or {})}
    # Cached input and reasoning are subsets of input and output, respectively.
    usage.setdefault("total_tokens", usage["input_tokens"] + usage["output_tokens"])
    usage.update(
        cache_read_tokens=usage["cached_input_tokens"], cache_write_tokens=usage.get("cache_creation_input_tokens", 0),
        estimated_cost=usage.get("cost", 0), duration_s=duration_s, attempts=1, turns=turn.get("steps", number),
        tool_calls=turn.get("tool_calls", sum(counts.values())), tool_counts=dict(counts),
        plugin_triggers={}, plugin_saved_chars=0,
    )
    protection = turn.get("kernel_protection") or {}
    kernel = {
        **protection,
        "profile": profile, "mode": _PROFILES[profile], "session_id": session.get("session_id"),
        "turn_id": turn.get("turn_id"), "steps": usage["turns"], "tool_calls": usage["tool_calls"],
        "status": turn["status"], "stop_reason": turn.get("stop_reason") or turn["status"],
        "artifacts": artifacts,
        "guard_metrics": turn.get("guard_metrics"), "warnings": turn.get("warnings", []),
        "context_token_budget": turn.get("context_token_budget"),
        "telemetry": {key: value for key, value in turn.items() if key.startswith("telemetry_")},
        "closeout_status": turn.get("closeout_status"), "missing_artifacts": turn.get("missing_artifacts", []),
    }
    # Storage also redacts every *_token key. Keep a numeric alias for persisted reports.
    fence = protection.get("lease_fencing_token")
    if isinstance(fence, int):
        kernel["lease_fencing_value"] = fence
    result = redact({
        "schema_version": "2.0", "engine_type": "openharness", "model_id": snapshot.get("model_id", ""),
        "snapshot_version": snapshot.get("version", ""), "task_id": task_id,
        "steps": steps, "final_text": turn.get("answer", ""), "commands": commands,
        "ran_tests": any(TEST_CMD_RE.search(cmd) for cmd in commands),
        "plugin_triggers": {}, "plugin_actions": [], "usage": usage,
        "errors": [turn["error"]] if turn.get("error") else [],
        "metadata": {"trial_id": trial_id, "trace_id": trace_id, "openharness_kernel": kernel},
    })
    if isinstance(fence, int):
        result["metadata"]["openharness_kernel"]["lease_fencing_token"] = fence
    return result
