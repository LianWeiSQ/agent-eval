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
from urllib.parse import urlsplit
from uuid import uuid4

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib

from ..common import EvalError
from ..openharness_bundle import (
    BANK,
    CONFIG,
    EXPERIENCE_DEFAULTS,
    MANIFEST,
    WORKSPACE_TOOLS_DIR,
    merge_experience_toml,
    verified_files,
)
from ..sandbox import (
    SANDBOX_EXEC_BIN,
    build_sandbox_profile,
    ensure_isolated_python_env,
    export_pristine_base_commit,
    extract_git_diff_head,
    list_untracked_files,
    resolve_task_git_dir,
)
from ..trajectory import TEST_CMD_RE, standard_trajectory
from .base import HarnessEngineAdapter, build_coding_task_prompt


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
_GUARDS = {
    "fold_max_bytes": 16 * 1024,
    "fold_max_lines": 200,
    "context_token_budget": 128_000,
    "compaction_high_watermark_tokens": 128_000,
    "compaction_low_watermark_tokens": 80_000,
    "repeat_call_threshold": 3,
    "inspection_loop_threshold": 8,
    "remaining_step_warn_threshold": 2,
}
_SESSION_FIELDS = (
    "thinking", "reasoning_effort", "temperature", "system_prompt", "preset",
    "tool_surface", "default_bash_timeout_ms", "turn_timeout_ms",
)
SNAPSHOT_KEYS = (
    "profile", "mode", "strict", "active_domain_scope", "experience_pack_path", "experience", "retrieval_policy",
    "threshold", "enabled", *EXPERIENCE_DEFAULTS, *_GUARDS, *_SESSION_FIELDS,
    "context_budget", "max_steps", "max_output_tokens", "max_tokens", "check_git_hygiene", "allow_test_file_edits",
)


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
    config = {}
    fields = {key: payload[key] for key in SNAPSHOT_KEYS if key in payload}
    for layer in (defaults, payload.get("extra_config"), payload.get("config"), fields):
        if layer:
            config.update(layer)
            # Resolve aliases per layer so a snapshot can override an adapter default.
            for alias, key in (("max_tokens", "max_output_tokens"), ("context_budget", "context_token_budget")):
                if alias in layer:
                    config[key] = layer.get(key, layer[alias])
                    del config[alias]
    if config.get("experience_pack_path"):
        config["experience_pack_path"] = str(config["experience_pack_path"])
    return config


def configure_experience(workspace: Path, profile: str, config: dict) -> dict:
    """Resolve the pack once so startup and the asynchronous turn see the same settings."""
    if profile != "G2":
        return {"enabled": False}
    overrides = {**(config.get("retrieval_policy") or {}), **(config.get("experience") or {})}
    overrides.update({k: config[k] for k in ("enabled", "threshold", "active_domain_scope", *EXPERIENCE_DEFAULTS) if k in config})
    if "threshold" in overrides:
        overrides.setdefault("min_similarity_threshold", overrides.pop("threshold"))
    path = workspace / CONFIG
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    try:
        merged, settings = merge_experience_toml(text, overrides)
        # A mounted budget overrides coding defaults, but not explicit snapshot options.
        workspace_defaults = tomllib.loads(text)
        for key in ("context_budget", "context_token_budget"):
            if key in workspace_defaults:
                config.setdefault("context_token_budget", workspace_defaults[key])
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
    budget = snapshot.get("budget") or {}
    overrides = snapshot_config(snapshot, budget)
    if "context_budget" in config:
        overrides["context_token_budget"] = config["context_budget"]
    overrides.update(config)
    # Let the kernel derive dependent watermarks unless explicitly supplied.
    if "context_token_budget" in overrides:
        del guards["compaction_high_watermark_tokens"]
    if "context_token_budget" in overrides or "compaction_high_watermark_tokens" in overrides:
        del guards["compaction_low_watermark_tokens"]
    guards.update({key: overrides[key] for key in _GUARDS if key in overrides})
    options = {
        **guards,
        "max_steps": config.get("max_steps", budget.get("max_steps", 48)),
        "max_output_tokens": config.get("max_output_tokens", config.get("max_tokens", 16_384)),
        "check_git_hygiene": config.get("check_git_hygiene", profile != "G0"),
        "allow_test_file_edits": config.get("allow_test_file_edits", False),
        "preset": overrides.get("preset") or ("guarded-fix" if overrides.get("strict") else "open-evolve"),
    }
    if overrides.get("strict") and options["preset"] in ("open-evolve", "coding-sandbox"):
        raise EvalError("invalid_config", "Strict mode conflicts with this preset")
    for key in ("provider", "base_url", "wire_api", "required_files", "required_commands", *_SESSION_FIELDS):
        if key in overrides and overrides[key] is not None:
            options[key] = overrides[key]
    model = str(config.get("model") or snapshot.get("model_id") or "").strip()
    if model and model != "default":
        prefix, _, short = model.partition("/")
        if short and prefix in ("openai", "anthropic", "gemini", "openrouter", "deepseek"):
            options.setdefault("provider", prefix)
            model = short
        options["model"] = model
    return options


def _mount_pack(workspace: Path, source: Path) -> None:
    if (source.is_file() and source.suffix in (".bundle", ".openharness", ".zip")) or (source / MANIFEST).is_file():
        files = verified_files(source)
        for name, data in files.items():
            dest = workspace / (".openharness/manifest.json" if name == MANIFEST else name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            if name.startswith(WORKSPACE_TOOLS_DIR + "/"):
                dest.chmod(0o644)
        return
    if source.is_symlink():
        raise EvalError("invalid_config", "Experience source must not be a symlink")
    if source.is_dir():
        files = [source / CONFIG, source / BANK]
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
        target = CONFIG if path.suffix == ".toml" else BANK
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


def _command(
    binary: str, workspace: Path, root: Path, venv: Path, deny_paths: list[Path], *, loopback_only: bool, strict: bool = False,
    bundle_dir: Path | None = None, bundle_library_dir: Path | None = None, session_root: Path | None = None,
) -> list[str]:
    if bundle_dir is not None and bundle_library_dir is not None:
        raise ValueError("Choose one bundle or a bundle library")
    cmd = [
        binary, "serve", "--host", "127.0.0.1", "--port", "0",
        "--workspace", str(workspace), "--session-root", str(session_root or root / "sessions"),
    ]
    if strict:
        cmd.append("--strict")
    if bundle_dir is not None:
        cmd.extend(["--bundle", str(bundle_dir)])
    if bundle_library_dir is not None:
        cmd.extend(["--bundle-library", str(bundle_library_dir)])
    if sys.platform == "darwin":
        python_home = (venv / "bin/python").resolve().parent.parent
        extras = [path for path in (bundle_dir, bundle_library_dir, session_root) if path is not None]
        profile = build_sandbox_profile(
            workdir=workspace, allow_git_index_write=True,
            allow_read_extra=[root, venv, python_home, Path(binary), *extras],
            allow_write_extra=[root] + ([session_root] if session_root else []),
            extra_deny_paths=[Path.home(), *deny_paths],
        )
        if bundle_library_dir is not None:
            library = json.dumps(str(bundle_library_dir.resolve()), ensure_ascii=False)
            profile += f'(deny file-write* (subpath {library}))\n'
        if bundle_library_dir or session_root or any(workspace.is_relative_to(path) for path in deny_paths):
            # The native registry checks every ancestor for links. Let it stat only
            # the exact ancestors without opening any other episode or bundle.
            for parent in dict.fromkeys(p for path in (workspace, *extras) for p in path.resolve().parents):
                literal = json.dumps(str(parent), ensure_ascii=False)
                profile += f'(allow file-read-metadata (literal {literal}))\n'
        if loopback_only:
            # The sidecar and its shell children share this profile. A local
            # provider or relay needs no external sockets when telemetry is off.
            profile += '(deny network-outbound)\n(allow network-outbound (remote ip "localhost:*"))\n'
        # uv can link to the interpreter through a minor-version directory symlink.
        if python_home.is_relative_to(Path.home()):
            profile += f'(allow file-read-metadata (subpath "{python_home.parent}"))\n'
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


class _Sidecar:
    def __init__(self, token: str, deadline: float, cancel: threading.Event):
        self.headers = {"X-OpenHarness-Token": token, "Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        self.deadline = deadline
        self.cancel = cancel
        self.port = 0
        self.observations = 0
        self.tool_events: dict[tuple[int, str], dict] = {}
        self.routing_events: dict[str, list[dict]] = {}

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
                    raise EvalError("invalid_config", "OpenHarness rejected workspace TOML")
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
                    if method in ("bundle/routed", "bundle/quarantined", "hook/before_finish_vetoed",
                                  "hook/veto_budget_exhausted"):
                        self.routing_events.setdefault(method, []).append(params)
                    if method == "turn/approval_requested":
                        self.json(f"{path}/approvals/{params['request_id']}", {"decision": "deny"})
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
        langfuse = config.get("langfuse", True)
        env = trial_env(root, venv, trace_id, options, langfuse)
        local = urlsplit(options.get("base_url") or "").hostname in ("127.0.0.1", "localhost", "::1")
        cmd = _command(binary, workspace_dir, root, venv, deny_paths, loopback_only=local and not langfuse,
                       strict=config.get("strict", False))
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
            turn_payload = {
                "prompt": prompt, "async": True, "trace_id": trace_id, "experience": config["experience"],
            }
            if "turn_timeout_ms" not in options and timeout >= 1.0:
                turn_payload["turn_timeout_ms"] = int(min(900, timeout) * 1000)
            turn = client.json(f"{session_path}/turns", turn_payload)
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
        "reasoning_tokens": usage["reasoning_tokens"],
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
    lineage = {
        key: source[key]
        for source in (snapshot.get("lineage") or {}, protection, turn.get("lineage") or {})
        for key in ("active_bundle_sha256", "parent_sha256", "domain_scope", "recalled_experiences")
        if key in source
    }
    if "recalled_experiences" in lineage:
        lineage["recalled_experiences"] = [
            {**item, "domain_scope": item.get("domain_scope") or item.get("domain") or "global"}
            for item in (lineage["recalled_experiences"] or []) if isinstance(item, dict) and item.get("exp_id")
        ]
    result = standard_trajectory({
        "lineage": lineage, "stop_reason": kernel["stop_reason"],
        **({"watchdog": turn["watchdog"]} if "watchdog" in turn else {}),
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


class OpenHarnessAdapter(HarnessEngineAdapter):
    """Run one isolated sidecar per trial. Snapshot config overrides adapter defaults."""

    engine_type = "openharness"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = dict(config or {})

    def probe_health(self) -> dict[str, Any]:
        result = {"engine_type": self.engine_type, "ready": False, "binary_path": "", "version": ""}
        try:
            binary = find_binary()
            result["binary_path"] = binary
            proc = subprocess.run(
                [binary, "--version"], capture_output=True, text=True, timeout=6, check=True,
                env={"PATH": os.defpath},
            )
        except AdapterUnavailableError as exc:
            return {**result, "message": str(exc)}
        except (OSError, subprocess.SubprocessError):
            return {**result, "message": "OpenHarness --version failed"}
        version = (proc.stdout.strip() or proc.stderr.strip() or "openharness").splitlines()[0][:80]
        return {**result, "ready": True, "version": version, "message": version}

    def execute_git_task(
        self,
        *,
        snapshot: dict[str, Any],
        task: dict[str, Any],
        data_dir: Path,
        cancel_event: threading.Event,
    ) -> dict[str, Any]:
        binary = find_binary()
        config = snapshot_config(snapshot, self.config)
        for key in ("trial_id", "trace_id"):
            if key in snapshot:
                config[key] = snapshot[key]
        profile = resolve_profile(config)
        git_source = resolve_task_git_dir(task, data_dir)
        with tempfile.TemporaryDirectory(prefix="ae2-oh-") as tmp:
            root = Path(tmp).resolve()
            workdir = export_pristine_base_commit(
                git_repo_path=git_source,
                base_commit=str(task["base_commit"]),
                dest_dir=root / "repo",
                init_single_commit_git=True,
            )
            venv = ensure_isolated_python_env(task, data_dir, target_editable_dir=workdir)
            prompt = build_coding_task_prompt(task)
            if append := str(snapshot.get("system_prompt_append") or "").strip():
                prompt = f"{append}\n\n{prompt}"

            with trial_files(workdir, config.get("experience_pack_path")):
                config["experience"] = configure_experience(workdir, profile, config)
                manifest = workdir / ".openharness" / MANIFEST
                if manifest.is_file():
                    info = json.loads(manifest.read_bytes())
                    snapshot = {**snapshot, "lineage": {
                        "active_bundle_sha256": info["bundle_sha256"], "parent_sha256": info["parent_sha256"],
                        "domain_scope": config["experience"].get("active_domain_scope", info["domain_scope"]),
                    }}
                trajectory = run_trial(
                    binary=binary, workspace_dir=workdir, venv=venv, deny_paths=[git_source, data_dir],
                    snapshot=snapshot, task=task, config=config, profile=profile, prompt=prompt,
                    cancel_event=cancel_event,
                )
            # The sidecar is reaped and the original config and index restored before grading.
            kernel = trajectory["metadata"]["openharness_kernel"]
            kernel["experience"] = config["experience"]
            # Keep the per-attempt check format. A hygiene nudge is advisory and
            # describes the state at the warning step, before any follow-up edits.
            checks = {
                warning["code"]: {
                    "ok": False, "detail": warning.get("message", ""), "metrics": warning.get("metrics", {}),
                }
                for warning in kernel.get("warnings") or []
                if isinstance(warning, dict) and warning.get("code") == "handover_hygiene_warning"
            }
            elapsed = trajectory["usage"]["duration_s"]
            canceled = cancel_event.is_set() or kernel["status"] == "cancelled"
            timed_out = kernel["status"] == "timed_out"
            return {
                "canceled": canceled,
                "timed_out": timed_out,
                "duration_s": elapsed,
                "model_patch": extract_git_diff_head(workdir),
                "untracked_files": list_untracked_files(workdir)[:20],
                "trajectory": trajectory,
                "attempts_meta": [{
                    "attempt": 1, "elapsed_s": elapsed, "exit_code": 0 if kernel["status"] == "completed" else 1,
                    "timed_out": timed_out, "canceled": canceled, "stop_reason": kernel["stop_reason"],
                    "checks": checks,
                }],
                "pre_submit_checks": [checks] if checks else [],
            }
