"""统一 Adapter 协议实现：
1. PiAdapter（主力可进化引擎，真实调用 pi --print --mode json ...）
2. DeepSeekHarnessAdapter（整合本仓 dsh_trajectory.py / harbor_dsh.py，自动探测 dsh 与 Harbor/Docker）
3. CodexAdapter（外部标杆引擎，封装 codex exec --json 非交互执行）
4. OpenHarnessAdapter（单题 HTTP/SSE Sidecar 与内核遥测）

所有引擎统一在零泄露沙盒工作树中运行，在结束后提取 `git diff HEAD` 并返回 `StandardTrajectory`。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from . import openharness_driver
from .benchmarks_ingestor import probe_docker_daemon
from .common import EvalError, redact
from .models_catalog import scan_available_models
from .openharness_driver import AdapterUnavailableError
from .sandbox import (
    ACI_ASSETS_DIR,
    PROJECT_ROOT,
    ensure_isolated_python_env,
    export_pristine_base_commit,
    extract_git_diff_head,
    list_untracked_files,
    resolve_task_git_dir,
    run_sandboxed_command,
)
from .trajectory import (
    parse_codex_jsonl_to_standard_trajectory,
    parse_dsh_sessions_to_standard_trajectory,
    parse_pi_jsonl_to_standard_trajectory,
)
from .verifier import apply_unified_patch, patch_touched_files


DEFAULT_PI_BIN = os.environ.get("PI_BIN") or shutil.which("pi") or str(Path.home() / ".local" / "bin" / "pi")
DEFAULT_CODEX_BIN = os.environ.get("CODEX_BIN") or shutil.which("codex") or str(Path.home() / ".local" / "bin" / "codex")
PI_AGENT_DIR = Path.home() / ".pi" / "agent"


def build_coding_task_prompt(task: dict[str, Any], retry_feedback: str = "") -> str:
    repo = task.get("repo") or "repository"
    base_short = str(task.get("base_commit") or "")[:12]
    header = f"Repository: {repo}" + (f" (base commit {base_short})" if base_short else "")
    prompt = (
        "Fix the following issue in the current repository working tree.\n\n"
        f"{header}\n\n"
        "Issue / Task description:\n"
        f"{task['problem_statement']}\n\n"
        "Edit the repository source files directly to resolve the issue. "
        "Do not delete or weaken existing tests, and do not leave unrelated scratch files tracked by git. "
        "When finished, reply with the single word DONE.\n"
    )
    if retry_feedback:
        prompt += "\n---\n" + retry_feedback
    return prompt


def _infer_related_py_tests(workdir: Path, patch_text: str) -> list[str]:
    modified = [f for f in patch_touched_files(patch_text) if f.endswith(".py")]
    all_tests: list[str] = []
    for dp, dns, fns in os.walk(workdir):
        dns[:] = [d for d in dns if d not in {".git", "__pycache__", "build", "dist", ".venv"}]
        for fn in fns:
            if fn.startswith("test_") and fn.endswith(".py"):
                all_tests.append(os.path.relpath(os.path.join(dp, fn), workdir))
    picked: list[str] = []
    for m in modified:
        base = os.path.basename(m)
        if base.startswith("test_"):
            continue
        stem = base[:-3]
        parts = m.replace("\\", "/").split("/")
        parent = parts[-2] if len(parts) >= 2 else ""
        candidates = {f"test_{stem}.py"}
        if parent and not parent.startswith("."):
            candidates.add(f"test_{parent.lstrip('_')}_{stem}.py")
        for t in all_tests:
            if os.path.basename(t) in candidates and t not in picked:
                picked.append(t)
    return picked[:2]


def run_pre_submit_checks(
    *,
    checks: list[str],
    task: dict[str, Any],
    workdir: Path,
    patch_text: str,
    venv_python: Path,
    git_source: Path,
) -> dict[str, tuple[bool, str]]:
    results: dict[str, tuple[bool, str]] = {}
    for name in checks:
        if name == "non_empty_diff":
            ok = bool(patch_text.strip())
            results[name] = (ok, "ok" if ok else "git diff is empty; you have not edited any tracked source files")
        elif name == "clean_apply":
            if not patch_text.strip():
                results[name] = (False, "empty patch")
            else:
                tmp_apply = Path(os.path.realpath(tempfile.mkdtemp(prefix="ae2-cleanapply-")))
                try:
                    export_pristine_base_commit(
                        git_repo_path=git_source,
                        base_commit=str(task["base_commit"]),
                        dest_dir=tmp_apply,
                        init_single_commit_git=False,
                    )
                    ok, msg = apply_unified_patch(patch_text, tmp_apply)
                    results[name] = (ok, "ok" if ok else msg)
                finally:
                    shutil.rmtree(tmp_apply, ignore_errors=True)
        elif name == "py_compile":
            py_files = [
                f
                for f in patch_touched_files(patch_text)
                if f.endswith(".py") and (workdir / f).is_file()
            ]
            if not py_files:
                results[name] = (True, "no modified python files")
            else:
                proc = subprocess.run(
                    [str(venv_python), "-m", "py_compile", *py_files],
                    cwd=workdir,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                results[name] = (
                    proc.returncode == 0,
                    f"compiled {len(py_files)} files" if proc.returncode == 0 else ((proc.stderr or proc.stdout)[-800:]),
                )
        elif name == "related_tests":
            related = _infer_related_py_tests(workdir, patch_text)
            if not related:
                results[name] = (True, "no related existing tests found")
            else:
                env = {
                    "HOME": tempfile.gettempdir(),
                    "PATH": os.pathsep.join([str(venv_python.parent), "/opt/homebrew/bin", "/usr/bin", "/bin"]),
                    "PYTHONPATH": os.pathsep.join(
                        [str(workdir / "src"), str(workdir)] if (workdir / "src").is_dir() else [str(workdir)]
                    ),
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "NO_PROXY": "localhost,127.0.0.1,::1,doesnotexist.google.com",
                }
                try:
                    proc = subprocess.run(
                        [str(venv_python), "-m", "pytest", "-q", "--tb=short", "--maxfail=1", "-p", "no:cacheprovider", *related],
                        cwd=workdir,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    results[name] = (
                        proc.returncode == 0,
                        f"related tests passed: {related}"
                        if proc.returncode == 0
                        else (((proc.stdout or "") + "\n" + (proc.stderr or ""))[-1000:]),
                    )
                except subprocess.TimeoutExpired:
                    results[name] = (False, f"related tests timed out: {related}")
    return results


class HarnessEngineAdapter(ABC):
    engine_type: str

    @abstractmethod
    def probe_health(self) -> dict[str, Any]: ...

    @abstractmethod
    def execute_git_task(
        self,
        *,
        snapshot: dict[str, Any],
        task: dict[str, Any],
        data_dir: Path,
        cancel_event: threading.Event,
    ) -> dict[str, Any]: ...


class PiAdapter(HarnessEngineAdapter):
    """主力可进化引擎：原生支持 --model、--no-extensions + -e <ext.ts>、--append-system-prompt 与受控自检回路。"""

    engine_type = "pi"

    def _binary(self, snapshot: dict[str, Any] | None = None) -> str:
        extra = (snapshot or {}).get("extra_config") or {}
        configured = str(extra.get("binary_path") or "").strip()
        if configured and Path(configured).is_file():
            return configured
        if Path(DEFAULT_PI_BIN).is_file():
            return DEFAULT_PI_BIN
        return shutil.which("pi") or DEFAULT_PI_BIN

    def probe_health(self) -> dict[str, Any]:
        pi_bin = self._binary()
        if not Path(pi_bin).is_file():
            return {
                "engine_type": self.engine_type,
                "ready": False,
                "binary_path": pi_bin,
                "version": "",
                "model_count": 0,
                "message": "未找到 pi CLI 可执行文件",
            }
        try:
            proc = subprocess.run(
                [pi_bin, "--version"],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            ver = (proc.stdout or proc.stderr or "").strip().splitlines()[0] if (proc.stdout or proc.stderr) else "installed"
            ok = proc.returncode == 0
        except (OSError, subprocess.SubprocessError) as exc:
            return {
                "engine_type": self.engine_type,
                "ready": False,
                "binary_path": pi_bin,
                "version": "",
                "model_count": 0,
                "message": f"pi CLI 启动失败：{exc}",
            }
        catalog = scan_available_models()
        model_count = len(catalog.get("models") or [])
        return {
            "engine_type": self.engine_type,
            "ready": ok and model_count > 0,
            "binary_path": pi_bin,
            "version": ver[:80],
            "model_count": model_count,
            "message": f"Pi 引擎就绪 ({ver[:32]}，已配置 {model_count} 个可用模型)",
        }

    def build_cli_command(
        self,
        *,
        pi_bin: str,
        snapshot: dict[str, Any],
        prompt: str,
        sys_prompt_file: Path | None,
    ) -> list[str]:
        cmd = [
            pi_bin,
            "--print",
            "--mode",
            "json",
            "--no-session",
            "--no-context-files",
            "--no-skills",
            "--no-prompt-templates",
            "--no-mcp",
            "--no-extensions",
        ]
        for ext_path in snapshot.get("pi_extensions") or []:
            if str(ext_path).strip():
                cmd.extend(["-e", str(ext_path).strip()])
        for skill_path in snapshot.get("skills") or []:
            if str(skill_path).strip():
                cmd.extend(["--skill", str(skill_path).strip()])
        model_id = str(snapshot.get("model_id") or "").strip()
        if model_id:
            cmd.extend(["--model", model_id])
        thinking = (snapshot.get("budget") or {}).get("thinking")
        if thinking:
            cmd.extend(["--thinking", str(thinking)])
        if sys_prompt_file is not None:
            cmd.extend(["--append-system-prompt", str(sys_prompt_file)])
        cmd.extend(["--", prompt])
        return cmd

    def execute_git_task(
        self,
        *,
        snapshot: dict[str, Any],
        task: dict[str, Any],
        data_dir: Path,
        cancel_event: threading.Event,
    ) -> dict[str, Any]:
        pi_bin = self._binary(snapshot)
        if not Path(pi_bin).is_file():
            raise EvalError("engine_unavailable", f"找不到 Pi 可执行文件：{pi_bin}", status=409)

        git_source = resolve_task_git_dir(task, data_dir)
        rollout_root = Path(os.path.realpath(tempfile.mkdtemp(prefix=f"ae2-pi-{str(task['id'])[:20]}-")))
        workdir = rollout_root / "repo"
        aux_bin = rollout_root / "aux_bin"
        scratch_tmp = rollout_root / "tmp"
        aux_bin.mkdir(parents=True, exist_ok=True)
        scratch_tmp.mkdir(parents=True, exist_ok=True)

        try:
            export_pristine_base_commit(
                git_repo_path=git_source,
                base_commit=str(task["base_commit"]),
                dest_dir=workdir,
                init_single_commit_git=True,
            )
            venv_dir = ensure_isolated_python_env(task, data_dir, target_editable_dir=workdir)
            venv_bin = venv_dir / "bin"
            venv_python = venv_bin / "python"

            # 注入快照声明的 ACI 辅助工具（如 se_symbols.py / se_slice.py / se_find_tests.py / se_error_digest.py）
            for tool_name in snapshot.get("aux_tools") or []:
                clean_tool = os.path.basename(str(tool_name))
                src = ACI_ASSETS_DIR / clean_tool
                if src.is_file():
                    dst = aux_bin / clean_tool
                    shutil.copyfile(src, dst)
                    os.chmod(dst, 0o755)

            # 准备挂载的自定义 .ts 插件副本（防止插件位于被封禁的 PROJECT_ROOT 内无法被沙盒读取）
            staged_snapshot = dict(snapshot)
            staged_exts: list[str] = []
            ext_stage_dir = rollout_root / "extensions"
            ext_stage_dir.mkdir(parents=True, exist_ok=True)
            for idx, ext in enumerate(snapshot.get("pi_extensions") or []):
                ext_str = str(ext).strip()
                if not ext_str:
                    continue
                if ext_str.startswith("builtin:"):
                    staged_exts.append(ext_str)
                    continue
                ext_path = Path(ext_str).expanduser()
                if not ext_path.is_absolute():
                    ext_path = (PROJECT_ROOT / ext_path).resolve()
                if ext_path.is_file():
                    dst_ext = ext_stage_dir / f"{idx}_{ext_path.name}"
                    shutil.copyfile(ext_path, dst_ext)
                    staged_exts.append(str(dst_ext))
            staged_snapshot["pi_extensions"] = staged_exts

            budget = snapshot.get("budget") or {}
            timeout_s = max(20, min(int(budget.get("timeout_s") or 240), 900))
            psc = snapshot.get("pre_submit_check") or {}
            max_retries = int(psc.get("max_retries") or 0) if psc.get("enabled") else 0
            checks_list = [str(c) for c in (psc.get("checks") or [])] if psc.get("enabled") else []

            sys_append = str(snapshot.get("system_prompt_append") or "").strip()
            sys_prompt_file: Path | None = None
            if sys_append:
                sys_prompt_file = rollout_root / "append_system_prompt.txt"
                sys_prompt_file.write_text(sys_append + "\n", encoding="utf-8")

            plugin_params = (snapshot.get("extra_config") or {}).get("plugin_params") or {}
            clean_env = {
                "HOME": str(Path.home()),
                "PATH": os.pathsep.join(
                    [
                        str(aux_bin),
                        str(venv_bin),
                        str(Path(pi_bin).parent),
                        "/opt/homebrew/bin",
                        "/usr/local/bin",
                        "/usr/bin",
                        "/bin",
                        "/usr/sbin",
                        "/sbin",
                    ]
                ),
                "TMPDIR": str(scratch_tmp),
                "LANG": "en_US.UTF-8",
                "PI_CODING_AGENT_DIR": str(PI_AGENT_DIR),
                "GIT_TERMINAL_PROMPT": "0",
                "PYTHONDONTWRITEBYTECODE": "1",
                "AE_PLUGIN_CONFIG_JSON": json.dumps(plugin_params, ensure_ascii=False),
            }
            if (workdir / "src").is_dir():
                clean_env["PYTHONPATH"] = f"{workdir / 'src'}:{workdir}"
            else:
                clean_env["PYTHONPATH"] = str(workdir)

            # 如果被测目标仓库本身位于受保护路径下，也要确保被测原仓在沙盒内只读封禁（只允许访问导出的 workdir）
            extra_denies = [git_source] if git_source.is_dir() else []

            raw_attempts: list[str] = []
            attempts_meta: list[dict[str, Any]] = []
            pre_submit_history: list[dict[str, Any]] = []
            retry_feedback = ""
            patch_text = ""
            any_timed_out = False
            started_all = time.monotonic()

            for attempt_idx in range(1, max_retries + 2):
                if cancel_event.is_set():
                    break
                prompt = build_coding_task_prompt(task, retry_feedback)
                cli_cmd = self.build_cli_command(
                    pi_bin=pi_bin,
                    snapshot=staged_snapshot,
                    prompt=prompt,
                    sys_prompt_file=sys_prompt_file,
                )
                exec_res = run_sandboxed_command(
                    command=cli_cmd,
                    workdir=workdir,
                    env=clean_env,
                    timeout_s=timeout_s + 10,
                    cancel_event=cancel_event,
                    allow_read_extra=[rollout_root, venv_dir, PI_AGENT_DIR],
                    allow_write_extra=[workdir, scratch_tmp],
                    extra_deny_paths=extra_denies,
                    use_sandbox_exec=True,
                )
                raw_attempts.append(exec_res["stdout"])
                if exec_res["timed_out"]:
                    any_timed_out = True
                patch_text = extract_git_diff_head(workdir)

                checks_out: dict[str, tuple[bool, str]] = {}
                if checks_list and not exec_res["canceled"]:
                    checks_out = run_pre_submit_checks(
                        checks=checks_list,
                        task=task,
                        workdir=workdir,
                        patch_text=patch_text,
                        venv_python=venv_python,
                        git_source=git_source,
                    )
                formatted_checks = {k: {"ok": v[0], "detail": v[1][:500]} for k, v in checks_out.items()}
                pre_submit_history.append(formatted_checks)
                attempts_meta.append(
                    {
                        "attempt": attempt_idx,
                        "elapsed_s": exec_res["elapsed_s"],
                        "exit_code": exec_res["exit_code"],
                        "timed_out": exec_res["timed_out"],
                        "canceled": exec_res["canceled"],
                        "checks": formatted_checks,
                        "stderr_tail": redact((exec_res["stderr"] or "")[-400:]),
                    }
                )
                failing = {k: v for k, v in checks_out.items() if not v[0]}
                if failing and attempt_idx <= max_retries and not exec_res["canceled"]:
                    parts = [f"[{name}] failed:\n{detail[-800:]}" for name, (_, detail) in failing.items()]
                    retry_feedback = (
                        "Your previous attempt did not pass automated pre-submit checks:\n"
                        + "\n\n".join(parts)
                        + "\n\nInspect the current repository state, fix the remaining issue, and reply DONE."
                    )
                    continue
                break

            duration_total = round(time.monotonic() - started_all, 2)
            combined_jsonl = "\n".join(
                f'{{"type":"attempt_marker","attempt":{idx}}}\n{raw}'
                for idx, raw in enumerate(raw_attempts, start=1)
            )
            trajectory = parse_pi_jsonl_to_standard_trajectory(
                combined_jsonl,
                model_id=str(snapshot.get("model_id") or ""),
                snapshot_version=str(snapshot.get("version") or ""),
                task_id=str(task["id"]),
                duration_s=duration_total,
            )
            untracked = list_untracked_files(workdir)
            return {
                "canceled": cancel_event.is_set(),
                "timed_out": any_timed_out,
                "duration_s": duration_total,
                "model_patch": patch_text,
                "untracked_files": untracked[:20],
                "trajectory": trajectory,
                "attempts_meta": attempts_meta,
                "pre_submit_checks": pre_submit_history,
            }
        finally:
            shutil.rmtree(rollout_root, ignore_errors=True)


class DeepSeekHarnessAdapter(HarnessEngineAdapter):
    """DeepSeek Harness (DSH) 统一引擎适配器：整合本仓 dsh_trajectory.py 与 harbor_dsh.py。"""

    engine_type = "dsh"

    def _binary(self, snapshot: dict[str, Any] | None = None) -> str:
        extra = (snapshot or {}).get("extra_config") or {}
        configured = str(extra.get("binary_path") or "").strip()
        if configured:
            return configured
        return shutil.which("dsh") or ""

    def probe_health(self) -> dict[str, Any]:
        dsh_bin = self._binary()
        docker = probe_docker_daemon()
        harbor_archive = PROJECT_ROOT / ".terminal-bench" / "runtime-cache" / "dsh-runtime.tgz"
        cli_ok = False
        ver = ""
        if dsh_bin and Path(dsh_bin).is_file():
            try:
                proc = subprocess.run([dsh_bin, "--version"], capture_output=True, text=True, timeout=6, check=False)
                cli_ok = proc.returncode == 0
                ver = (proc.stdout or "").strip()[:60]
            except (OSError, subprocess.SubprocessError):
                cli_ok = False
        harbor_ok = harbor_archive.is_file() and docker["online"]
        ready = cli_ok or harbor_ok
        if cli_ok:
            msg = f"DSH CLI 就绪 ({ver or dsh_bin})"
        elif harbor_ok:
            msg = "DSH Harbor 容器运行包与 Docker 守护进程就绪"
        else:
            msg = f"本机未检测到 dsh CLI 或 dsh-runtime.tgz 运行包（{docker['message']}）"
        return {
            "engine_type": self.engine_type,
            "ready": ready,
            "cli_ready": cli_ok,
            "harbor_archive_ready": harbor_archive.is_file(),
            "docker_online": docker["online"],
            "binary_path": dsh_bin,
            "version": ver,
            "message": msg,
        }

    def execute_git_task(
        self,
        *,
        snapshot: dict[str, Any],
        task: dict[str, Any],
        data_dir: Path,
        cancel_event: threading.Event,
    ) -> dict[str, Any]:
        dsh_bin = self._binary(snapshot)
        if not dsh_bin or not Path(dsh_bin).is_file():
            raise EvalError(
                "engine_unavailable",
                "本机尚未安装 dsh CLI 可执行文件，无法直接运行本地 Git 沙盒评测（请配置 binary_path 或使用 Pi / Codex 引擎）",
                status=409,
            )
        git_source = resolve_task_git_dir(task, data_dir)
        rollout_root = Path(os.path.realpath(tempfile.mkdtemp(prefix=f"ae2-dsh-{str(task['id'])[:20]}-")))
        workdir = rollout_root / "repo"
        session_dir = rollout_root / "sessions"
        scratch_tmp = rollout_root / "tmp"
        session_dir.mkdir(parents=True, exist_ok=True)
        scratch_tmp.mkdir(parents=True, exist_ok=True)

        try:
            export_pristine_base_commit(
                git_repo_path=git_source,
                base_commit=str(task["base_commit"]),
                dest_dir=workdir,
                init_single_commit_git=True,
            )
            venv_dir = ensure_isolated_python_env(task, data_dir, target_editable_dir=workdir)
            prompt = build_coding_task_prompt(task)
            sys_append = str(snapshot.get("system_prompt_append") or "").strip()
            if sys_append:
                prompt = f"{sys_append}\n\n{prompt}"

            timeout_s = max(20, min(int((snapshot.get("budget") or {}).get("timeout_s") or 240), 900))
            clean_env = {
                "HOME": str(Path.home()),
                "PATH": os.pathsep.join([str(venv_dir / "bin"), "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"]),
                "TMPDIR": str(scratch_tmp),
                "DSH_SESSION_ROOT": str(session_dir),
                "DSH_EVAL_SESSION_ROOT": str(session_dir),
                "DSH_TELEMETRY_DISABLED": "1",
                "DSH_PERMISSION_MODE": "danger-full-access",
            }
            for env_key in ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL"):
                if os.environ.get(env_key):
                    clean_env[env_key] = os.environ[env_key]

            cmd = [dsh_bin, "--profile", "headless", prompt]
            started = time.monotonic()
            exec_res = run_sandboxed_command(
                command=cmd,
                workdir=workdir,
                env=clean_env,
                timeout_s=timeout_s,
                cancel_event=cancel_event,
                allow_read_extra=[rollout_root, venv_dir],
                allow_write_extra=[workdir, session_dir, scratch_tmp],
                extra_deny_paths=[git_source] if git_source.is_dir() else [],
                use_sandbox_exec=True,
            )
            duration_s = round(time.monotonic() - started, 2)
            patch_text = extract_git_diff_head(workdir)
            trajectory = parse_dsh_sessions_to_standard_trajectory(
                session_dir,
                model_id=str(snapshot.get("model_id") or ""),
                snapshot_version=str(snapshot.get("version") or ""),
                task_id=str(task["id"]),
                duration_s=duration_s,
            )
            return {
                "canceled": exec_res["canceled"],
                "timed_out": exec_res["timed_out"],
                "duration_s": duration_s,
                "model_patch": patch_text,
                "untracked_files": list_untracked_files(workdir)[:20],
                "trajectory": trajectory,
                "attempts_meta": [
                    {
                        "attempt": 1,
                        "elapsed_s": exec_res["elapsed_s"],
                        "exit_code": exec_res["exit_code"],
                        "timed_out": exec_res["timed_out"],
                    }
                ],
                "pre_submit_checks": [],
            }
        finally:
            shutil.rmtree(rollout_root, ignore_errors=True)


class CodexAdapter(HarnessEngineAdapter):
    """外部标杆引擎：封装 codex exec --json 非交互执行与 git diff 提取。"""

    engine_type = "codex"

    def _binary(self, snapshot: dict[str, Any] | None = None) -> str:
        extra = (snapshot or {}).get("extra_config") or {}
        configured = str(extra.get("binary_path") or "").strip()
        if configured and Path(configured).is_file():
            return configured
        if Path(DEFAULT_CODEX_BIN).is_file():
            return DEFAULT_CODEX_BIN
        return shutil.which("codex") or DEFAULT_CODEX_BIN

    def probe_health(self) -> dict[str, Any]:
        codex_bin = self._binary()
        if not Path(codex_bin).is_file():
            return {
                "engine_type": self.engine_type,
                "ready": False,
                "binary_path": codex_bin,
                "auth_present": False,
                "version": "",
                "message": "本机未找到 codex CLI 可执行文件",
            }
        try:
            proc = subprocess.run([codex_bin, "--version"], capture_output=True, text=True, timeout=8, check=False)
            ver = (proc.stdout or proc.stderr or "").strip().splitlines()[0] if (proc.stdout or proc.stderr) else "installed"
            bin_ok = proc.returncode == 0
        except (OSError, subprocess.SubprocessError) as exc:
            return {
                "engine_type": self.engine_type,
                "ready": False,
                "binary_path": codex_bin,
                "auth_present": False,
                "version": "",
                "message": f"codex CLI 启动失败：{exc}",
            }
        # 仅检查路径是否存在布尔值，绝不读取 auth.json 文件内容！
        codex_home = Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex"))
        auth_present = (codex_home / "auth.json").is_file() or (codex_home / "config.toml").is_file()
        return {
            "engine_type": self.engine_type,
            "ready": bin_ok and auth_present,
            "binary_path": codex_bin,
            "auth_present": auth_present,
            "version": ver[:80],
            "message": f"Codex 引擎就绪 ({ver[:32]})" if (bin_ok and auth_present) else f"Codex CLI 已安装 ({ver[:32]})，待配置本地登录态",
        }

    def execute_git_task(
        self,
        *,
        snapshot: dict[str, Any],
        task: dict[str, Any],
        data_dir: Path,
        cancel_event: threading.Event,
    ) -> dict[str, Any]:
        codex_bin = self._binary(snapshot)
        if not Path(codex_bin).is_file():
            raise EvalError("engine_unavailable", f"找不到 Codex CLI：{codex_bin}", status=409)

        git_source = resolve_task_git_dir(task, data_dir)
        rollout_root = Path(os.path.realpath(tempfile.mkdtemp(prefix=f"ae2-codex-{str(task['id'])[:20]}-")))
        workdir = rollout_root / "repo"
        scratch_tmp = rollout_root / "tmp"
        scratch_tmp.mkdir(parents=True, exist_ok=True)

        try:
            export_pristine_base_commit(
                git_repo_path=git_source,
                base_commit=str(task["base_commit"]),
                dest_dir=workdir,
                init_single_commit_git=True,
            )
            venv_dir = ensure_isolated_python_env(task, data_dir, target_editable_dir=workdir)
            prompt = build_coding_task_prompt(task)
            sys_append = str(snapshot.get("system_prompt_append") or "").strip()
            if sys_append:
                prompt = f"{sys_append}\n\n{prompt}"

            model_id = str(snapshot.get("model_id") or "").strip()
            short_model = model_id.split("/", 1)[1] if model_id.startswith("openai/") else model_id
            cmd = [
                codex_bin,
                "exec",
                "--json",
                "--ephemeral",
                "--dangerously-bypass-approvals-and-sandbox",
                "-C",
                str(workdir),
            ]
            if short_model and short_model != "default":
                cmd.extend(["-c", f'model="{short_model}"'])
            cmd.append(prompt)

            codex_home = Path(os.environ.get("CODEX_HOME") or (Path.home() / ".codex"))
            timeout_s = max(20, min(int((snapshot.get("budget") or {}).get("timeout_s") or 240), 900))
            clean_env = {
                "HOME": str(Path.home()),
                "PATH": os.pathsep.join([str(venv_dir / "bin"), str(Path(codex_bin).parent), "/opt/homebrew/bin", "/usr/bin", "/bin"]),
                "TMPDIR": str(scratch_tmp),
                "LANG": "en_US.UTF-8",
                "GIT_TERMINAL_PROMPT": "0",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            started = time.monotonic()
            exec_res = run_sandboxed_command(
                command=cmd,
                workdir=workdir,
                env=clean_env,
                timeout_s=timeout_s,
                cancel_event=cancel_event,
                allow_read_extra=[rollout_root, venv_dir, codex_home],
                allow_write_extra=[workdir, scratch_tmp, codex_home],
                extra_deny_paths=[git_source] if git_source.is_dir() else [],
                use_sandbox_exec=True,
            )
            duration_s = round(time.monotonic() - started, 2)
            patch_text = extract_git_diff_head(workdir)
            trajectory = parse_codex_jsonl_to_standard_trajectory(
                exec_res["stdout"],
                model_id=model_id or "codex-default",
                snapshot_version=str(snapshot.get("version") or "v0"),
                task_id=str(task["id"]),
                duration_s=duration_s,
            )
            return {
                "canceled": exec_res["canceled"],
                "timed_out": exec_res["timed_out"],
                "duration_s": duration_s,
                "model_patch": patch_text,
                "untracked_files": list_untracked_files(workdir)[:20],
                "trajectory": trajectory,
                "attempts_meta": [
                    {
                        "attempt": 1,
                        "elapsed_s": exec_res["elapsed_s"],
                        "exit_code": exec_res["exit_code"],
                        "timed_out": exec_res["timed_out"],
                        "stderr_tail": redact((exec_res["stderr"] or "")[-400:]),
                    }
                ],
                "pre_submit_checks": [],
            }
        finally:
            shutil.rmtree(rollout_root, ignore_errors=True)


class OpenHarnessAdapter(HarnessEngineAdapter):
    """Run one isolated sidecar per trial. Snapshot config overrides adapter defaults."""

    engine_type = "openharness"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = dict(config or {})

    def probe_health(self) -> dict[str, Any]:
        result = {"engine_type": self.engine_type, "ready": False, "binary_path": "", "version": ""}
        try:
            binary = openharness_driver.find_binary()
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
        binary = openharness_driver.find_binary()
        config = openharness_driver.snapshot_config(snapshot, self.config)
        for key in ("trial_id", "trace_id"):
            if key in snapshot:
                config[key] = snapshot[key]
        profile = openharness_driver.resolve_profile(config)
        git_source = resolve_task_git_dir(task, data_dir)
        with tempfile.TemporaryDirectory(prefix="ae2-openharness-") as tmp:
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

            with openharness_driver.trial_files(workdir, config.get("experience_pack_path")):
                config["experience"] = openharness_driver.configure_experience(workdir, profile, config)
                trajectory = openharness_driver.run_trial(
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


ENGINE_ADAPTERS: dict[str, HarnessEngineAdapter] = {
    adapter.engine_type: adapter
    for adapter in (PiAdapter(), DeepSeekHarnessAdapter(), CodexAdapter(), OpenHarnessAdapter())
}


def get_engine_adapter(engine_type: str) -> HarnessEngineAdapter:
    adapter = ENGINE_ADAPTERS.get(engine_type)
    if adapter is None:
        raise EvalError("unknown_engine", f"不支持的评测引擎类型：{engine_type}")
    return adapter


def probe_all_engines(*, include_openharness: bool = True) -> list[dict[str, Any]]:
    engines = ("pi", "codex", "dsh", "openharness") if include_openharness else ("pi", "codex", "dsh")
    return [ENGINE_ADAPTERS[k].probe_health() for k in engines]
