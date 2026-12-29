from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from ..benchmarks_ingestor import probe_docker_daemon
from ..common import EvalError
from ..sandbox import (
    PROJECT_ROOT,
    ensure_isolated_python_env,
    export_pristine_base_commit,
    extract_git_diff_head,
    list_untracked_files,
    resolve_task_git_dir,
    run_sandboxed_command,
)
from ..trajectory import parse_dsh_sessions_to_standard_trajectory
from .base import HarnessEngineAdapter, build_coding_task_prompt, set_process_status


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
                extra_deny_paths=[git_source, data_dir],
                use_sandbox_exec=True, allow_git_index_write=True,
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
            set_process_status(trajectory, exec_res)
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
