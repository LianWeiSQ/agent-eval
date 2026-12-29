from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from ..common import EvalError, redact
from ..models_catalog import scan_available_models
from ..sandbox import (
    ACI_ASSETS_DIR,
    PROJECT_ROOT,
    ensure_isolated_python_env,
    export_pristine_base_commit,
    extract_git_diff_head,
    list_untracked_files,
    resolve_task_git_dir,
    run_sandboxed_command,
)
from ..trajectory import parse_pi_jsonl_to_standard_trajectory
from .base import (
    HarnessEngineAdapter,
    build_coding_task_prompt,
    run_pre_submit_checks,
    set_process_status,
)

DEFAULT_PI_BIN = os.environ.get("PI_BIN") or shutil.which("pi") or str(Path.home() / ".local" / "bin" / "pi")
PI_AGENT_DIR = Path.home() / ".pi" / "agent"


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
                    extra_deny_paths=[*extra_denies, data_dir],
                    use_sandbox_exec=True, allow_git_index_write=True,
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
            if attempts_meta:
                set_process_status(trajectory, attempts_meta[-1])
            else:
                trajectory["stop_reason"] = "cancelled"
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
