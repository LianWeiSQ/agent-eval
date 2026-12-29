"""Shared black-box engine protocol, task prompt and local verification."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from ..common import EvalError, redact
from ..sandbox import (
    ensure_isolated_python_env,
    export_pristine_base_commit,
    extract_git_diff_head,
    list_untracked_files,
    resolve_task_git_dir,
    run_sandboxed_command,
)
from ..verifier import apply_unified_patch, patch_touched_files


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


def set_process_status(trajectory: dict, result: dict) -> None:
    if result["canceled"]:
        trajectory["stop_reason"] = "cancelled"
    elif result["timed_out"] or result["exit_code"]:
        trajectory["stop_reason"] = "failed"


class JsonCliAdapter(HarnessEngineAdapter):
    """One isolated workspace per streaming CLI invocation."""
    provider_keys: tuple[str, ...] = ()

    @abstractmethod
    def _binary(self, snapshot: dict | None = None) -> str: ...

    @abstractmethod
    def config_dir(self) -> Path: ...

    @abstractmethod
    def build_cli_command(self, binary: str, model_id: str, prompt: str, workdir: Path) -> list[str]: ...

    @abstractmethod
    def parse_trajectory(self, stdout: str, **kwargs: Any) -> dict: ...

    def execute_git_task(
        self,
        *,
        snapshot: dict[str, Any],
        task: dict[str, Any],
        data_dir: Path,
        cancel_event: threading.Event,
    ) -> dict[str, Any]:
        binary = self._binary(snapshot)
        if not Path(binary).is_file():
            raise EvalError("engine_unavailable", f"找不到 {self.engine_type} CLI：{binary}", status=409)

        git_source = resolve_task_git_dir(task, data_dir)
        rollout_root = Path(os.path.realpath(tempfile.mkdtemp(prefix=f"ae2-{self.engine_type}-{str(task['id'])[:20]}-")))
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
            cmd = self.build_cli_command(binary, model_id, prompt, workdir)
            home = self.config_dir()
            timeout_s = max(20, min(int((snapshot.get("budget") or {}).get("timeout_s") or 240), 900))
            clean_env = {
                "HOME": str(Path.home()),
                "PATH": os.pathsep.join([str(venv_dir / "bin"), str(Path(binary).parent), "/opt/homebrew/bin", "/usr/bin", "/bin"]),
                "TMPDIR": str(scratch_tmp),
                "LANG": "en_US.UTF-8",
                "GIT_TERMINAL_PROMPT": "0",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            for key in self.provider_keys:
                if os.getenv(key):
                    clean_env[key] = os.environ[key]
            started = time.monotonic()
            exec_res = run_sandboxed_command(
                command=cmd,
                workdir=workdir,
                env=clean_env,
                timeout_s=timeout_s,
                cancel_event=cancel_event,
                allow_read_extra=[rollout_root, venv_dir, home],
                allow_write_extra=[workdir, scratch_tmp, home],
                extra_deny_paths=[git_source, data_dir],
                use_sandbox_exec=True, allow_git_index_write=True,
            )
            duration_s = round(time.monotonic() - started, 2)
            patch_text = extract_git_diff_head(workdir)
            trajectory = self.parse_trajectory(
                exec_res["stdout"],
                model_id=model_id or f"{self.engine_type}-default",
                snapshot_version=str(snapshot.get("version") or "v0"),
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
                        "stderr_tail": redact((exec_res["stderr"] or "")[-400:]),
                    }
                ],
                "pre_submit_checks": [],
            }
        finally:
            shutil.rmtree(rollout_root, ignore_errors=True)
