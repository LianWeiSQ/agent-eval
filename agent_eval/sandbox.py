"""极速零泄露本地沙盒（git archive 纯净检出 base_commit + 独立 uv/Python 环境 + macOS sandbox-exec）。

安全与零泄露设计：
1. 被测 Agent 工作目录通过 `git archive <base_commit>` 导出，再于临时目录内部初始化单提交基线 `.git`：
   - 彻底剥离原仓库未来提交历史、分支与 reflog（`git log --all` 仅能看到单条 base 快照）；
   - Agent 在沙盒内仍可正常执行 `git status` / `git diff` 自检；
   - 外层通过 `git diff HEAD` 仅提取已跟踪文件的修改，任何未跟踪临时脚本不会混入 `model_patch`。
2. macOS `sandbox-exec` 严禁被测 Agent 进程读取：
   - 本平台项目根目录（含 `.data/` 数据库、测试补丁、判分器源码）；
   - HuggingFace 数据集缓存目录（`~/.cache/huggingface`）。
3. 严禁向沙盒注入 `os.environ` 中的明文密钥，采用最小干净环境变量集运行。
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from .benchmarks_ingestor import has_local_bare_repo
from .common import EvalError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ACI_ASSETS_DIR = Path(__file__).resolve().parent / "aci_assets"
UV_BIN = shutil.which("uv") or "/opt/homebrew/bin/uv"
SANDBOX_EXEC_BIN = "/usr/bin/sandbox-exec"

# SWE-bench_Lite 6 大高频仓库的本地 Python 环境规格（与黄金校验完全一致，独立建于 .data/venvs/）
SWEBENCH_SPECS: dict[str, dict[str, Any]] = {
    "psf/requests": {
        "python": "3.9",
        "deps": [
            "pytest==6.2.5",
            "pytest-timeout",
            "pytest-httpbin==2.0.0",
            "httpbin==0.7.0",
            "Werkzeug==2.0.3",
            "Flask==2.0.3",
            "itsdangerous==2.0.1",
            "Jinja2==3.0.3",
            "MarkupSafe==2.0.1",
            "click==7.1.2",
            "urllib3<2",
            "chardet",
            "idna<4",
            "certifi",
            "PySocks",
        ],
        "test_args": ["--timeout=45"],
    },
    "pallets/flask": {
        "python": "3.11",
        "deps": [
            "pytest==6.2.5",
            "pytest-timeout",
            "setuptools==65.5.1",
            "Werkzeug==2.3.7",
            "Jinja2==3.1.2",
            "itsdangerous==2.1.2",
            "click==8.1.3",
            "MarkupSafe==2.1.3",
            "blinker",
            "python-dotenv",
        ],
        "test_args": ["--timeout=45"],
    },
    "pytest-dev/pytest": {
        "python": "3.11",
        "deps": ["hypothesis==6.56.4", "attrs", "pygments", "mock", "setuptools==68.1.2", "setuptools_scm==7.1.0"],
        "test_args": ["-p", "no:cacheprovider"],
    },
    "sphinx-doc/sphinx": {
        "python": "3.11",
        "deps": [
            "pytest==7.4.4",
            "pytest-timeout",
            "docutils==0.20.1",
            "jinja2==3.1.3",
            "markupsafe==2.1.5",
            "pygments",
            "babel==2.13.1",
            "alabaster",
            "imagesize",
            "requests",
            "packaging",
            "snowballstemmer",
            "sphinxcontrib-applehelp==1.0.8",
            "sphinxcontrib-devhelp==1.0.6",
            "sphinxcontrib-htmlhelp==2.0.5",
            "sphinxcontrib-qthelp==1.0.7",
            "sphinxcontrib-serializinghtml==1.1.10",
            "defusedxml",
            "setuptools==68.1.2",
        ],
        "test_args": ["--timeout=45"],
    },
    "pylint-dev/pylint": {
        "python": "3.11",
        "deps": ["pytest==7.4.4", "pytest-timeout", "setuptools", "astroid==2.15.8", "py==1.11.0"],
        "test_args": ["--timeout=45"],
    },
    "mwaskom/seaborn": {
        "python": "3.11",
        "deps": ["pytest==7.4.4", "pytest-timeout", "numpy<2", "pandas<2.2", "matplotlib<3.9", "scipy", "statsmodels"],
        "test_args": ["--timeout=45"],
    },
}


def resolve_task_git_dir(task: dict[str, Any], data_dir: Path) -> Path:
    """定位用于只读 `git archive` 的本地 Git 仓库路径或 `.data/repos/` 自包含 bare 缓存路径。"""
    repo_name = str(task.get("repo") or "").strip()
    if task.get("suite_id") == "swebench-lite" and repo_name:
        ok, bare = has_local_bare_repo(repo_name, data_dir)
        if ok:
            return Path(bare)
    repo_path = str(task.get("repo_path") or "").strip()
    if repo_path:
        p = Path(repo_path).expanduser()
        if p.is_dir():
            return p
    if repo_name:
        ok, bare = has_local_bare_repo(repo_name, data_dir)
        if ok:
            return Path(bare)
    raise EvalError(
        "repo_cache_missing",
        f"题目 {task.get('id')} 对应的本地 Git 仓库缓存尚未准备：{repo_name or repo_path}",
        status=400,
    )


def export_pristine_base_commit(
    *,
    git_repo_path: Path,
    base_commit: str,
    dest_dir: Path,
    init_single_commit_git: bool = False,
) -> Path:
    """使用只读 `git archive` 将指定 base_commit 导出到目标纯净目录（绝不写入源仓库）。"""
    dest_dir.mkdir(parents=True, exist_ok=True)
    is_bare = (git_repo_path / "HEAD").is_file() and not (git_repo_path / ".git").exists()
    git_cmd = (
        ["git", "--git-dir", str(git_repo_path), "archive", base_commit]
        if is_bare
        else ["git", "-C", str(git_repo_path), "archive", base_commit]
    )
    tar_proc = subprocess.Popen(git_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    untar_proc = subprocess.Popen(
        ["tar", "-x", "-C", str(dest_dir)],
        stdin=tar_proc.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert tar_proc.stdout is not None
    tar_proc.stdout.close()
    _, untar_err = untar_proc.communicate(timeout=60)
    _, tar_err = tar_proc.communicate(timeout=60)
    if tar_proc.returncode != 0 or untar_proc.returncode != 0:
        detail = (tar_err.decode("utf-8", errors="replace") + " " + untar_err.decode("utf-8", errors="replace")).strip()
        raise RuntimeError(f"git archive 导出 {base_commit[:12]} 失败：{detail[-500:]}")

    if init_single_commit_git:
        git_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin:/opt/homebrew/bin"),
            "HOME": tempfile.gettempdir(),
            "GIT_AUTHOR_NAME": "agent-eval",
            "GIT_AUTHOR_EMAIL": "eval@local",
            "GIT_COMMITTER_NAME": "agent-eval",
            "GIT_COMMITTER_EMAIL": "eval@local",
            "GIT_CONFIG_NOSYSTEM": "1",
        }
        subprocess.run(["git", "init", "-q"], cwd=dest_dir, env=git_env, check=True, capture_output=True)
        subprocess.run(["git", "add", "-A"], cwd=dest_dir, env=git_env, check=True, capture_output=True)
        subprocess.run(
            ["git", "commit", "-qm", f"base {base_commit[:12]}", "--no-gpg-sign"],
            cwd=dest_dir,
            env=git_env,
            check=True,
            capture_output=True,
        )
    return dest_dir


def extract_git_diff_head(workdir: Path) -> str:
    """仅提取已跟踪文件的修改 (git diff HEAD)，自动排除未跟踪草稿文件。"""
    completed = subprocess.run(
        ["git", "diff", "HEAD"],
        cwd=workdir,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    return completed.stdout or ""


def list_untracked_files(workdir: Path) -> list[str]:
    completed = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=workdir,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
        check=False,
    )
    out: list[str] = []
    for line in (completed.stdout or "").splitlines():
        if line.startswith("?? "):
            out.append(line[3:].strip())
    return out


def ensure_isolated_python_env(task: dict[str, Any], data_dir: Path, *, target_editable_dir: Path | None = None) -> Path:
    """在沙盒外部（/tmp 独立缓存目录或 .data 隔离区外可读路径）准备任务的独立 uv Python 虚拟环境。

    注意：把任务虚拟环境放在系统临时缓存根目录 `/tmp/agent-eval-v2-venvs/` 下，
    可确保 `sandbox-exec` 在完全封禁 `PROJECT_ROOT`（含 `.data/` 与源码）的同时，
    被测 Agent 仍能正常调用该任务独立的 `python` / `pytest`！
    """
    venv_cache_root = Path(os.path.realpath(tempfile.gettempdir())) / "agent-eval-v2-venvs"
    venv_cache_root.mkdir(parents=True, exist_ok=True)

    suite_id = str(task.get("suite_id") or "")
    repo = str(task.get("repo") or "")
    ver = str((task.get("verifier_config") or {}).get("version") or "")

    if suite_id == "swebench-lite" and repo in SWEBENCH_SPECS:
        spec = SWEBENCH_SPECS[repo]
        py_ver = spec["python"]
        deps = list(spec["deps"])
        if repo == "pytest-dev/pytest":
            py_ver = "3.11" if ver.startswith(("8", "7")) else "3.9"
            if ver.startswith(("8.", "7.4")):
                deps = [d for d in deps if not d.startswith("hypothesis")] + [
                    "hypothesis",
                    "pluggy==1.3.0",
                    "iniconfig==2.0.0",
                    "packaging==23.1",
                    "exceptiongroup==1.1.3",
                    "tomli==2.0.1",
                ]
            elif ver.startswith(("7.0", "7.1", "7.2")):
                deps += ["pluggy==0.13.1", "attrs==23.1.0", "iniconfig==2.0.0", "packaging==23.1", "py==1.11.0", "tomli==2.0.1"]
            else:
                deps += [
                    "pluggy==0.13.1",
                    "attrs==19.3.0",
                    "iniconfig==2.0.0",
                    "more-itertools",
                    "wcwidth",
                    "packaging==23.1",
                    "py==1.11.0",
                    "six",
                    "atomicwrites",
                ]
        elif repo == "pylint-dev/pylint":
            deps = [d for d in deps if not d.startswith("astroid")]
            if ver.startswith("2.13"):
                deps.append("astroid==2.11.7")
            elif ver.startswith("2.14"):
                deps.append("astroid==2.12.13")
            else:
                deps.append("astroid==2.15.8")
            deps += ["tomlkit", "toml", "dill", "platformdirs", "isort<6", "mccabe", "typing-extensions"]
        elif repo == "sphinx-doc/sphinx" and ver in {"3.1", "3.2", "3.3", "3.4", "3.5", "4.0", "5.0", "5.1"}:
            deps = [d for d in deps if not d.startswith(("docutils", "alabaster", "jinja2", "markupsafe", "babel", "sphinxcontrib"))]
            deps += [
                "docutils==0.17.1",
                "alabaster==0.7.12",
                "jinja2==3.0.3",
                "markupsafe==2.0.1",
                "babel==2.9.1",
                "sphinxcontrib-applehelp==1.0.2",
                "sphinxcontrib-devhelp==1.0.2",
                "sphinxcontrib-htmlhelp==1.0.3" if not ver.startswith("5.") else "sphinxcontrib-htmlhelp==2.0.0",
                "sphinxcontrib-qthelp==1.0.3",
                "sphinxcontrib-serializinghtml==1.1.5",
                "html5lib",
                "cython",
            ]
        safe_tid = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(task.get("id") or repo))[:42]
        env_key = hashlib.sha256(f"{repo}|{ver}|{py_ver}|{'|'.join(sorted(deps))}".encode("utf-8")).hexdigest()[:10]
        venv_dir = venv_cache_root / f"swe-{safe_tid}-{env_key}"
        vpy = venv_dir / "bin" / "python"
        marker = venv_dir / ".deps_ok"
        pkg_marker = venv_dir / ".pkg_deps_ok"
        if not vpy.is_file():
            subprocess.run([UV_BIN, "venv", "--python", py_ver, str(venv_dir)], check=True, capture_output=True)
        if not marker.is_file():
            subprocess.run([UV_BIN, "pip", "install", "--python", str(vpy), *deps], check=True, capture_output=True, timeout=600)
            marker.write_text(env_key, encoding="utf-8")
        _install_outcomes_plugin_into_venv(venv_dir)
        if target_editable_dir is not None:
            if not pkg_marker.is_file():
                _install_editable_with_pkg_deps_once(vpy, target_editable_dir, deps=deps, repo=repo, version=ver)
                pkg_marker.write_text("ok", encoding="utf-8")
            else:
                _point_editable_install(vpy, target_editable_dir, repo=repo, version=ver)
        return venv_dir

    # 自定义 Git 仓库任务（轻量极速 Python + pytest 独立环境）
    venv_dir = venv_cache_root / "custom-py-default"
    vpy = venv_dir / "bin" / "python"
    marker = venv_dir / ".deps_ok"
    if not vpy.is_file():
        subprocess.run([UV_BIN, "venv", "--python", sys.executable, str(venv_dir)], check=True, capture_output=True)
    if not marker.is_file():
        # 优先使用本地离线 wheel 缓存安装 pytest，快速无网络依赖
        res = subprocess.run(
            [UV_BIN, "pip", "install", "--offline", "--python", str(vpy), "pytest"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            subprocess.run(
                [UV_BIN, "pip", "install", "--python", str(vpy), "pytest"],
                capture_output=True,
                text=True,
                check=True,
                timeout=120,
            )
        marker.write_text("pytest-ready", encoding="utf-8")
    _install_outcomes_plugin_into_venv(venv_dir)
    if target_editable_dir is not None and (
        (target_editable_dir / "pyproject.toml").is_file() or (target_editable_dir / "setup.py").is_file()
    ):
        subprocess.run(
            [UV_BIN, "pip", "install", "--python", str(vpy), "--no-deps", "--no-build-isolation", "-e", str(target_editable_dir)],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
    return venv_dir


def _install_outcomes_plugin_into_venv(venv_dir: Path) -> None:
    plugin_src = ACI_ASSETS_DIR / "pytest_outcomes_plugin.py"
    if not plugin_src.is_file():
        return
    for sp in venv_dir.glob("lib/python*/site-packages"):
        dst = sp / "pytest_outcomes_plugin.py"
        if not dst.is_file() or dst.read_bytes() != plugin_src.read_bytes():
            shutil.copyfile(plugin_src, dst)


def _install_editable_with_pkg_deps_once(
    vpy: Path,
    target_dir: Path,
    *,
    deps: list[str],
    repo: str = "",
    version: str = "",
) -> None:
    env = os.environ.copy()
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    if repo == "pytest-dev/pytest" and version:
        env["SETUPTOOLS_SCM_PRETEND_VERSION"] = f"{version}.0"
        env["SETUPTOOLS_SCM_PRETEND_VERSION_FOR_PYTEST"] = f"{version}.0"
    r = subprocess.run(
        [UV_BIN, "pip", "install", "--python", str(vpy), "--reinstall", "-e", str(target_dir)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )
    if r.returncode != 0:
        _point_editable_install(vpy, target_dir, repo=repo, version=version)
    # 重新应用显式版本约束，然后再把当前目标源码目录设为最终 editable 包（防止被 PyPI 同名包覆盖）
    subprocess.run(
        [UV_BIN, "pip", "install", "--python", str(vpy), *deps],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )
    _point_editable_install(vpy, target_dir, repo=repo, version=version)


def _point_editable_install(vpy: Path, target_dir: Path, *, repo: str = "", version: str = "") -> None:
    env = os.environ.copy()
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    if repo == "pytest-dev/pytest" and version:
        env["SETUPTOOLS_SCM_PRETEND_VERSION"] = f"{version}.0"
        env["SETUPTOOLS_SCM_PRETEND_VERSION_FOR_PYTEST"] = f"{version}.0"
    r1 = subprocess.run(
        [UV_BIN, "pip", "install", "--python", str(vpy), "--no-deps", "--reinstall", "-e", str(target_dir)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )
    if r1.returncode != 0:
        subprocess.run(
            [UV_BIN, "pip", "install", "--python", str(vpy), "--no-deps", "--reinstall", "--no-build-isolation", "-e", str(target_dir)],
            capture_output=True,
            text=True,
            env=env,
            timeout=300,
            check=False,
        )


def build_sandbox_profile(
    *,
    workdir: Path,
    allow_read_extra: list[Path] | None = None,
    allow_write_extra: list[Path] | None = None,
    extra_deny_paths: list[Path] | None = None,
    allow_git_index_write: bool = False,
) -> str:
    """生成 macOS sandbox-exec 零泄露策略：显式封禁 .data、判分器源码、HF 缓存与其他工作区。"""
    deny_candidates = [
        PROJECT_ROOT,
        PROJECT_ROOT / ".data",
        Path.home() / ".cache" / "huggingface",
        *(extra_deny_paths or []),
    ]
    def escape(path: Path) -> str:
        return os.path.realpath(path).replace("\\", "\\\\").replace('"', '\\"')

    real_denies: list[str] = []
    for p in deny_candidates:
        rp = escape(p)
        if rp not in real_denies:
            real_denies.append(rp)

    lines = ["(version 1)", "(allow default)"]
    if real_denies:
        subpaths = " ".join(f'(subpath "{rp}")' for rp in real_denies)
        lines.append(f"(deny file-read* {subpaths})")
        lines.append(f"(deny file-write* {subpaths})")

    for p in [workdir, *(allow_read_extra or [])]:
        rp = escape(p)
        lines.append(f'(allow file-read* (subpath "{rp}"))')
    if allow_git_index_write:
        lines.extend(['(deny file-write*)', '(allow file-write* (literal "/dev/null"))'])
    for p in [workdir, *(allow_write_extra or [])]:
        rp = escape(p)
        lines.append(f'(allow file-write* (subpath "{rp}"))')
    git = f"{escape(workdir)}/.git"
    lines.append(f'(deny file-write* (subpath "{git}"))')
    if allow_git_index_write:
        lines.append(f'(allow file-write* (literal "{git}/index") (literal "{git}/index.lock"))')
    return "\n".join(lines) + "\n"


def run_sandboxed_command(
    *,
    command: list[str],
    workdir: Path,
    env: dict[str, str],
    timeout_s: int,
    cancel_event: threading.Event | None = None,
    allow_read_extra: list[Path] | None = None,
    allow_write_extra: list[Path] | None = None,
    extra_deny_paths: list[Path] | None = None,
    allow_git_index_write: bool = False,
    use_sandbox_exec: bool = True,
) -> dict[str, Any]:
    """在 macOS sandbox-exec 沙盒与干净环境变量中执行命令，支持超时与中途取消。"""
    profile_path: str | None = None
    full_cmd = list(command)
    if use_sandbox_exec and sys.platform == "darwin" and Path(SANDBOX_EXEC_BIN).is_file():
        profile_text = build_sandbox_profile(
            workdir=workdir,
            allow_read_extra=allow_read_extra,
            allow_write_extra=allow_write_extra,
            extra_deny_paths=extra_deny_paths,
            allow_git_index_write=allow_git_index_write,
        )
        fd, profile_path = tempfile.mkstemp(prefix="ae2-sb-", suffix=".sb")
        os.close(fd)
        Path(profile_path).write_text(profile_text, encoding="utf-8")
        full_cmd = [SANDBOX_EXEC_BIN, "-f", profile_path, *command]

    started = time.monotonic()
    timed_out = False
    canceled = False
    try:
        proc = subprocess.Popen(
            full_cmd,
            cwd=os.path.realpath(str(workdir)),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        )
        deadline = started + max(5, int(timeout_s))
        stdout_chunks: list[str] = []
        stderr_chunks: list[str] = []
        while True:
            try:
                out, err = proc.communicate(timeout=0.25)
                if out:
                    stdout_chunks.append(out)
                if err:
                    stderr_chunks.append(err)
                break
            except subprocess.TimeoutExpired:
                if cancel_event is not None and cancel_event.is_set():
                    canceled = True
                    _kill_process_group(proc)
                    out, err = proc.communicate()
                    if out:
                        stdout_chunks.append(out)
                    if err:
                        stderr_chunks.append(err)
                    break
                if time.monotonic() >= deadline:
                    timed_out = True
                    _kill_process_group(proc)
                    out, err = proc.communicate()
                    if out:
                        stdout_chunks.append(out)
                    if err:
                        stderr_chunks.append(err)
                    break
        elapsed_s = round(time.monotonic() - started, 2)
        return {
            "stdout": "".join(stdout_chunks),
            "stderr": "".join(stderr_chunks),
            "exit_code": -1 if timed_out else (-2 if canceled else proc.returncode),
            "elapsed_s": elapsed_s,
            "timed_out": timed_out,
            "canceled": canceled,
        }
    finally:
        if profile_path and os.path.exists(profile_path):
            try:
                os.unlink(profile_path)
            except OSError:
                pass


def _kill_process_group(proc: subprocess.Popen[str]) -> None:
    import signal

    try:
        os.killpg(proc.pid, signal.SIGTERM)
        time.sleep(0.2)
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass
