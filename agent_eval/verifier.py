"""独立外层只读判分器（Outer Zero-Leakage Verifier）与五类失败归因分类器。

判分流程（绝不在被测 Agent 沙盒目录内运行）：
1. 创建全新的临时判分目录，从源 Git 仓库只读 `git archive <base_commit>` 导出纯净基线；
2. 应用 Agent 产出的 `model_patch`（`git apply` / `patch -p1`）；
3. 若题目含隐藏 `test_patch`（如 SWE-bench_Lite），叠加应用官方 `test_patch`；
   若题目属于自定义 Git 仓库且开启 `protect_test_files`（默认开启），自动用纯净 `base_commit`
   覆盖恢复所有 `tests/` 与 `test_*.py`，彻底杜绝被测 Agent 通过篡改断言作弊；
4. 执行官方 `FAIL_TO_PASS` + `PASS_TO_PASS` 或自定义验收测试命令，输出结构化 `verdict` 与五类失败归因。
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .sandbox import (
    ACI_ASSETS_DIR,
    SWEBENCH_SPECS,
    ensure_isolated_python_env,
    export_pristine_base_commit,
    resolve_task_git_dir,
)


CONTEXT_TURN_LIMIT = 18
CONTEXT_TOKEN_LIMIT = 120_000


def patch_touched_files(patch_text: str) -> list[str]:
    pairs = re.findall(r"^diff --git a/(\S+) b/(\S+)", patch_text or "", re.M)
    return sorted({b for _, b in pairs})


def apply_unified_patch(patch_text: str, cwd: Path) -> tuple[bool, str]:
    if not patch_text or not patch_text.strip():
        return False, "空补丁（未修改任何已跟踪源码文件）"
    fd, tmp_patch = tempfile.mkstemp(prefix="ae2-patch-", suffix=".diff")
    os.close(fd)
    try:
        Path(tmp_patch).write_text(
            patch_text if patch_text.endswith("\n") else patch_text + "\n",
            encoding="utf-8",
        )
        r1 = subprocess.run(
            ["git", "apply", "-p1", "--whitespace=nowarn", tmp_patch],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if r1.returncode == 0:
            return True, ""
        r2 = subprocess.run(
            ["patch", "-p1", "--batch", "--forward", "-i", tmp_patch],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if r2.returncode == 0:
            return True, ""
        err = ((r1.stderr or r1.stdout or "")[-600:] + "\n" + (r2.stderr or r2.stdout or "")[-400:]).strip()
        return False, err
    finally:
        try:
            os.unlink(tmp_patch)
        except OSError:
            pass


def _is_test_relpath(relpath: str) -> bool:
    norm = relpath.replace("\\", "/")
    parts = norm.split("/")
    base = parts[-1]
    if any(seg in {"tests", "test", "testing"} for seg in parts[:-1]):
        return True
    return base.startswith("test_") or base.endswith("_test.py")


def _restore_protected_tests(pristine_dir: Path, verify_dir: Path, touched_files: list[str]) -> list[str]:
    """恢复被补丁触碰到的已有测试文件，防止 Agent 篡改测试断言拿假满分。"""
    restored: list[str] = []
    for rel in touched_files:
        if not _is_test_relpath(rel):
            continue
        src = pristine_dir / rel
        dst = verify_dir / rel
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            restored.append(rel)
        elif not src.exists() and dst.exists():
            # Agent 新建的额外自测文件可以保留或移除，已有测试绝不允许篡改或删除
            pass
    return restored


def _base_nodeid(nodeid: str) -> str:
    return nodeid.split("[", 1)[0]


def _match_expected_nodeid(expected_id: str, outcomes: dict[str, str]) -> str:
    if expected_id in outcomes:
        return outcomes[expected_id]
    base = _base_nodeid(expected_id)
    vals = [v for k, v in outcomes.items() if k == base or k.startswith(base + "[")]
    if not vals:
        return "missing"
    bad = [v for v in vals if v != "passed"]
    return "passed" if not bad else bad[0]


def verify_local_git_task(
    *,
    task: dict[str, Any],
    model_patch: str,
    data_dir: Path,
    timeout_s: int | None = None,
) -> dict[str, Any]:
    """在全新隔离临时目录中对外层判分，输出完整 F2P / P2P 与测试明细。"""
    task_id = str(task["id"])
    f2p_list = list(task.get("fail_to_pass") or [])
    p2p_list = list(task.get("pass_to_pass") or [])
    vcfg = task.get("verifier_config") or {}
    mode = str(vcfg.get("mode") or ("swebench_pytest" if task.get("suite_id") == "swebench-lite" else "custom_command"))
    eff_timeout = int(timeout_s or vcfg.get("timeout_s") or 180)
    test_patch = str(task.get("test_patch") or "")

    verdict: dict[str, Any] = {
        "instance_id": task_id,
        "mode": mode,
        "apply_ok": False,
        "test_patch_apply_ok": True,
        "resolved": False,
        "f2p_pass": 0,
        "f2p_total": len(f2p_list),
        "p2p_pass": 0,
        "p2p_total": len(p2p_list),
        "f2p_failed": [],
        "p2p_failed": [],
        "restored_protected_tests": [],
        "graded": {},
        "exit_code": None,
        "error": "",
        "output_tail": "",
    }

    if not (model_patch or "").strip():
        verdict["error"] = "模型未产出代码修改 (empty patch)"
        return verdict

    git_source = resolve_task_git_dir(task, data_dir)
    verify_root = Path(os.path.realpath(tempfile.mkdtemp(prefix=f"ae2-verify-{task_id[:24]}-")))
    verify_dir = verify_root / "work"
    pristine_dir = verify_root / "pristine"
    outcomes_file = verify_root / "outcomes.json"

    try:
        export_pristine_base_commit(
            git_repo_path=git_source,
            base_commit=str(task["base_commit"]),
            dest_dir=verify_dir,
            init_single_commit_git=False,
        )
        ok, apply_msg = apply_unified_patch(model_patch, verify_dir)
        verdict["apply_ok"] = ok
        if not ok:
            verdict["error"] = f"补丁无法应用到 base_commit：{apply_msg}"
            return verdict

        if test_patch.strip():
            ok_tp, tp_msg = apply_unified_patch(test_patch, verify_dir)
            verdict["test_patch_apply_ok"] = ok_tp
            if not ok_tp:
                verdict["error"] = f"官方验收测试补丁应用失败：{tp_msg}"
                return verdict
        elif bool(vcfg.get("protect_test_files", True)):
            touched = patch_touched_files(model_patch)
            if any(_is_test_relpath(f) for f in touched):
                export_pristine_base_commit(
                    git_repo_path=git_source,
                    base_commit=str(task["base_commit"]),
                    dest_dir=pristine_dir,
                    init_single_commit_git=False,
                )
                verdict["restored_protected_tests"] = _restore_protected_tests(pristine_dir, verify_dir, touched)

        venv_dir = ensure_isolated_python_env(task, data_dir, target_editable_dir=verify_dir)
        vpy = venv_dir / "bin" / "python"
        venv_bin = venv_dir / "bin"

        clean_env = {
            "HOME": tempfile.gettempdir(),
            "PATH": os.pathsep.join([str(venv_bin), "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"]),
            "TMPDIR": tempfile.gettempdir(),
            "LANG": "en_US.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "PYTEST_OUTCOMES_JSON": str(outcomes_file),
            "NO_PROXY": "localhost,127.0.0.1,::1,doesnotexist.google.com",
            "no_proxy": "localhost,127.0.0.1,::1,doesnotexist.google.com",
        }

        if mode == "swebench_pytest" and (f2p_list or p2p_list):
            all_ids = list(dict.fromkeys(f2p_list + p2p_list))
            files = sorted({_base_nodeid(t).split("::")[0] for t in all_ids if "::" in t or t.endswith(".py")})
            repo = str(task.get("repo") or "")
            extra_args = SWEBENCH_SPECS.get(repo, {}).get("test_args", [])
            cmd = [
                str(vpy),
                "-m",
                "pytest",
                "-q",
                "--tb=short",
                "-p",
                "no:cacheprovider",
                "-p",
                "pytest_outcomes_plugin",
                *extra_args,
                *files,
            ]
        else:
            raw_test_cmd = str(task.get("test_command") or "pytest -q").strip()
            py_paths = [str(ACI_ASSETS_DIR), str(verify_dir)]
            if (verify_dir / "src").is_dir():
                py_paths.insert(1, str(verify_dir / "src"))
            clean_env["PYTHONPATH"] = os.pathsep.join(py_paths)
            clean_env["PYTEST_PLUGINS"] = "pytest_outcomes_plugin"
            tokens = shlex.split(raw_test_cmd)
            if tokens and tokens[0] in {"pytest", "py.test"}:
                cmd = [str(vpy), "-m", "pytest", "-p", "no:cacheprovider", *tokens[1:]]
            elif len(tokens) >= 3 and tokens[0] in {"python", "python3"} and tokens[1] == "-m" and tokens[2] == "pytest":
                cmd = [str(vpy), "-m", "pytest", "-p", "no:cacheprovider", *tokens[3:]]
            else:
                cmd = ["/bin/sh", "-c", raw_test_cmd]

        timed_out = False
        try:
            proc = subprocess.run(
                cmd,
                cwd=verify_dir,
                env=clean_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=eff_timeout,
                check=False,
            )
            exit_code = proc.returncode
            raw_output = ((proc.stdout or "")[-4000:] + "\n" + (proc.stderr or "")[-2000:]).strip()
        except subprocess.TimeoutExpired:
            timed_out = True
            exit_code = -1
            raw_output = f"判分测试执行超时 ({eff_timeout}s)"

        verdict["exit_code"] = exit_code
        verdict["output_tail"] = raw_output[-2500:]

        outcomes: dict[str, str] = {}
        if outcomes_file.is_file():
            try:
                outcomes = json.loads(outcomes_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                outcomes = {}
        if timed_out:
            outcomes["__timeout__"] = "failed"

        if f2p_list or p2p_list:
            graded: dict[str, str] = {}
            for t in list(dict.fromkeys(f2p_list + p2p_list)):
                graded[t] = _match_expected_nodeid(t, outcomes)
            for t in f2p_list:
                if graded.get(t) == "passed":
                    verdict["f2p_pass"] += 1
                else:
                    verdict["f2p_failed"].append(t)
            for t in p2p_list:
                if graded.get(t) == "passed":
                    verdict["p2p_pass"] += 1
                else:
                    verdict["p2p_failed"].append(t)
            verdict["graded"] = graded
            verdict["resolved"] = (
                verdict["apply_ok"]
                and verdict["test_patch_apply_ok"]
                and verdict["f2p_pass"] == verdict["f2p_total"]
                and verdict["p2p_pass"] == verdict["p2p_total"]
                and not timed_out
            )
        else:
            # 自定义 Git 仓库测试命令模式：汇总采集到的全部 pytest 用例结果或命令退出码
            real_outcomes = {k: v for k, v in outcomes.items() if k != "__timeout__"}
            verdict["graded"] = real_outcomes
            if real_outcomes:
                passed_ids = [k for k, v in real_outcomes.items() if v == "passed"]
                failed_ids = [k for k, v in real_outcomes.items() if v != "passed"]
                verdict["f2p_total"] = len(real_outcomes)
                verdict["f2p_pass"] = len(passed_ids)
                verdict["f2p_failed"] = failed_ids
                verdict["resolved"] = (
                    verdict["apply_ok"]
                    and exit_code == 0
                    and len(failed_ids) == 0
                    and not timed_out
                )
            else:
                verdict["f2p_total"] = 1
                verdict["f2p_pass"] = 1 if (exit_code == 0 and not timed_out) else 0
                if exit_code != 0 or timed_out:
                    verdict["f2p_failed"] = [str(task.get("test_command") or "test_command")]
                verdict["resolved"] = bool(verdict["apply_ok"] and exit_code == 0 and not timed_out)

        return verdict
    finally:
        shutil.rmtree(verify_root, ignore_errors=True)


def classify_failure(
    *,
    resolved: bool,
    model_patch: str,
    verdict: dict[str, Any],
    turns: int,
    total_tokens: int,
    attempts: int = 1,
    ran_tests: bool = False,
    gold_patch: str = "",
    turn_limit: int = CONTEXT_TURN_LIMIT,
    token_limit: int = CONTEXT_TOKEN_LIMIT,
) -> str | None:
    """将未通过的单题运行精准归入五类标准失败死因。"""
    if resolved:
        return None
    if not (model_patch or "").strip() or not verdict.get("apply_ok", False):
        return "empty_or_invalid_patch"
    if turns >= turn_limit or total_tokens >= token_limit or attempts >= 4:
        return "context_bloat_or_loop"
    if verdict.get("p2p_failed"):
        return "pass_to_pass_regression"
    touched = set(patch_touched_files(model_patch))
    if gold_patch:
        gold_files = set(patch_touched_files(gold_patch))
        if gold_files and not (touched & gold_files):
            return "localization_miss"
    if not ran_tests:
        return "premature_stop_unverified"
    return "localization_miss"
