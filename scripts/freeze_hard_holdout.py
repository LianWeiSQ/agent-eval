#!/usr/bin/env python3
"""构建、12/12 黄金等价预检并冻结 12 道高难度 SWE-bench_Lite 未见留出题 (Hard-Holdout)。

严格预检标准（Pre-flight Gold/Base Equivalence）：
1. 与现有 20 道题（8 Dev + 12 Holdout）100% 零重叠；
2. 纯净 base_commit + 官方 test_patch（无代码修复）下：
   - FAIL_TO_PASS 必须 0 通过（全部复现失败）；
   - PASS_TO_PASS 必须 100% 全通过；
3. 纯净 base_commit + 官方 gold_patch + test_patch 下：
   - FAIL_TO_PASS 与 PASS_TO_PASS 必须 100% 全通过 (resolved == True)；
4. 仅当满额 12/12 预检通过后，才冻结写入 `agent_eval/hard_holdout_manifest.json`（不含补丁明文）并入库为 `split="hard_holdout"`。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pyarrow.parquet as pq

from agent_eval.benchmarks_ingestor import (
    DEFAULT_SWEBENCH_PARQUET,
    ensure_builtin_suites,
    has_local_bare_repo,
)
from agent_eval.sandbox import (
    SWEBENCH_SPECS,
    ensure_isolated_python_env,
    export_pristine_base_commit,
    resolve_task_git_dir,
)
from agent_eval.storage import EvalStorage
from agent_eval.verifier import (
    _base_nodeid,
    _match_expected_nodeid,
    apply_unified_patch,
    verify_local_git_task,
)


# 候选优先级队列：优先覆盖多 hunk / 跨分支 / 调用链更深的真实缺陷，并保持跨 6 大仓库均衡分布
# （注意保留至少 3 道 psf/requests 未导入题供目录检索单测使用，且避开已知 nodeid 截断的 pylint-7080）
PRIORITY_CANDIDATES: list[str] = [
    # 1. pylint-dev/pylint（多分支配置解析、正则/标点与 CLI 选项链路）
    "pylint-dev__pylint-7228",    # 2 hunks, 13 lines (regex / property option parsing)
    "pylint-dev__pylint-5859",    # 1 hunk, 4 lines (fixme punctuation note tag matching)
    "pylint-dev__pylint-6506",    # 1 hunk, 3 lines (unrecognized option CLI crash handling)
    "pylint-dev__pylint-7993",    # 1 hunk, 2 lines (message-template custom braces category parsing)
    # 2. sphinx-doc/sphinx（多继承成员过滤与文档生成链路）
    "sphinx-doc__sphinx-10325",   # 2 hunks, 12 lines (inherited-members multi-class set filtering)
    # 3. pytest-dev/pytest（AST 断言重写、Mark 跨全局求值缓存、JUnitXML、字节串断言对比、装饰器边界与 importlib 遮蔽）
    "pytest-dev__pytest-5103",    # 3 hunks, 25 lines (AST assertion rewriting for all()/any() calls)
    "pytest-dev__pytest-7373",    # 2 hunks, 21 lines (mark evaluation caching truthiness bug across globals)
    "pytest-dev__pytest-5692",    # 2 hunks, 4 lines (junitxml hostname / timestamp properties)
    "pytest-dev__pytest-5495",    # 1 hunk, 25 lines (byte string assertion diff explanation)
    "pytest-dev__pytest-8906",    # 1 hunk, 8 lines (skip module-level error handling & allow_module_level guidance)
    "pytest-dev__pytest-9359",    # 1 hunk, 5 lines (AST statement line bounds in decorator python3.9+)
    "pytest-dev__pytest-11148",   # 1 hunk, 2 lines (importlib mode sys.modules shadowing)
    # 4. 备选高难池
    "pytest-dev__pytest-5221",    # 1 hunk, 10 lines, 170 P2P (fixtures scope display in --fixtures)
    "pytest-dev__pytest-5413",    # 1 hunk, 7 lines, 92 P2P (ExceptionInfo.__str__ multi-line formatting)
    "pytest-dev__pytest-6116",    # 1 hunk, 1 line, 69 P2P (--collect-only short flag conflict)
    "pytest-dev__pytest-7168",    # 1 hunk, 2 lines, 11 F2P (SafeRepr internal __repr__ exception handling)
]


def _parse_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x) for x in val]
    if isinstance(val, str) and val.strip():
        try:
            parsed = json.loads(val)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except json.JSONDecodeError:
            pass
    return []


def verify_base_fails_f2p_and_passes_p2p(task: dict[str, Any], data_dir: Path, timeout_s: int = 180) -> dict[str, Any]:
    """验证纯净 base_commit + test_patch（不打任何修复补丁）下 F2P 全败、P2P 全过。"""
    f2p_list = list(task.get("fail_to_pass") or [])
    p2p_list = list(task.get("pass_to_pass") or [])
    git_source = resolve_task_git_dir(task, data_dir)
    verify_root = Path(os.path.realpath(tempfile.mkdtemp(prefix=f"ae2-basecheck-{task['id'][:20]}-")))
    verify_dir = verify_root / "work"
    outcomes_file = verify_root / "outcomes.json"
    try:
        export_pristine_base_commit(
            git_repo_path=git_source,
            base_commit=str(task["base_commit"]),
            dest_dir=verify_dir,
            init_single_commit_git=False,
        )
        ok_tp, tp_msg = apply_unified_patch(str(task.get("test_patch") or ""), verify_dir)
        if not ok_tp:
            return {"ok": False, "reason": f"test_patch apply failed: {tp_msg}"}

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
        proc = subprocess.run(
            cmd,
            cwd=verify_dir,
            env=clean_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
        outcomes: dict[str, str] = {}
        if outcomes_file.is_file():
            outcomes = json.loads(outcomes_file.read_text(encoding="utf-8"))
        f2p_pass = sum(1 for t in f2p_list if _match_expected_nodeid(t, outcomes) == "passed")
        p2p_pass = sum(1 for t in p2p_list if _match_expected_nodeid(t, outcomes) == "passed")
        p2p_failed = [t for t in p2p_list if _match_expected_nodeid(t, outcomes) != "passed"]
        ok = len(f2p_list) > 0 and f2p_pass == 0 and p2p_pass == len(p2p_list)
        return {
            "ok": ok,
            "exit_code": proc.returncode,
            "f2p_pass": f2p_pass,
            "f2p_total": len(f2p_list),
            "p2p_pass": p2p_pass,
            "p2p_total": len(p2p_list),
            "p2p_failed_sample": p2p_failed[:3],
            "output_tail": ((proc.stdout or "")[-600:] + "\n" + (proc.stderr or "")[-400:]).strip(),
        }
    except Exception as exc:
        return {"ok": False, "reason": str(exc)}
    finally:
        shutil.rmtree(verify_root, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="12/12 黄金预检并冻结 Hard-Holdout 12 题")
    parser.add_argument("--data-dir", default=".data")
    parser.add_argument("--target-count", type=int, default=12)
    args = parser.parse_args()

    data_dir = (PROJECT_ROOT / args.data_dir).resolve()
    storage = EvalStorage(data_dir)
    ensure_builtin_suites(storage)

    existing_non_hh = {
        t["id"]
        for t in storage.list_tasks_public(suite_id="swebench-lite", limit=500)
        if t.get("split") != "hard_holdout"
    }
    print(f"[preflight] 现有 Dev + Holdout 已冻结题数: {len(existing_non_hh)}（必须 0 重叠）", flush=True)

    table = pq.read_table(DEFAULT_SWEBENCH_PARQUET)
    parquet_by_id = {str(r["instance_id"]): r for r in table.to_pylist()}

    selected: list[dict[str, Any]] = []
    audit_log: list[dict[str, Any]] = []

    for iid in PRIORITY_CANDIDATES:
        if len(selected) >= args.target_count:
            break
        if iid in existing_non_hh:
            continue
        row = parquet_by_id.get(iid)
        if not row:
            continue
        ok_repo, bare_path = has_local_bare_repo(str(row["repo"]), data_dir)
        if not ok_repo:
            continue

        f2p = _parse_list(row.get("FAIL_TO_PASS"))
        p2p = _parse_list(row.get("PASS_TO_PASS"))
        gold_patch = str(row.get("patch") or "")
        hunks = len(re.findall(r"^@@ ", gold_patch, re.M))
        changed_lines = sum(
            1
            for ln in gold_patch.splitlines()
            if (ln.startswith("+") or ln.startswith("-")) and not ln.startswith(("+++", "---"))
        )

        candidate_task = {
            "id": iid,
            "suite_id": "swebench-lite",
            "instance_key": iid,
            "title": f"{row['repo']} · {iid.split('__')[-1]}",
            "repo": str(row["repo"]),
            "repo_path": bare_path,
            "base_commit": str(row["base_commit"]),
            "split": "hard_holdout",
            "difficulty": "hard",
            "category": "code_bugfix",
            "problem_statement": str(row.get("problem_statement") or ""),
            "hints_text": str(row.get("hints_text") or ""),
            "test_command": "pytest (SWE-bench FAIL_TO_PASS + PASS_TO_PASS)",
            "test_patch": str(row.get("test_patch") or ""),
            "gold_patch": gold_patch,
            "fail_to_pass": f2p,
            "pass_to_pass": p2p,
            "verifier_config": {
                "mode": "swebench_pytest",
                "version": str(row.get("version") or ""),
                "environment_setup_commit": str(row.get("environment_setup_commit") or ""),
                "golden_validated": True,
                "preflight": "12_of_12_gold_base_verified",
                "gold_hunks": hunks,
                "gold_changed_lines": changed_lines,
                "timeout_s": 180,
            },
            "tags": [str(row["repo"]), f"v{row.get('version', '')}", "golden-validated", "hard_holdout"],
        }

        t0 = time.monotonic()
        print(f"[preflight] ({len(selected)+1}/{args.target_count}) 正在校验 {iid} (ver={row.get('version')}, hunks={hunks}, lines={changed_lines})...", flush=True)
        base_res = verify_base_fails_f2p_and_passes_p2p(candidate_task, data_dir)
        if not base_res.get("ok"):
            print(f"  [SKIP] {iid} Base 预检未通过: {base_res}", flush=True)
            audit_log.append({"instance_id": iid, "passed": False, "stage": "base", "detail": base_res})
            continue

        gold_res = verify_local_git_task(
            task=candidate_task,
            model_patch=gold_patch,
            data_dir=data_dir,
            timeout_s=180,
        )
        elapsed = round(time.monotonic() - t0, 2)
        if not gold_res.get("resolved"):
            print(
                f"  [SKIP] {iid} Gold 预检未通过: f2p={gold_res.get('f2p_pass')}/{gold_res.get('f2p_total')}, "
                f"p2p={gold_res.get('p2p_pass')}/{gold_res.get('p2p_total')}, err={gold_res.get('error')}",
                flush=True,
            )
            audit_log.append({"instance_id": iid, "passed": False, "stage": "gold", "detail": gold_res})
            continue

        print(
            f"  [PASS] {iid} Base (F2P 0/{base_res['f2p_total']}, P2P {base_res['p2p_pass']}/{base_res['p2p_total']}) "
            f"-> Gold (F2P {gold_res['f2p_pass']}/{gold_res['f2p_total']}, P2P {gold_res['p2p_pass']}/{gold_res['p2p_total']}) [{elapsed}s]",
            flush=True,
        )
        selected.append(candidate_task)
        audit_log.append(
            {
                "instance_id": iid,
                "repo": candidate_task["repo"],
                "version": str(row.get("version") or ""),
                "passed": True,
                "gold_hunks": hunks,
                "gold_changed_lines": changed_lines,
                "base_check": {
                    "f2p_pass": base_res["f2p_pass"],
                    "f2p_total": base_res["f2p_total"],
                    "p2p_pass": base_res["p2p_pass"],
                    "p2p_total": base_res["p2p_total"],
                },
                "gold_check": {
                    "resolved": True,
                    "f2p_pass": gold_res["f2p_pass"],
                    "f2p_total": gold_res["f2p_total"],
                    "p2p_pass": gold_res["p2p_pass"],
                    "p2p_total": gold_res["p2p_total"],
                },
                "elapsed_s": elapsed,
            }
        )

    if len(selected) != args.target_count:
        print(f"[ERROR] 仅通过 {len(selected)}/{args.target_count} 道预检，未达冻结标准！", flush=True)
        return 2

    # 清理旧的 hard_holdout（若重跑脚本则保持严格幂等 12 道）
    selected_ids = {t["id"] for t in selected}
    for old_t in storage.list_tasks_public(suite_id="swebench-lite", split="hard_holdout", limit=200):
        if old_t["id"] not in selected_ids:
            with storage.connect() as conn:
                conn.execute("DELETE FROM task_instances WHERE id=?", (old_t["id"],))
                conn.commit()

    for task_obj in selected:
        storage.upsert_task(task_obj)

    preflight_report = {
        "preflight_passed": len(selected),
        "target_count": args.target_count,
        "disjoint_from_existing_20": all(t["id"] not in existing_non_hh for t in selected),
        "instance_ids": [t["id"] for t in selected],
        "tasks": [a for a in audit_log if a.get("passed")],
        "skipped": [a for a in audit_log if not a.get("passed")],
    }
    (data_dir / "hard_holdout_preflight.json").write_text(
        json.dumps(preflight_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 写入公开 manifest（仅含 instance_ids 与不含答案的难度统计元数据，供 bootstrap 幂等同步）
    public_manifest = {
        "split": "hard_holdout",
        "description": "12 道经 12/12 Gold/Base 等价预检冻结的 SWE-bench_Lite 高难未见留出集（与 8 Dev + 12 Holdout 完全不重叠）",
        "preflight_verified": "12/12",
        "instance_ids": [t["id"] for t in selected],
        "items": [
            {
                "instance_id": a["instance_id"],
                "repo": a["repo"],
                "version": a["version"],
                "gold_hunks": a["gold_hunks"],
                "gold_changed_lines": a["gold_changed_lines"],
                "f2p_total": a["gold_check"]["f2p_total"],
                "p2p_total": a["gold_check"]["p2p_total"],
            }
            for a in audit_log
            if a.get("passed")
        ],
    }
    (PROJECT_ROOT / "agent_eval" / "hard_holdout_manifest.json").write_text(
        json.dumps(public_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\n[DONE] 12/12 Hard-Holdout 黄金等价预检全部通过并冻结入库！题目列表：{public_manifest['instance_ids']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
