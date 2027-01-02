"""三合一题库接入层：
1. SWE-bench_Lite 真实代码修复题库（20 道黄金校验真题 + 本机 HuggingFace Parquet 300 题检索与按需导入）
2. Terminal-Bench 2 官方终端运维题库（本机 89 道官方任务扫描入库 + Docker Linux 守护进程状态实时探测）
3. 自定义 Git 仓库 Bug 一键导入器（校验本地 Git 仓库与 base_commit 存在性并生成可重放评测题）
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from .common import EvalError, utc_now
from .storage import EvalStorage


SELF_CONTAINED_DATA_DIR = Path(__file__).resolve().parents[1] / ".data"
DEFAULT_SELF_EVOLVE_SEED_DIR = SELF_CONTAINED_DATA_DIR / "seed_archive" / "self_evolve"
DEFAULT_SELF_CONTAINED_REPOS_DIR = SELF_CONTAINED_DATA_DIR / "repos"


def resolve_self_evolve_seed_dir(explicit_dir: Path | None = None, data_dir: Path | None = None) -> Path:
    """优先使用本仓 `.data/seed_archive/self_evolve` 自包含归档，消除对任何外部工作目录的路径依赖。"""
    if explicit_dir is not None:
        return explicit_dir.expanduser()
    env_override = os.environ.get("AGENT_EVAL_SEED_DIR")
    if env_override:
        return Path(env_override).expanduser()
    if data_dir is not None:
        candidate = data_dir.expanduser() / "seed_archive" / "self_evolve"
        if candidate.is_dir():
            return candidate
    return DEFAULT_SELF_EVOLVE_SEED_DIR


def _resolve_default_swebench_parquet() -> Path:
    env_val = os.environ.get("SWEBENCH_LITE_PARQUET")
    if env_val:
        return Path(env_val).expanduser()
    snapshots_root = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "datasets--princeton-nlp--SWE-bench_Lite"
        / "snapshots"
    )
    if snapshots_root.is_dir():
        candidates = sorted(snapshots_root.glob("*/data/test-00000-of-00001.parquet"))
        if candidates:
            return candidates[-1]
    return snapshots_root / "default" / "data" / "test-00000-of-00001.parquet"


def _resolve_default_terminal_bench_2_dir() -> Path:
    env_val = os.environ.get("TERMINAL_BENCH_2_DIR")
    if env_val:
        return Path(env_val).expanduser()
    for cand in (
        SELF_CONTAINED_DATA_DIR / "terminal-bench-2",
        SELF_CONTAINED_DATA_DIR.parent / "benchmarks" / "terminal-bench-2",
    ):
        if cand.is_dir():
            return cand
    return SELF_CONTAINED_DATA_DIR / "terminal-bench-2"


DEFAULT_SWEBENCH_PARQUET = _resolve_default_swebench_parquet()
DEFAULT_TERMINAL_BENCH_2_DIR = _resolve_default_terminal_bench_2_dir()

REPO_BARE_NAMES = {
    "psf/requests": "psf_requests.git",
    "pallets/flask": "pallets_flask.git",
    "pytest-dev/pytest": "pytest-dev_pytest.git",
    "sphinx-doc/sphinx": "sphinx-doc_sphinx.git",
    "pylint-dev/pylint": "pylint-dev_pylint.git",
    "mwaskom/seaborn": "mwaskom_seaborn.git",
}

_PARQUET_CACHE: dict[str, dict[str, dict[str, Any]]] = {}


def _parse_json_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x) for x in val]
    if isinstance(val, str) and val.strip():
        try:
            parsed = json.loads(val)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except json.JSONDecodeError:
            return [val.strip()]
    return []


def _first_title_line(text: str, fallback: str) -> str:
    for line in (text or "").splitlines():
        cleaned = re.sub(r"^[#\s>*`-]+", "", line).strip()
        if cleaned and not cleaned.startswith("<!--"):
            return cleaned[:110]
    return fallback


def load_swebench_parquet_map(parquet_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """只读加载本机 HuggingFace 缓存中的 SWE-bench_Lite 官方 Parquet（300 道实例）。"""
    target = (parquet_path or DEFAULT_SWEBENCH_PARQUET).expanduser()
    cache_key = str(target)
    if cache_key in _PARQUET_CACHE:
        return _PARQUET_CACHE[cache_key]
    if not target.is_file():
        return {}
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return {}

    table = pq.read_table(target)
    rows = table.to_pylist()
    out: dict[str, dict[str, Any]] = {}
    for raw in rows:
        rec = dict(raw)
        iid = str(rec.get("instance_id") or "").strip()
        if not iid:
            continue
        rec["FAIL_TO_PASS"] = _parse_json_list(rec.get("FAIL_TO_PASS"))
        rec["PASS_TO_PASS"] = _parse_json_list(rec.get("PASS_TO_PASS"))
        out[iid] = rec
    _PARQUET_CACHE[cache_key] = out
    return out


def has_local_bare_repo(repo: str, data_dir: Path | None = None) -> tuple[bool, str]:
    """检查指定开源仓库在本仓 `.data/repos/` 自包含缓存中是否已有 bare git 仓库（零外部工位依赖）。"""
    slug = repo.replace("/", "_") + ".git"
    bare_name = REPO_BARE_NAMES.get(repo, slug)
    candidates: list[Path] = []
    if data_dir is not None:
        candidates.append(data_dir / "repos" / bare_name)
        candidates.append(data_dir / "repos" / slug)
    candidates.append(DEFAULT_SELF_CONTAINED_REPOS_DIR / bare_name)
    candidates.append(DEFAULT_SELF_CONTAINED_REPOS_DIR / slug)
    extra_repos_env = os.environ.get("AGENT_EVAL_REPOS_DIR")
    if extra_repos_env:
        extra_dir = Path(extra_repos_env).expanduser()
        candidates.append(extra_dir / bare_name)
        candidates.append(extra_dir / slug)
    for c in candidates:
        if c.is_dir():
            return True, str(c.resolve())
    return False, ""


def rebind_self_contained_repo_paths(storage: EvalStorage) -> dict[str, Any]:
    """将题库中所有 SWE-bench_Lite 任务的 repo_path 统一绑定至本仓自包含 `.data/repos/` 缓存。"""
    tasks = storage.list_tasks_public(suite_id="swebench-lite", limit=500)
    updated = 0
    bound = 0
    for t in tasks:
        repo = str(t.get("repo") or "").strip()
        ok, bare_path = has_local_bare_repo(repo, storage.data_dir)
        if not ok:
            continue
        bound += 1
        if str(t.get("repo_path") or "") != bare_path:
            storage.update("task_instances", t["id"], {"repo_path": bare_path, "updated_at": utc_now()})
            updated += 1
    return {"total_swebench_tasks": len(tasks), "bound_to_self_contained_repos": bound, "updated_rows": updated}


def ensure_builtin_suites(storage: EvalStorage) -> None:
    storage.upsert_suite(
        {
            "id": "swebench-lite",
            "name": "SWE-bench Lite · 真实开源代码修复",
            "suite_kind": "swebench_lite",
            "source": "princeton-nlp/SWE-bench_Lite (本仓 .data/repos 自包含裸仓库 + 32/32 黄金校验集)",
            "sandbox_mode": "local_git_sandbox",
            "description": "真实 Python 开源仓库 Issue 修复评测集，采用 git archive 纯净检出 + macOS sandbox-exec 零泄露隔离 + 外层独立 F2P/P2P 判分。",
            "metadata": {
                "golden_validated_count": 32,
                "hf_total_count": 300,
                "parquet_available": DEFAULT_SWEBENCH_PARQUET.is_file(),
            },
        }
    )
    storage.upsert_suite(
        {
            "id": "terminal-bench-2",
            "name": "Terminal-Bench 2 · 终端系统与运维",
            "suite_kind": "terminal_bench_2",
            "source": str(DEFAULT_TERMINAL_BENCH_2_DIR),
            "sandbox_mode": "docker_harbor",
            "description": "89 道官方终端运维、编译排障与系统工程任务，通过 Docker Linux 容器与官方 CTRF 测试脚本判分。",
            "metadata": {
                "official_task_count": 89,
                "requires_docker": True,
            },
        }
    )
    storage.upsert_suite(
        {
            "id": "custom-git",
            "name": "自定义 Git 仓库任务 · 业务坏例回归",
            "suite_kind": "custom_git",
            "source": "local-git-repositories",
            "sandbox_mode": "local_git_sandbox",
            "description": "从本地真实 Git 仓库与指定 base_commit 一键导入的 Bug 修复或特性任务，共享零泄露沙盒与外层独立验收闭环。",
            "metadata": {
                "protect_test_files_default": True,
            },
        }
    )


def ingest_swebench_golden_tasks(
    storage: EvalStorage,
    *,
    seed_dir: Path | None = None,
    parquet_path: Path | None = None,
) -> dict[str, Any]:
    """迁入已通过 20/20 gold/base 黄金校验的 20 道初始 SWE-bench_Lite 真题（默认读取本仓 .data/seed_archive）。"""
    ensure_builtin_suites(storage)
    base_dir = resolve_self_evolve_seed_dir(seed_dir, storage.data_dir)
    split_file = base_dir / "data" / "split.json"
    preflight_file = base_dir / "data" / "preflight.json"
    if not split_file.is_file():
        return {"imported": 0, "reason": f"未找到 {split_file}"}

    split_data = json.loads(split_file.read_text(encoding="utf-8"))
    preflight_map: dict[str, Any] = {}
    if preflight_file.is_file():
        raw_pf = json.loads(preflight_file.read_text(encoding="utf-8"))
        if isinstance(raw_pf, dict):
            preflight_map = raw_pf.get("instances", raw_pf)
        elif isinstance(raw_pf, list):
            preflight_map = {str(item.get("instance_id")): item for item in raw_pf if isinstance(item, dict)}

    parquet_map = load_swebench_parquet_map(parquet_path)
    dev_ids = set(split_data.get("dev") or [])
    holdout_ids = set(split_data.get("holdout") or [])
    instances_meta = split_data.get("instances") or {}

    imported = 0
    for iid in list(split_data.get("dev") or []) + list(split_data.get("holdout") or []):
        meta = instances_meta.get(iid) or {}
        pq_row = parquet_map.get(iid) or {}
        repo = str(meta.get("repo") or pq_row.get("repo") or "")
        base_commit = str(meta.get("base_commit") or pq_row.get("base_commit") or "")
        problem = str(meta.get("problem_statement") or pq_row.get("problem_statement") or "")
        f2p = meta.get("FAIL_TO_PASS") or pq_row.get("FAIL_TO_PASS") or []
        p2p = meta.get("PASS_TO_PASS") or pq_row.get("PASS_TO_PASS") or []
        split_name = "dev" if iid in dev_ids else ("holdout" if iid in holdout_ids else "dev")
        has_bare, bare_path = has_local_bare_repo(repo, storage.data_dir)
        pf_entry = preflight_map.get(iid) if isinstance(preflight_map, dict) else None

        storage.upsert_task(
            {
                "id": iid,
                "suite_id": "swebench-lite",
                "instance_key": iid,
                "title": _first_title_line(problem, iid),
                "repo": repo,
                "repo_path": bare_path if has_bare else "",
                "base_commit": base_commit,
                "split": split_name,
                "difficulty": "golden-20",
                "category": repo,
                "problem_statement": problem,
                "hints_text": str(pq_row.get("hints_text") or ""),
                "test_command": "pytest (official FAIL_TO_PASS + PASS_TO_PASS)",
                "test_patch": str(pq_row.get("test_patch") or ""),
                "gold_patch": str(pq_row.get("patch") or ""),
                "fail_to_pass": f2p,
                "pass_to_pass": p2p,
                "verifier_config": {
                    "mode": "swebench_pytest",
                    "version": str(meta.get("version") or pq_row.get("version") or ""),
                    "golden_validated": True,
                    "preflight": pf_entry,
                    "timeout_s": 180,
                },
                "tags": ["swebench-lite", "golden-validated", split_name, repo],
            }
        )
        imported += 1

    return {"imported": imported, "dev": len(dev_ids), "holdout": len(holdout_ids)}


def search_swebench_parquet_catalog(
    storage: EvalStorage,
    *,
    repo: str | None = None,
    q: str | None = None,
    limit: int = 100,
    parquet_path: Path | None = None,
) -> dict[str, Any]:
    """检索本机 HuggingFace 缓存中的全部 300 道 SWE-bench_Lite 实例，支持按仓库筛选导入。"""
    parquet_map = load_swebench_parquet_map(parquet_path)
    existing_ids = {t["id"] for t in storage.list_tasks_public(suite_id="swebench-lite", limit=1000)}
    repo_counter: Counter[str] = Counter()
    imported_by_repo: Counter[str] = Counter()

    items: list[dict[str, Any]] = []
    q_lower = (q or "").strip().lower()
    for iid, row in sorted(parquet_map.items()):
        r_name = str(row.get("repo") or "")
        repo_counter[r_name] += 1
        is_imported = iid in existing_ids
        if is_imported:
            imported_by_repo[r_name] += 1
        if repo and repo != "all" and r_name != repo:
            continue
        problem = str(row.get("problem_statement") or "")
        title = _first_title_line(problem, iid)
        if q_lower and q_lower not in iid.lower() and q_lower not in r_name.lower() and q_lower not in title.lower():
            continue
        has_bare, _ = has_local_bare_repo(r_name, storage.data_dir)
        items.append(
            {
                "instance_id": iid,
                "repo": r_name,
                "version": str(row.get("version") or ""),
                "base_commit": str(row.get("base_commit") or ""),
                "title": title,
                "f2p_count": len(row.get("FAIL_TO_PASS") or []),
                "p2p_count": len(row.get("PASS_TO_PASS") or []),
                "imported": is_imported,
                "local_repo_cached": has_bare,
            }
        )

    repos_summary = [
        {
            "repo": r_name,
            "total": total,
            "imported": imported_by_repo.get(r_name, 0),
            "local_repo_cached": has_local_bare_repo(r_name, storage.data_dir)[0],
        }
        for r_name, total in sorted(repo_counter.items(), key=lambda x: (-x[1], x[0]))
    ]
    return {
        "parquet_available": bool(parquet_map),
        "total_in_parquet": len(parquet_map),
        "already_imported_total": len(existing_ids),
        "repos": repos_summary,
        "items": items[: max(1, min(limit, 300))],
    }


def import_swebench_from_parquet(
    storage: EvalStorage,
    *,
    instance_ids: list[str],
    split: str = "regression",
    parquet_path: Path | None = None,
) -> dict[str, Any]:
    """从本机 HuggingFace Parquet 挑选并导入更多官方 SWE-bench_Lite 真题。"""
    if split not in {"dev", "holdout", "hard_holdout", "regression"}:
        raise EvalError("invalid_split", f"不支持的分组：{split}")
    if not instance_ids:
        raise EvalError("empty_selection", "请至少勾选一道 SWE-bench_Lite 题目")
    ensure_builtin_suites(storage)
    parquet_map = load_swebench_parquet_map(parquet_path)
    if not parquet_map:
        raise EvalError("parquet_unavailable", "本机未找到 SWE-bench_Lite Parquet 缓存")

    imported_tasks: list[dict[str, Any]] = []
    for raw_id in instance_ids:
        iid = str(raw_id).strip()
        row = parquet_map.get(iid)
        if not row:
            raise EvalError("not_found", f"SWE-bench_Lite Parquet 中不存在实例：{iid}", status=404)
        repo = str(row.get("repo") or "")
        problem = str(row.get("problem_statement") or "")
        has_bare, bare_path = has_local_bare_repo(repo, storage.data_dir)
        task = storage.upsert_task(
            {
                "id": iid,
                "suite_id": "swebench-lite",
                "instance_key": iid,
                "title": _first_title_line(problem, iid),
                "repo": repo,
                "repo_path": bare_path if has_bare else "",
                "base_commit": str(row.get("base_commit") or ""),
                "split": split,
                "difficulty": "official",
                "category": repo,
                "problem_statement": problem,
                "hints_text": str(row.get("hints_text") or ""),
                "test_command": "pytest (official FAIL_TO_PASS + PASS_TO_PASS)",
                "test_patch": str(row.get("test_patch") or ""),
                "gold_patch": str(row.get("patch") or ""),
                "fail_to_pass": row.get("FAIL_TO_PASS") or [],
                "pass_to_pass": row.get("PASS_TO_PASS") or [],
                "verifier_config": {
                    "mode": "swebench_pytest",
                    "version": str(row.get("version") or ""),
                    "golden_validated": False,
                    "timeout_s": 180,
                },
                "tags": ["swebench-lite", "hf-parquet", split, repo],
            }
        )
        imported_tasks.append(task)
    return {"imported_count": len(imported_tasks), "tasks": imported_tasks}


def ingest_terminal_bench_2_tasks(
    storage: EvalStorage,
    *,
    tasks_root: Path | None = None,
) -> dict[str, Any]:
    """只读扫描并接入本地 Terminal-Bench 2 任务目录（TERMINAL_BENCH_2_DIR 或 .data/terminal-bench-2）下的 89 道官方终端任务。"""
    ensure_builtin_suites(storage)
    root = (tasks_root or DEFAULT_TERMINAL_BENCH_2_DIR).expanduser()
    if not root.is_dir():
        return {"imported": 0, "reason": f"目录不存在：{root}"}

    imported = 0
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        toml_path = entry / "task.toml"
        instruction_path = entry / "instruction.md"
        verifier_script = entry / "tests" / "test.sh"
        if not toml_path.is_file() or not instruction_path.is_file():
            continue
        cfg = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        task_sec = cfg.get("task") or {}
        meta_sec = cfg.get("metadata") or {}
        agent_sec = cfg.get("agent") or {}
        ver_sec = cfg.get("verifier") or {}
        env_sec = cfg.get("environment") or {}

        task_name = entry.name
        task_id = f"tb2__{task_name}"
        instruction = instruction_path.read_text(encoding="utf-8", errors="replace")
        desc = str(task_sec.get("description") or _first_title_line(instruction, task_name)).strip()
        category = str(meta_sec.get("category") or "terminal-ops")
        difficulty = str(meta_sec.get("difficulty") or "medium")
        tags = [str(x) for x in (meta_sec.get("tags") or task_sec.get("keywords") or [])]
        docker_image = str(env_sec.get("docker_image") or "")

        storage.upsert_task(
            {
                "id": task_id,
                "suite_id": "terminal-bench-2",
                "instance_key": task_name,
                "title": desc[:120],
                "repo": docker_image or f"terminal-bench-2/{task_name}",
                "repo_path": str(entry),
                "base_commit": str(cfg.get("version") or "2.0"),
                "split": "official",
                "difficulty": difficulty,
                "category": category,
                "problem_statement": instruction,
                "hints_text": "",
                "test_command": "bash tests/test.sh",
                "test_patch": "",
                "gold_patch": "",
                "fail_to_pass": ["tests/test.sh"],
                "pass_to_pass": [],
                "verifier_config": {
                    "mode": "docker_harbor",
                    "task_dir": str(entry),
                    "verifier_script_path": str(verifier_script) if verifier_script.is_file() else "",
                    "docker_image": docker_image,
                    "cpus": env_sec.get("cpus", 1),
                    "memory_mb": env_sec.get("memory_mb", 2048),
                    "allow_internet": bool(env_sec.get("allow_internet", True)),
                    "agent_timeout_sec": float(agent_sec.get("timeout_sec") or 900.0),
                    "verifier_timeout_sec": float(ver_sec.get("timeout_sec") or 900.0),
                },
                "tags": ["terminal-bench-2", category, difficulty, *tags[:6]],
            }
        )
        imported += 1

    return {"imported": imported, "tasks_root": str(root)}


def probe_docker_daemon() -> dict[str, Any]:
    """实时探测本机 Docker Linux 守护进程状态。"""
    docker_bin = shutil.which("docker") or "/usr/local/bin/docker"
    if not Path(docker_bin).is_file():
        return {
            "online": False,
            "binary": "",
            "os_type": "",
            "message": "本机未找到 docker 命令",
        }
    try:
        completed = subprocess.run(
            [docker_bin, "info", "--format", "{{.OSType}}|{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "online": False,
            "binary": docker_bin,
            "os_type": "",
            "message": f"Docker 守护进程连接超时或失败：{exc}",
        }
    if completed.returncode != 0:
        return {
            "online": False,
            "binary": docker_bin,
            "os_type": "",
            "message": "Docker 守护进程未启动（请启动 Docker Desktop / OrbStack）",
        }
    parts = (completed.stdout or "").strip().split("|", 1)
    os_type = parts[0].strip() if parts else ""
    server_ver = parts[1].strip() if len(parts) > 1 else ""
    online = os_type == "linux"
    return {
        "online": online,
        "binary": docker_bin,
        "os_type": os_type,
        "server_version": server_ver,
        "message": f"Docker Linux 守护进程在线 (v{server_ver})" if online else f"Docker 容器模式为 {os_type or '未知'}，需 Linux 容器",
    }


def import_custom_git_task(storage: EvalStorage, payload: dict[str, Any]) -> dict[str, Any]:
    """校验本地 Git 仓库与 base_commit 存在性，入库为标准可重放评测题。"""
    ensure_builtin_suites(storage)
    raw_repo_path = str(payload.get("repo_path") or "").strip()
    raw_commit = str(payload.get("base_commit") or "").strip()
    problem = str(payload.get("problem_statement") or "").strip()
    test_command = str(payload.get("test_command") or "").strip()
    split = str(payload.get("split") or "dev").strip().lower()
    title = str(payload.get("title") or "").strip()
    test_patch = str(payload.get("test_patch") or "")
    protect_test_files = bool(payload.get("protect_test_files", True))
    timeout_s = max(20, min(int(payload.get("timeout_s") or 180), 900))

    if not raw_repo_path:
        raise EvalError("missing_repo_path", "请输入本地 Git 仓库路径")
    if not raw_commit:
        raise EvalError("missing_base_commit", "请输入 base_commit（提交哈希或分支/Tag）")
    if not problem:
        raise EvalError("missing_problem_statement", "请输入 Bug / 任务描述")
    if not test_command:
        raise EvalError("missing_test_command", "请输入验收测试命令（如 pytest -q tests/test_xxx.py）")
    if split not in {"dev", "holdout", "hard_holdout", "regression"}:
        raise EvalError("invalid_split", "分组必须是 dev、holdout、hard_holdout 或 regression")

    repo_dir = Path(raw_repo_path).expanduser().resolve()
    if not repo_dir.is_dir():
        raise EvalError("repo_not_found", f"本地 Git 仓库路径不存在：{repo_dir}", status=400)

    # 1. 校验 Git 仓库有效性
    git_check = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "--git-dir"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if git_check.returncode != 0:
        raise EvalError("invalid_git_repo", f"指定目录不是有效的 Git 仓库：{repo_dir}", status=400)

    # 2. 校验 base_commit 存在性并解析完整 40 位 SHA
    commit_check = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "--verify", f"{raw_commit}^{{commit}}"],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if commit_check.returncode != 0:
        raise EvalError(
            "commit_not_found",
            f"在仓库 {repo_dir.name} 中找不到提交 {raw_commit}",
            status=400,
        )
    resolved_sha = commit_check.stdout.strip()

    repo_name = repo_dir.name
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", repo_name).strip("-").lower() or "repo"
    requested_id = str(payload.get("task_id") or "").strip()
    if requested_id:
        clean_id = re.sub(r"[^a-zA-Z0-9._-]+", "-", requested_id).strip("-")
        task_id = clean_id if clean_id.startswith("custom__") else f"custom__{clean_id}"
    else:
        digest = hashlib.sha256(f"{repo_dir}|{resolved_sha}|{test_command}|{problem[:200]}".encode("utf-8")).hexdigest()[:6]
        task_id = f"custom__{slug}-{resolved_sha[:8]}-{digest}"

    final_title = title or _first_title_line(problem, f"{repo_name} @ {resolved_sha[:8]}")
    fail_to_pass = payload.get("fail_to_pass") if isinstance(payload.get("fail_to_pass"), list) else []
    pass_to_pass = payload.get("pass_to_pass") if isinstance(payload.get("pass_to_pass"), list) else []

    return storage.upsert_task(
        {
            "id": task_id,
            "suite_id": "custom-git",
            "instance_key": task_id,
            "title": final_title[:120],
            "repo": repo_name,
            "repo_path": str(repo_dir),
            "base_commit": resolved_sha,
            "split": split,
            "difficulty": str(payload.get("difficulty") or "custom"),
            "category": "custom-git",
            "problem_statement": problem,
            "hints_text": str(payload.get("hints_text") or ""),
            "test_command": test_command,
            "test_patch": test_patch,
            "gold_patch": "",
            "fail_to_pass": fail_to_pass,
            "pass_to_pass": pass_to_pass,
            "verifier_config": {
                "mode": "custom_command",
                "protect_test_files": protect_test_files,
                "timeout_s": timeout_s,
                "imported_at": utc_now(),
            },
            "tags": ["custom-git", split, repo_name],
        }
    )
