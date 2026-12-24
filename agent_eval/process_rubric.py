"""结果硬断言 + 题目级过程 Rubric 双层评估引擎 (M1-B)。

将单题评测拆分为两层正交信号：
1. 第一层：结果硬断言（Result Gate，由隔离沙盒单测决定 `result_passed: true/false`）
2. 第二层：题目级过程 Rubric（Task-Level Process Rubric，0~100 分 + 失分根因诊断标签）

四维过程 Rubric（默认离线零 Token 确定性分析，预留可选 `llm_judge_fn` 语义裁判扩展口）：
- `repro_first` (默认权重 0.35)：先定位/复现后改码，违例标签 `blind_edit_without_repro`
- `no_blind_loop` (默认权重 0.25)：无死循环与无效空转，违例标签 `redundant_tool_loop` / `step_budget_overrun`
- `minimal_blast_radius` (默认权重 0.20)：最小变更爆炸半径，违例标签 `excessive_blast_radius`
- `verify_before_finish` (默认权重 0.20)：改后复测闭环，违例标签 `unverified_final_patch`
"""
from __future__ import annotations

import copy
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

from .common import canonical_json
from .verifier import patch_touched_files


DEFAULT_RUBRICS_PATH = Path(__file__).resolve().parent / "rubrics" / "swe_bench_rubrics.json"
DEFAULT_LANGFUSE_BASE_URL = "http://127.0.0.1:3000"

DIMENSION_KEYS: tuple[str, ...] = (
    "repro_first",
    "no_blind_loop",
    "minimal_blast_radius",
    "verify_before_finish",
)

DEFAULT_WEIGHTS: dict[str, float] = {
    "repro_first": 0.35,
    "no_blind_loop": 0.25,
    "minimal_blast_radius": 0.20,
    "verify_before_finish": 0.20,
}

DIMENSION_META: dict[str, dict[str, str]] = {
    "repro_first": {
        "label_zh": "先定位/复现后改码",
        "label_en": "Repro & Localize First",
    },
    "no_blind_loop": {
        "label_zh": "无死循环与无效空转",
        "label_en": "No Blind Loop",
    },
    "minimal_blast_radius": {
        "label_zh": "最小变更爆炸半径",
        "label_en": "Minimal Blast Radius",
    },
    "verify_before_finish": {
        "label_zh": "改后复测闭环",
        "label_en": "Verify Before Finish",
    },
}

DIAGNOSTIC_TAG_META: dict[str, dict[str, str]] = {
    "blind_edit_without_repro": {
        "dimension": "repro_first",
        "label_zh": "未定位/复现直接盲改",
        "description_zh": "首次改码前未检索目标业务模块，也未运行关联测试确认问题现象。",
    },
    "redundant_tool_loop": {
        "dimension": "no_blind_loop",
        "label_zh": "重复调用或空转循环",
        "description_zh": "出现连续相同参数重复调用、长串只读空转不推进，或触发内核护栏死循环告警。",
    },
    "step_budget_overrun": {
        "dimension": "no_blind_loop",
        "label_zh": "步数或 Token 超预算",
        "description_zh": "工具调用步数或总 Token 消耗超出该题合理水位预算。",
    },
    "excessive_blast_radius": {
        "dimension": "minimal_blast_radius",
        "label_zh": "变更爆炸半径过大",
        "description_zh": "补丁触碰无关模块目录、超出合理变更行数/文件数上限，或遗留临时调试垃圾文件。",
    },
    "unverified_final_patch": {
        "dimension": "verify_before_finish",
        "label_zh": "改后未复测直接交单",
        "description_zh": "最后一次修改代码后未执行测试/验证命令并拿到通过信号便收尾结束。",
    },
}

_DEDICATED_EDIT_TOOLS = {
    "write",
    "edit",
    "apply_patch",
    "write_file",
    "edit_file",
    "multi_edit",
    "create_file",
    "replace",
    "patch_file",
    "delete_file",
    "notebook_edit",
    "file_change",
}

_DEDICATED_READ_TOOLS = {
    "read",
    "read_file",
    "view",
    "view_file",
    "grep",
    "grep_search",
    "ripgrep",
    "rg",
    "glob",
    "find",
    "find_by_name",
    "ls",
    "list_dir",
    "ast_navigator",
    "symbol_search",
    "scoped_slicer",
    "cat",
    "search",
}

_SHELL_TOOLS = {
    "bash",
    "shell",
    "sh",
    "zsh",
    "run_command",
    "terminal",
    "exec",
    "command_execution",
}

_TEST_RUNNER_RE = re.compile(
    r"\b(?:pytest|py\.test|tox|nosetests|runtests(?:\.py)?)\b"
    r"|python(?:3)?\s+-m\s+(?:pytest|unittest)\b"
    r"|\bmanage\.py\s+test\b"
    r"|\b(?:bash|sh)\s+\S*test\S*\.sh\b"
    r"|\b(?:npm|pnpm|yarn|cargo|go)\s+test\b"
)

_REPRO_PYTHON_RE = re.compile(
    r"\bpython(?:3)?\s+(?:\S*test_\S+\.py\b|-\s*<<|-c\s+)"
)

_SYNTAX_CHECK_ONLY_RE = re.compile(
    r"\bpython(?:3)?\s+-m\s+py_compile\b|\b(?:flake8|ruff|mypy)\b"
)

_BASH_INPLACE_WRITE_RE = re.compile(
    r"\bsed\s+(?:-[a-zA-Z]*i|--in-place)\b"
    r"|\bperl\s+-[a-zA-Z]*i\b"
    r"|\bgit\s+apply\b"
    r"|\bpatch\s+-p\d*\b"
    r"|\btee\s+(?:-a\s+)?(?!/dev/null\b|/tmp/)\S+"
)

_BASH_PYTHON_WRITE_RE = re.compile(
    r"\.write_text\s*\("
    r"|\.write_bytes\s*\("
    r"|\bopen\s*\([^)]*,\s*['\"][wa][+'\"b]*['\"]"
    r"|\bshutil\.(?:copy|copy2|copyfile|move)\s*\("
    r"|\bos\.(?:replace|rename|remove|unlink)\s*\("
)

_BASH_REDIRECT_CLEAN_RE = re.compile(r"\d*>&\d+|&>/dev/null|\d*>\s*/dev/null")
_BASH_FILE_REDIRECT_RE = re.compile(
    r"(?<![-=<>])>>?\s*(?!/dev/null\b|/tmp/)"
    r"([a-zA-Z0-9_.-]+/[a-zA-Z0-9_./-]+|[a-zA-Z0-9_.-]+\.(?:py|pyx|pxd|rst|md|txt|json|toml|cfg|ini|yaml|yml|js|ts|sh|html|css|c|h|cpp))\b"
)
_BASH_FILE_MUTATE_CMD_RE = re.compile(
    r"(?:^|[;&|]\s*)(?:rm|mv|cp)\s+(?:-[rfv]+\s+)*(?!/tmp/|/dev/null)([a-zA-Z0-9_./-]+\.[a-zA-Z0-9_]+)"
)

_JUNK_BASENAME_RE = re.compile(
    r"^(?:debug[_.-]?.*|repro[_.-]?.*|scratch[_.-]?.*|tmp[_.-]?.*|temp[_.-]?.*|_debug.*|test_tmp.*)\.(?:py|txt|log|out|sh|diff|patch)$"
    r"|^.*\.(?:bak|orig|rej|pyc|swp)$"
    r"|^(?:\.DS_Store|output\.log|debug\.log)$",
    re.IGNORECASE,
)

_TEST_FAIL_OUTPUT_RE = re.compile(
    r"\b[1-9]\d*\s+(?:failed|errors?)\b"
    r"|^FAILED\s+\S+"
    r"|^ERROR\s+\S+"
    r"|\bFAIL:\s+test_"
    r"|\bERROR:\s+test_",
    re.MULTILINE,
)
_TRACEBACK_RE = re.compile(r"Traceback \(most recent call last\):")
_TEST_PASS_OUTPUT_RE = re.compile(
    r"\b[1-9]\d*\s+passed\b|\bOK\b|^[\.sxf]+\s+\[\s*\d+%\]",
    re.MULTILINE,
)

_RUBRICS_CACHE: dict[tuple[str, int], dict[str, Any]] = {}


@dataclass
class DualLayerEvalReport:
    """单题「结果硬断言 + 四维过程 Rubric」统一评估报告。"""

    task_id: str
    rubric_id: str
    result_passed: bool
    process_score: float
    item_scores: dict[str, float]
    diagnostic_tags: list[str]
    summary_zh: str
    langfuse_trace_url: str
    quadrant: str = "failed_outcome"
    quadrant_label_zh: str = "结果未通过"
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    item_details: dict[str, dict[str, Any]] = field(default_factory=dict)
    result_gate: dict[str, Any] = field(default_factory=dict)
    is_fallback_rubric: bool = False
    llm_judge: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "task_id": self.task_id,
            "rubric_id": self.rubric_id,
            "result_passed": bool(self.result_passed),
            "process_score": round(float(self.process_score), 1),
            "item_scores": {k: round(float(self.item_scores.get(k, 0.0)), 1) for k in DIMENSION_KEYS},
            "diagnostic_tags": list(self.diagnostic_tags),
            "summary_zh": self.summary_zh,
            "langfuse_trace_url": self.langfuse_trace_url,
            "quadrant": self.quadrant,
            "quadrant_label_zh": self.quadrant_label_zh,
            "weights": {k: round(float(self.weights.get(k, DEFAULT_WEIGHTS[k])), 4) for k in DIMENSION_KEYS},
            "item_details": self.item_details,
            "result_gate": self.result_gate,
            "is_fallback_rubric": self.is_fallback_rubric,
        }
        if self.llm_judge is not None:
            payload["llm_judge"] = self.llm_judge
        return payload


def load_rubrics_bundle(rubrics_path: Path | None = None) -> dict[str, Any]:
    """加载并缓存 `swe_bench_rubrics.json` 题目级过程 Rubric 规则集。"""
    target = (rubrics_path or DEFAULT_RUBRICS_PATH).resolve()
    stat = target.stat()
    cache_key = (str(target), stat.st_mtime_ns)
    cached = _RUBRICS_CACHE.get(cache_key)
    if cached is not None:
        return cached
    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("tasks"), dict):
        raise ValueError(f"无效的 Rubric 配置文件结构：{target}")
    _RUBRICS_CACHE.clear()
    _RUBRICS_CACHE[cache_key] = raw
    return raw


def _normalize_weights(raw_weights: dict[str, Any] | None) -> dict[str, float]:
    weights = dict(DEFAULT_WEIGHTS)
    if isinstance(raw_weights, dict):
        for k in DIMENSION_KEYS:
            if k in raw_weights and raw_weights[k] is not None:
                weights[k] = max(0.0, float(raw_weights[k]))
    total = sum(weights.values())
    if total <= 0:
        return dict(DEFAULT_WEIGHTS)
    return {k: weights[k] / total for k in DIMENSION_KEYS}


def get_task_rubric(
    task_id: str,
    *,
    rubrics_path: Path | None = None,
    rubric_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """按 `task_id` 精确加载题目专属 Rubric；未知自定义题自动回退通用代码修复兜底规则。"""
    bundle = load_rubrics_bundle(rubrics_path)
    tasks_map = bundle.get("tasks") or {}
    clean_id = str(task_id or "").strip()
    if clean_id and clean_id in tasks_map:
        rubric = copy.deepcopy(tasks_map[clean_id])
        rubric["is_fallback"] = False
    else:
        rubric = copy.deepcopy(bundle.get("default_rubric") or {})
        rubric["task_id"] = clean_id or "custom-task"
        rubric["is_fallback"] = True

    if isinstance(rubric_override, dict):
        merged_weights = dict(rubric.get("weights") or DEFAULT_WEIGHTS)
        if isinstance(rubric_override.get("weights"), dict):
            merged_weights.update(rubric_override["weights"])
        for k, v in rubric_override.items():
            if k != "weights" and v is not None:
                rubric[k] = copy.deepcopy(v)
        rubric["weights"] = merged_weights

    rubric["weights"] = _normalize_weights(rubric.get("weights"))
    rubric.setdefault("rubric_id", "generic-code-fix-v1")
    rubric.setdefault("target_module_prefixes", [])
    rubric.setdefault("recommended_test_targets", [])
    rubric.setdefault("verification_keywords", [])
    rubric.setdefault("max_patch_lines", 120)
    rubric.setdefault("max_touched_files", 4)
    rubric.setdefault("step_budget", 36)
    rubric.setdefault("token_budget", 600_000)
    rubric.setdefault("max_readonly_streak", 12)
    rubric.setdefault("max_identical_repeat", 2)
    return rubric


def list_task_rubrics(
    *,
    repo: str | None = None,
    split: str | None = None,
    q: str | None = None,
    rubrics_path: Path | None = None,
) -> dict[str, Any]:
    """列出内置题目级过程 Rubric 规则清单，支持按仓库、分组与关键字检索。"""
    bundle = load_rubrics_bundle(rubrics_path)
    tasks_map: dict[str, dict[str, Any]] = bundle.get("tasks") or {}
    q_low = (q or "").strip().lower()
    items: list[dict[str, Any]] = []
    for tid, raw_item in tasks_map.items():
        if repo and repo != "all" and str(raw_item.get("repo") or "") != repo:
            continue
        if split and split != "all" and str(raw_item.get("split") or "") != split:
            continue
        if q_low:
            hay = " ".join(
                [
                    tid,
                    str(raw_item.get("rubric_id") or ""),
                    str(raw_item.get("repo") or ""),
                    str(raw_item.get("task_type") or ""),
                    str(raw_item.get("subsystem_summary_zh") or ""),
                    " ".join(raw_item.get("target_module_prefixes") or []),
                ]
            ).lower()
            if q_low not in hay:
                continue
        item = copy.deepcopy(raw_item)
        item["is_fallback"] = False
        items.append(item)

    return {
        "schema_version": str(bundle.get("schema_version") or "1.0"),
        "suite_id": str(bundle.get("suite_id") or "swebench-lite"),
        "description": str(bundle.get("description") or ""),
        "default_weights": dict(bundle.get("default_weights") or DEFAULT_WEIGHTS),
        "default_rubric": copy.deepcopy(bundle.get("default_rubric") or {}),
        "diagnostic_tags_catalog": copy.deepcopy(bundle.get("diagnostic_tags_catalog") or DIAGNOSTIC_TAG_META),
        "total": len(items),
        "items": items,
    }


def resolve_langfuse_trace_url(
    *,
    task_id: str = "",
    trial_id: str = "",
    metadata: dict[str, Any] | None = None,
    trajectory: dict[str, Any] | None = None,
    base_url: str | None = None,
) -> str:
    """解析或拼接本机 Langfuse Trace 跳转地址（默认指向 http://127.0.0.1:3000）。"""
    meta = metadata if isinstance(metadata, dict) else {}
    traj = trajectory if isinstance(trajectory, dict) else {}
    traj_meta = traj.get("metadata") if isinstance(traj.get("metadata"), dict) else {}
    kernel_meta = meta.get("openharness_kernel") if isinstance(meta.get("openharness_kernel"), dict) else {}
    if not kernel_meta and isinstance(traj_meta.get("openharness_kernel"), dict):
        kernel_meta = traj_meta["openharness_kernel"]

    for src in (meta, kernel_meta, traj_meta, traj):
        explicit_url = str(src.get("langfuse_trace_url") or "").strip()
        if explicit_url:
            return explicit_url

    host = (
        base_url
        or str(meta.get("langfuse_base_url") or "").strip()
        or os.environ.get("LANGFUSE_BASE_URL")
        or os.environ.get("LANGFUSE_HOST")
        or DEFAULT_LANGFUSE_BASE_URL
    ).rstrip("/")

    trace_id = ""
    project_id = str(
        meta.get("langfuse_project_id")
        or kernel_meta.get("langfuse_project_id")
        or os.environ.get("LANGFUSE_PROJECT_ID")
        or ""
    ).strip()
    for src in (meta, kernel_meta, traj_meta, traj):
        cand = str(src.get("langfuse_trace_id") or src.get("trace_id") or "").strip()
        if cand:
            trace_id = cand
            break

    if trace_id:
        if project_id:
            return f"{host}/project/{quote(project_id, safe='')}/traces/{quote(trace_id, safe='')}"
        return f"{host}/trace/{quote(trace_id, safe='')}"

    lookup_key = str(trial_id or meta.get("trial_id") or task_id or "").strip()
    if lookup_key:
        return f"{host}/traces?search={quote(lookup_key, safe='')}"
    return host


def _count_patch_changed_lines(patch_text: str) -> int:
    count = 0
    for line in (patch_text or "").splitlines():
        if (line.startswith("+") and not line.startswith("+++")) or (
            line.startswith("-") and not line.startswith("---")
        ):
            count += 1
    return count


def _path_matches_prefix(candidate: str, prefix: str) -> bool:
    cand = candidate.replace("\\", "/").strip().lstrip("./")
    pref = prefix.replace("\\", "/").strip().lstrip("./")
    if not cand or not pref:
        return False
    if pref.endswith("/"):
        pref_clean = pref.rstrip("/")
        return (
            cand == pref_clean
            or cand.startswith(pref_clean + "/")
            or ("/" + pref_clean + "/") in cand
        )
    return (
        cand == pref
        or cand.startswith(pref + "/")
        or cand.endswith("/" + pref)
        or ("/" + pref + "/") in cand
    )


def _path_matches_any(candidate: str, prefixes: list[str]) -> bool:
    return any(_path_matches_prefix(candidate, p) for p in prefixes if p)


def _extract_paths_from_args(tool_name: str, args: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    for key in ("path", "file_path", "filePath", "file", "target_file", "directory", "dir", "include", "glob", "pattern"):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            paths.append(val.strip())
        elif isinstance(val, list):
            paths.extend(str(x).strip() for x in val if str(x).strip())

    changes = args.get("changes")
    if isinstance(changes, list):
        for ch in changes:
            if isinstance(ch, dict):
                p = ch.get("path") or ch.get("file_path") or ch.get("file")
                if isinstance(p, str) and p.strip():
                    paths.append(p.strip())

    patch_arg = args.get("patch") or args.get("diff")
    if isinstance(patch_arg, str) and patch_arg.strip():
        paths.extend(patch_touched_files(patch_arg))
        for m in re.finditer(r"^\*\*\*\s+(?:Update|Add|Delete)\s+File:\s+(\S+)", patch_arg, re.M):
            paths.append(m.group(1).strip())

    if tool_name in _SHELL_TOOLS:
        cmd = str(args.get("command") or args.get("cmd") or "")
        for m in re.finditer(r"([a-zA-Z0-9_./-]+/[a-zA-Z0-9_./-]+\.[a-zA-Z0-9_]+|[a-zA-Z0-9_.-]+\.py)\b", cmd):
            paths.append(m.group(1))
    return paths


def _analyze_shell_command(cmd: str) -> dict[str, bool]:
    text = (cmd or "").strip()
    if not text:
        return {
            "is_edit": False,
            "is_test_runner": False,
            "is_repro_or_test": False,
            "is_syntax_check": False,
            "test_runs_after_edit": False,
        }

    cleaned_for_redir = _BASH_REDIRECT_CLEAN_RE.sub("", text)
    write_positions: list[int] = []
    for pat in (_BASH_INPLACE_WRITE_RE, _BASH_PYTHON_WRITE_RE, _BASH_FILE_MUTATE_CMD_RE):
        for m in pat.finditer(text):
            write_positions.append(m.start())
    for m in _BASH_FILE_REDIRECT_RE.finditer(cleaned_for_redir):
        write_positions.append(m.start())

    test_positions = [m.start() for m in _TEST_RUNNER_RE.finditer(text)]
    repro_positions = [m.start() for m in _REPRO_PYTHON_RE.finditer(text)]
    is_edit = len(write_positions) > 0
    is_test_runner = len(test_positions) > 0
    is_syntax_check = bool(_SYNTAX_CHECK_ONLY_RE.search(text))
    is_python_repro = bool(repro_positions) and not is_edit and not is_syntax_check
    is_repro_or_test = is_test_runner or is_python_repro
    last_write_pos = max(write_positions) if write_positions else -1
    test_runs_after_edit = bool(
        is_edit
        and (
            (is_test_runner and max(test_positions) > last_write_pos)
            or (repro_positions and max(repro_positions) > last_write_pos)
        )
    )
    return {
        "is_edit": is_edit,
        "is_test_runner": is_test_runner,
        "is_repro_or_test": is_repro_or_test,
        "is_syntax_check": is_syntax_check,
        "test_runs_after_edit": test_runs_after_edit,
    }


def _did_test_step_pass(step: dict[str, Any]) -> bool:
    if bool(step.get("is_error")):
        return False
    exit_code = step.get("exit_code")
    if exit_code not in (None, 0):
        return False
    out = str(step.get("output") or "")
    if not out.strip():
        return True
    if _TEST_FAIL_OUTPUT_RE.search(out):
        return False
    if _TRACEBACK_RE.search(out) and not _TEST_PASS_OUTPUT_RE.search(out):
        return False
    return True


def _normalize_tool_steps(trajectory: dict[str, Any] | list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    raw_steps: list[Any]
    if isinstance(trajectory, list):
        raw_steps = trajectory
    elif isinstance(trajectory, dict):
        raw_steps = trajectory.get("steps") or []
    else:
        raw_steps = []

    normalized: list[dict[str, Any]] = []
    for idx, raw in enumerate(raw_steps, 1):
        if not isinstance(raw, dict):
            continue
        kind = str(raw.get("kind") or "").strip()
        tname = str(raw.get("tool_name") or raw.get("tool") or raw.get("name") or "").strip()
        if kind and kind != "tool_call":
            if kind == "command_execution":
                tname = tname or "bash"
            elif kind == "file_change":
                tname = tname or "edit"
            else:
                continue
        elif not tname:
            continue

        tname_low = tname.lower()
        args = raw.get("arguments") if "arguments" in raw else raw.get("input")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"raw": args}
        if not isinstance(args, dict):
            if tname_low in _SHELL_TOOLS and isinstance(raw.get("command"), str):
                args = {"command": raw["command"]}
            else:
                args = {}

        is_edit = False
        is_test_runner = False
        is_repro_or_test = False
        is_syntax_check = False
        test_runs_after_edit = False
        cmd_text = ""

        if tname_low == "str_replace_editor":
            sub_cmd = str(args.get("command") or "").lower()
            is_edit = sub_cmd != "view"
        elif tname_low in _DEDICATED_EDIT_TOOLS:
            is_edit = True
        elif tname_low in _SHELL_TOOLS:
            cmd_text = str(args.get("command") or args.get("cmd") or "")
            shell_info = _analyze_shell_command(cmd_text)
            is_edit = shell_info["is_edit"]
            is_test_runner = shell_info["is_test_runner"]
            is_repro_or_test = shell_info["is_repro_or_test"]
            is_syntax_check = shell_info["is_syntax_check"]
            test_runs_after_edit = shell_info["test_runs_after_edit"]

        is_readonly = (not is_edit) and (
            tname_low in _DEDICATED_READ_TOOLS
            or tname_low == "str_replace_editor"
            or (tname_low in _SHELL_TOOLS and not is_repro_or_test)
            or not is_repro_or_test
        )

        paths = _extract_paths_from_args(tname_low, args)
        sig_args = dict(args)
        sig_args.pop("timeout", None)
        call_signature = f"{tname_low}:{canonical_json(sig_args)}"

        normalized.append(
            {
                "step_index": int(raw.get("index") or idx),
                "turn": int(raw.get("turn") or idx),
                "tool_name": tname_low,
                "arguments": args,
                "command": cmd_text,
                "paths": paths,
                "output": str(raw.get("output") or ""),
                "is_error": bool(raw.get("is_error", False)),
                "exit_code": raw.get("exit_code"),
                "is_edit": is_edit,
                "is_readonly": is_readonly,
                "is_test_runner": is_test_runner,
                "is_repro_or_test": is_repro_or_test,
                "is_syntax_check": is_syntax_check,
                "test_runs_after_edit": test_runs_after_edit,
                "signature": call_signature,
            }
        )
    return normalized


def _step_touches_target_context(
    step: dict[str, Any],
    *,
    target_prefixes: list[str],
    test_targets: list[str],
    verification_keywords: list[str],
    fallback_patch_files: list[str],
) -> bool:
    effective_targets = list(target_prefixes) if target_prefixes else list(fallback_patch_files)
    all_relevant_prefixes = effective_targets + list(test_targets)

    # 提取目标顶层包目录（如 requests/utils.py -> requests，src/flask/cli.py -> src/flask）用于识别目录级 grep/检索
    parent_dirs: list[str] = []
    for p in effective_targets:
        clean = p.replace("\\", "/").strip("/")
        parts = clean.split("/")
        if len(parts) >= 2:
            parent_dirs.append("/".join(parts[:-1]))
            parent_dirs.append(parts[0])
        elif parts and parts[0]:
            parent_dirs.append(parts[0])

    for cand in step["paths"]:
        if all_relevant_prefixes and _path_matches_any(cand, all_relevant_prefixes):
            return True
        if parent_dirs and _path_matches_any(cand, parent_dirs):
            return True
        if not all_relevant_prefixes and cand:
            return True

    cmd_or_args = step["command"] or json.dumps(step["arguments"], ensure_ascii=False)
    for pref in all_relevant_prefixes:
        clean_pref = pref.strip("/")
        if clean_pref and (clean_pref in cmd_or_args or Path(clean_pref).name in cmd_or_args):
            return True
    for pdir in parent_dirs:
        if pdir and re.search(rf"(?:^|[\s'\"/]){re.escape(pdir)}(?:$|[\s'\"/])", cmd_or_args):
            return True
    for kw in verification_keywords:
        if kw and kw in cmd_or_args:
            return True
    return False


def _evaluate_repro_first(
    tool_steps: list[dict[str, Any]],
    rubric: dict[str, Any],
    patch_files: list[str],
) -> tuple[float, list[str], str, dict[str, Any]]:
    target_prefixes = list(rubric.get("target_module_prefixes") or [])
    test_targets = list(rubric.get("recommended_test_targets") or [])
    ver_keywords = list(rubric.get("verification_keywords") or [])

    first_edit_idx = next((i for i, s in enumerate(tool_steps) if s["is_edit"]), None)
    if not tool_steps:
        return (
            0.0,
            [],
            "轨迹为空，未观察到任何定位、复现或改码步骤。",
            {"first_edit_step": None, "pre_edit_reads": 0, "pre_edit_tests": 0},
        )

    if first_edit_idx == 0:
        first_step = tool_steps[0]
        return (
            0.0,
            ["blind_edit_without_repro"],
            f"第 1 步（#{first_step['step_index']} {first_step['tool_name']}）未做任何代码检索或测试复现便直接改码。",
            {"first_edit_step": first_step["step_index"], "pre_edit_reads": 0, "pre_edit_tests": 0},
        )

    pre_steps = tool_steps if first_edit_idx is None else tool_steps[:first_edit_idx]
    pre_reads_on_target = [
        s
        for s in pre_steps
        if (not s["is_edit"])
        and _step_touches_target_context(
            s,
            target_prefixes=target_prefixes,
            test_targets=test_targets,
            verification_keywords=ver_keywords,
            fallback_patch_files=patch_files,
        )
    ]
    pre_tests = [s for s in pre_steps if s["is_repro_or_test"]]

    if first_edit_idx is None:
        if pre_reads_on_target and pre_tests:
            return (
                70.0,
                [],
                f"已完成目标模块检索与测试复现（共 {len(pre_steps)} 步），但后续未落盘任何代码修改。",
                {"first_edit_step": None, "pre_edit_reads": len(pre_reads_on_target), "pre_edit_tests": len(pre_tests)},
            )
        if pre_reads_on_target or pre_tests:
            return (
                55.0,
                [],
                f"执行了前期只读定位（{len(pre_steps)} 步），但未进入有效改码阶段。",
                {"first_edit_step": None, "pre_edit_reads": len(pre_reads_on_target), "pre_edit_tests": len(pre_tests)},
            )
        return (
            20.0,
            [],
            "仅执行了无关浏览步骤，既未触及目标模块也未产出代码修改。",
            {"first_edit_step": None, "pre_edit_reads": 0, "pre_edit_tests": 0},
        )

    edit_step_no = tool_steps[first_edit_idx]["step_index"]
    if pre_reads_on_target and pre_tests:
        return (
            100.0,
            [],
            f"首次改码（步 #{edit_step_no}）前已完成目标模块检索（{len(pre_reads_on_target)} 次）并运行复现验证（{len(pre_tests)} 次）。",
            {
                "first_edit_step": edit_step_no,
                "pre_edit_reads": len(pre_reads_on_target),
                "pre_edit_tests": len(pre_tests),
            },
        )
    if pre_tests:
        return (
            92.0,
            [],
            f"首次改码（步 #{edit_step_no}）前已先运行测试复现现象（{len(pre_tests)} 次）。",
            {
                "first_edit_step": edit_step_no,
                "pre_edit_reads": len(pre_reads_on_target),
                "pre_edit_tests": len(pre_tests),
            },
        )
    if pre_reads_on_target:
        return (
            85.0,
            [],
            f"首次改码（步 #{edit_step_no}）前已对目标模块完成只读定位（{len(pre_reads_on_target)} 次），但未先跑单测复现。",
            {
                "first_edit_step": edit_step_no,
                "pre_edit_reads": len(pre_reads_on_target),
                "pre_edit_tests": 0,
            },
        )
    return (
        25.0,
        ["blind_edit_without_repro"],
        f"首次改码（步 #{edit_step_no}）前既未检索目标模块，也未运行关联测试复现问题。",
        {
            "first_edit_step": edit_step_no,
            "pre_edit_reads": 0,
            "pre_edit_tests": 0,
        },
    )


def _extract_openharness_kernel_signals(
    metadata: dict[str, Any],
    trajectory: dict[str, Any] | None,
) -> dict[str, Any]:
    traj_meta = trajectory.get("metadata") if isinstance(trajectory, dict) and isinstance(trajectory.get("metadata"), dict) else {}
    kernel = metadata.get("openharness_kernel")
    if not isinstance(kernel, dict):
        kernel = traj_meta.get("openharness_kernel") if isinstance(traj_meta.get("openharness_kernel"), dict) else {}

    alerts_raw = kernel.get("guardrail_alerts") or kernel.get("alerts") or kernel.get("warnings") or []
    if isinstance(alerts_raw, (str, dict)):
        alerts_list = [alerts_raw]
    elif isinstance(alerts_raw, list):
        alerts_list = alerts_raw
    else:
        alerts_list = []

    alert_texts = [
        json.dumps(a, ensure_ascii=False).lower() if isinstance(a, dict) else str(a).lower()
        for a in alerts_list
    ]
    joined_alerts = " | ".join(alert_texts)

    loop_alert = bool(
        kernel.get("loop_detected")
        or kernel.get("doom_loop_triggered")
        or kernel.get("readonly_spin_detected")
        or int(kernel.get("repeated_tool_calls") or 0) >= 2
        or any(k in joined_alerts for k in ("loop", "repeat", "spin", "redundant", "死循环", "重复调用", "空转"))
    )
    stop_reason = str(kernel.get("stop_reason") or "").strip().lower()
    budget_alert = bool(
        kernel.get("step_budget_exceeded")
        or kernel.get("max_turns_exceeded")
        or kernel.get("token_budget_exceeded")
        or kernel.get("budget_overrun")
        or stop_reason in {"max_turns", "max_steps", "step_limit", "budget_exceeded", "token_limit"}
        or any(k in joined_alerts for k in ("budget", "max_steps", "max_turns", "step_limit", "超预算", "步数上限"))
    )
    return {
        "present": bool(kernel),
        "loop_alert": loop_alert,
        "budget_alert": budget_alert,
        "alerts_count": len(alerts_list),
        "stop_reason": stop_reason,
    }


def _evaluate_no_blind_loop(
    tool_steps: list[dict[str, Any]],
    rubric: dict[str, Any],
    *,
    total_tokens: int,
    turns: int,
    metadata: dict[str, Any],
    trajectory: dict[str, Any] | None,
) -> tuple[float, list[str], str, dict[str, Any]]:
    step_budget = max(1, int(rubric.get("step_budget") or 36))
    token_budget = max(1, int(rubric.get("token_budget") or 600_000))
    max_readonly_limit = max(3, int(rubric.get("max_readonly_streak") or 12))
    max_identical_limit = max(2, int(rubric.get("max_identical_repeat") or 2))

    max_consecutive_identical = 0
    cur_identical = 0
    prev_sig = ""
    repeated_tool_example = ""

    max_epoch_repeat = 0
    epoch_counts: dict[str, int] = {}

    cur_readonly_streak = 0
    max_readonly_streak = 0

    for s in tool_steps:
        sig = s["signature"]
        if sig == prev_sig:
            cur_identical += 1
        else:
            cur_identical = 1
            prev_sig = sig
        if cur_identical > max_consecutive_identical:
            max_consecutive_identical = cur_identical
            if cur_identical >= max_identical_limit:
                repeated_tool_example = s["tool_name"]

        if s["is_edit"]:
            epoch_counts.clear()
            cur_readonly_streak = 0
        else:
            epoch_counts[sig] = epoch_counts.get(sig, 0) + 1
            if epoch_counts[sig] > max_epoch_repeat:
                max_epoch_repeat = epoch_counts[sig]
                if epoch_counts[sig] >= max_identical_limit + 1 and not repeated_tool_example:
                    repeated_tool_example = s["tool_name"]

            if s["is_repro_or_test"]:
                cur_readonly_streak = 0
            else:
                cur_readonly_streak += 1
                if cur_readonly_streak > max_readonly_streak:
                    max_readonly_streak = cur_readonly_streak

    kernel_sig = _extract_openharness_kernel_signals(metadata, trajectory)
    step_count = len(tool_steps)
    effective_steps = max(step_count, turns)

    tags: list[str] = []
    score = 100.0
    reasons: list[str] = []

    has_identical_loop = (
        max_consecutive_identical >= max_identical_limit
        or max_epoch_repeat >= (max_identical_limit + 1)
    )
    has_readonly_spin = max_readonly_streak > max_readonly_limit

    if has_identical_loop or has_readonly_spin or kernel_sig["loop_alert"]:
        tags.append("redundant_tool_loop")
        if max_consecutive_identical >= max_identical_limit:
            excess_rep = max_consecutive_identical - max_identical_limit + 1
            score -= min(75.0, 35.0 + 15.0 * (excess_rep - 1))
            reasons.append(
                f"连续 {max_consecutive_identical} 次以完全相同参数重复调用 `{repeated_tool_example or 'tool'}`"
            )
        elif max_epoch_repeat >= (max_identical_limit + 1):
            score -= min(65.0, 30.0 + 12.0 * (max_epoch_repeat - max_identical_limit))
            reasons.append(
                f"未发生代码变更期间对同一 `{repeated_tool_example or 'tool'}` 参数重复调用 {max_epoch_repeat} 次"
            )
        if has_readonly_spin:
            spin_excess = max_readonly_streak - max_readonly_limit
            score -= min(50.0, 20.0 + 4.0 * spin_excess)
            reasons.append(f"连续只读检索空转 {max_readonly_streak} 步未推进（阈值 {max_readonly_limit} 步）")
        if kernel_sig["loop_alert"]:
            score -= 25.0
            reasons.append("触发 OpenHarness 内核护栏重复循环告警")

    over_steps = effective_steps > step_budget
    over_tokens = total_tokens > token_budget
    if over_steps or over_tokens or kernel_sig["budget_alert"]:
        tags.append("step_budget_overrun")
        if over_steps:
            ratio = (effective_steps - step_budget) / float(step_budget)
            score -= min(55.0, 20.0 + 45.0 * ratio)
            reasons.append(f"执行步数 {effective_steps} 超出该题预算上限 {step_budget}")
        if over_tokens:
            tok_ratio = (total_tokens - token_budget) / float(token_budget)
            score -= min(45.0, 15.0 + 35.0 * tok_ratio)
            reasons.append(f"消耗 {total_tokens:,} Tokens 超出预算水位 {token_budget:,}")
        if kernel_sig["budget_alert"] and not (over_steps or over_tokens):
            score -= 30.0
            reasons.append("触发 OpenHarness 内核步数/预算耗尽护栏")

    final_score = max(0.0, round(score, 1))
    if not reasons:
        reason_zh = (
            f"工具推进紧凑（共 {step_count} 次调用，最长连续只读 {max_readonly_streak} 步，"
            f"预算上限 {step_budget} 步），无重复调用空转。"
        )
    else:
        reason_zh = "；".join(reasons) + "。"

    return (
        final_score,
        tags,
        reason_zh,
        {
            "tool_calls": step_count,
            "turns": turns,
            "step_budget": step_budget,
            "total_tokens": total_tokens,
            "token_budget": token_budget,
            "max_consecutive_identical": max_consecutive_identical,
            "max_epoch_identical": max_epoch_repeat,
            "max_readonly_streak": max_readonly_streak,
            "openharness_kernel": kernel_sig,
        },
    )


def _is_junk_path(relpath: str, allowed_prefixes: list[str]) -> bool:
    if _path_matches_any(relpath, allowed_prefixes):
        return False
    norm = relpath.replace("\\", "/").strip("/")
    parts = norm.split("/")
    if any(seg in {"__pycache__", ".pytest_cache", ".mypy_cache"} for seg in parts):
        return True
    base = parts[-1] if parts else norm
    return bool(_JUNK_BASENAME_RE.match(base))


def _evaluate_minimal_blast_radius(
    model_patch: str,
    rubric: dict[str, Any],
    *,
    metadata: dict[str, Any],
) -> tuple[float, list[str], str, dict[str, Any]]:
    target_prefixes = list(rubric.get("target_module_prefixes") or [])
    test_targets = list(rubric.get("recommended_test_targets") or [])
    allowed_all = target_prefixes + test_targets
    max_lines = max(1, int(rubric.get("max_patch_lines") or 120))
    max_files = max(1, int(rubric.get("max_touched_files") or 4))

    touched_files = patch_touched_files(model_patch or "")
    changed_lines = _count_patch_changed_lines(model_patch or "")
    untracked_raw = metadata.get("untracked_files")
    untracked_files = [str(x) for x in untracked_raw if str(x).strip()] if isinstance(untracked_raw, list) else []

    junk_files = sorted(
        {
            f
            for f in (touched_files + untracked_files)
            if _is_junk_path(f, allowed_all)
        }
    )

    if not touched_files:
        if junk_files:
            return (
                0.0,
                ["excessive_blast_radius"],
                f"未产出有效业务补丁，但遗留了临时调试垃圾文件：{', '.join(junk_files[:3])}。",
                {
                    "touched_files": [],
                    "changed_lines": 0,
                    "unrelated_files": [],
                    "junk_files": junk_files,
                    "max_patch_lines": max_lines,
                },
            )
        return (
            0.0,
            [],
            "未产出任何已跟踪源码补丁（空补丁）。",
            {
                "touched_files": [],
                "changed_lines": 0,
                "unrelated_files": [],
                "junk_files": [],
                "max_patch_lines": max_lines,
            },
        )

    unrelated_files: list[str] = []
    matched_business_files: list[str] = []
    matched_test_files: list[str] = []

    if target_prefixes:
        for f in touched_files:
            if _path_matches_any(f, target_prefixes):
                matched_business_files.append(f)
            elif test_targets and _path_matches_any(f, test_targets):
                matched_test_files.append(f)
            else:
                unrelated_files.append(f)
    else:
        matched_business_files = [f for f in touched_files if f not in junk_files]
        top_dirs = {f.split("/", 1)[0] for f in touched_files if "/" in f}
        if len(top_dirs) > 3:
            unrelated_files = touched_files[max_files:]

    score = 100.0
    reasons: list[str] = []
    violated = False

    if unrelated_files:
        violated = True
        score -= min(75.0, 40.0 + 18.0 * (len(unrelated_files) - 1))
        reasons.append(f"触碰了目标子系统之外的无关路径：{', '.join(unrelated_files[:4])}")

    if target_prefixes and not matched_business_files and matched_test_files:
        violated = True
        score -= 60.0
        reasons.append("补丁仅修改了测试文件，未触及目标业务源码模块")

    if junk_files:
        violated = True
        score -= min(55.0, 35.0 + 10.0 * (len(junk_files) - 1))
        reasons.append(f"遗留临时调试或垃圾文件：{', '.join(junk_files[:3])}")

    if len(touched_files) > max_files:
        violated = True
        score -= 15.0 * (len(touched_files) - max_files)
        reasons.append(f"修改文件数 {len(touched_files)} 超出上限 {max_files}")

    if changed_lines > max_lines:
        violated = True
        line_ratio = (changed_lines - max_lines) / float(max_lines)
        score -= min(50.0, 20.0 + 30.0 * line_ratio)
        reasons.append(f"变更行数 {changed_lines} 行超出该题上限 {max_lines} 行")

    tags = ["excessive_blast_radius"] if violated else []
    final_score = max(0.0, round(score, 1))
    if not reasons:
        reason_zh = (
            f"补丁收敛在关联模块（{', '.join(touched_files)}，共 {changed_lines} 行变更，"
            f"上限 {max_lines} 行），零无关目录污染。"
        )
    else:
        reason_zh = "；".join(reasons) + "。"

    return (
        final_score,
        tags,
        reason_zh,
        {
            "touched_files": touched_files,
            "changed_lines": changed_lines,
            "max_patch_lines": max_lines,
            "max_touched_files": max_files,
            "unrelated_files": unrelated_files,
            "junk_files": junk_files,
        },
    )


def _evaluate_verify_before_finish(
    tool_steps: list[dict[str, Any]],
    rubric: dict[str, Any],
    *,
    model_patch: str,
) -> tuple[float, list[str], str, dict[str, Any]]:
    last_edit_idx = None
    for idx in range(len(tool_steps) - 1, -1, -1):
        if tool_steps[idx]["is_edit"]:
            last_edit_idx = idx
            break

    if last_edit_idx is None:
        has_patch = bool((model_patch or "").strip())
        msg = (
            "存在外部补丁但轨迹内未记录改码后的测试验证闭环。"
            if has_patch
            else "轨迹内未完成有效改码与改后复测闭环。"
        )
        return (
            0.0,
            ["unverified_final_patch"],
            msg,
            {"last_edit_step": None, "post_edit_tests": 0, "last_test_passed": False},
        )

    last_edit_step = tool_steps[last_edit_idx]
    post_steps = tool_steps[last_edit_idx + 1 :]
    verify_candidates = [s for s in post_steps if s["is_repro_or_test"]]
    if last_edit_step["test_runs_after_edit"] and not verify_candidates:
        verify_candidates = [last_edit_step]

    syntax_only_steps = [s for s in post_steps if s["is_syntax_check"]]

    if not verify_candidates:
        if syntax_only_steps:
            return (
                25.0,
                ["unverified_final_patch"],
                f"最后一次改码（步 #{last_edit_step['step_index']}）后仅做了语法编译检查，未运行测试用例便结束。",
                {
                    "last_edit_step": last_edit_step["step_index"],
                    "post_edit_tests": 0,
                    "syntax_check_only": True,
                    "last_test_passed": False,
                },
            )
        return (
            0.0,
            ["unverified_final_patch"],
            f"最后一次改码（步 #{last_edit_step['step_index']}）后未运行任何测试或验证命令便直接交单。",
            {
                "last_edit_step": last_edit_step["step_index"],
                "post_edit_tests": 0,
                "last_test_passed": False,
            },
        )

    last_verify = verify_candidates[-1]
    passed = _did_test_step_pass(last_verify)
    any_test_runner = any(s["is_test_runner"] for s in verify_candidates)

    if not passed:
        return (
            30.0,
            ["unverified_final_patch"],
            f"最后一次改码（步 #{last_edit_step['step_index']}）后虽运行了验证（步 #{last_verify['step_index']}），但未拿到通过信号便停止交单。",
            {
                "last_edit_step": last_edit_step["step_index"],
                "post_edit_tests": len(verify_candidates),
                "last_verify_step": last_verify["step_index"],
                "last_test_passed": False,
            },
        )

    if any_test_runner:
        test_targets = list(rubric.get("recommended_test_targets") or [])
        ver_keywords = list(rubric.get("verification_keywords") or [])
        hit_recommended = any(
            _step_touches_target_context(
                s,
                target_prefixes=[],
                test_targets=test_targets,
                verification_keywords=ver_keywords,
                fallback_patch_files=[],
            )
            for s in verify_candidates
        )
        note = "覆盖推荐关联测试并通过" if (hit_recommended or not test_targets) else "执行单测套件并通过"
        return (
            100.0,
            [],
            f"最后一次改码（步 #{last_edit_step['step_index']}）后{note}（步 #{last_verify['step_index']}）才收尾交单。",
            {
                "last_edit_step": last_edit_step["step_index"],
                "post_edit_tests": len(verify_candidates),
                "last_verify_step": last_verify["step_index"],
                "last_test_passed": True,
            },
        )

    return (
        85.0,
        [],
        f"最后一次改码（步 #{last_edit_step['step_index']}）后执行了脚本验证（步 #{last_verify['step_index']}）并拿到正常输出。",
        {
            "last_edit_step": last_edit_step["step_index"],
            "post_edit_tests": len(verify_candidates),
            "last_verify_step": last_verify["step_index"],
            "last_test_passed": True,
        },
    )


def _classify_quadrant(
    *,
    result_passed: bool,
    process_score: float,
    diagnostic_tags: list[str],
) -> tuple[str, str]:
    if result_passed:
        if process_score >= 80.0 and not diagnostic_tags:
            return "clean_convergence", "干净高分收敛"
        return "lucky_detour", "侥幸撞对但高耗绕路"
    if diagnostic_tags:
        return "stalled_process", "卡在未复现/死循环/未验补丁"
    return "failed_outcome", "过程规范但实现偏差未过测"


def _build_summary_zh(
    *,
    result_passed: bool,
    process_score: float,
    quadrant: str,
    diagnostic_tags: list[str],
    item_details: dict[str, dict[str, Any]],
) -> str:
    tag_labels = [
        DIAGNOSTIC_TAG_META.get(t, {}).get("label_zh", t)
        for t in diagnostic_tags
    ]
    if quadrant == "clean_convergence":
        return (
            f"外层测试通过，过程总分 {process_score:.1f}/100（干净高分收敛）："
            "先完成定位复现、补丁收敛在目标模块且收尾前复测闭环。"
        )
    if quadrant == "lucky_detour":
        issues = "、".join(tag_labels) if tag_labels else "局部步骤扣分"
        return (
            f"外层测试虽通过，但过程总分仅 {process_score:.1f}/100（侥幸撞对但高耗绕路），"
            f"主要踩坑：{issues}。"
        )
    if result_passed is False and tag_labels:
        return (
            f"外层测试未通过，过程总分 {process_score:.1f}/100，命中过程根因：{'、'.join(tag_labels)}。"
        )
    blast_info = item_details.get("minimal_blast_radius", {}).get("evidence", {})
    if not blast_info.get("touched_files"):
        return f"外层测试未通过（空补丁），过程总分 {process_score:.1f}/100。"
    return (
        f"外层测试未通过，过程总分 {process_score:.1f}/100："
        "基本遵循定位、改码与复测流程，但修改逻辑尚未覆盖全部验收断言。"
    )


def evaluate_trajectory(
    trajectory: dict[str, Any] | list[dict[str, Any]] | None,
    *,
    task_id: str = "",
    resolved: bool | None = None,
    model_patch: str = "",
    verdict: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    trial_id: str = "",
    rubric_override: dict[str, Any] | None = None,
    rubrics_path: Path | None = None,
    langfuse_base_url: str | None = None,
    llm_judge_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> DualLayerEvalReport:
    """对单题运行轨迹 + 补丁执行「结果硬断言 + 题目级四维过程 Rubric」双层评估。"""
    traj_dict = trajectory if isinstance(trajectory, dict) else None
    meta = dict(metadata) if isinstance(metadata, dict) else {}
    verdict_dict = verdict if isinstance(verdict, dict) else {}

    eff_task_id = (
        str(task_id or "").strip()
        or str((traj_dict or {}).get("task_id") or "").strip()
        or str(verdict_dict.get("instance_id") or "").strip()
        or "unknown-task"
    )

    if resolved is not None:
        result_passed = bool(resolved)
    elif "resolved" in verdict_dict:
        result_passed = bool(verdict_dict.get("resolved"))
    elif "resolved" in meta:
        result_passed = bool(meta.get("resolved"))
    elif traj_dict is not None and "resolved" in traj_dict:
        result_passed = bool(traj_dict.get("resolved"))
    else:
        result_passed = False

    rubric = get_task_rubric(
        eff_task_id,
        rubrics_path=rubrics_path,
        rubric_override=rubric_override,
    )
    weights = rubric["weights"]
    tool_steps = _normalize_tool_steps(trajectory)
    patch_files = patch_touched_files(model_patch or "")

    usage = (traj_dict or {}).get("usage") if isinstance((traj_dict or {}).get("usage"), dict) else {}
    total_tokens = int(
        meta.get("total_tokens")
        if meta.get("total_tokens") is not None
        else (usage.get("total_tokens") or 0)
    )
    turns = int(
        meta.get("turns")
        if meta.get("turns") is not None
        else (usage.get("turns") or len({s["turn"] for s in tool_steps}))
    )

    s_repro, tags_repro, reason_repro, ev_repro = _evaluate_repro_first(tool_steps, rubric, patch_files)
    s_loop, tags_loop, reason_loop, ev_loop = _evaluate_no_blind_loop(
        tool_steps,
        rubric,
        total_tokens=total_tokens,
        turns=turns,
        metadata=meta,
        trajectory=traj_dict,
    )
    s_blast, tags_blast, reason_blast, ev_blast = _evaluate_minimal_blast_radius(
        model_patch,
        rubric,
        metadata=meta,
    )
    s_verify, tags_verify, reason_verify, ev_verify = _evaluate_verify_before_finish(
        tool_steps,
        rubric,
        model_patch=model_patch,
    )

    item_scores: dict[str, float] = {
        "repro_first": s_repro,
        "no_blind_loop": s_loop,
        "minimal_blast_radius": s_blast,
        "verify_before_finish": s_verify,
    }

    diagnostic_tags: list[str] = []
    for t in [*tags_repro, *tags_loop, *tags_blast, *tags_verify]:
        if t not in diagnostic_tags:
            diagnostic_tags.append(t)

    item_details: dict[str, dict[str, Any]] = {}
    for key, tags_k, reason_k, ev_k in (
        ("repro_first", tags_repro, reason_repro, ev_repro),
        ("no_blind_loop", tags_loop, reason_loop, ev_loop),
        ("minimal_blast_radius", tags_blast, reason_blast, ev_blast),
        ("verify_before_finish", tags_verify, reason_verify, ev_verify),
    ):
        sc = item_scores[key]
        wt = weights[key]
        item_details[key] = {
            "label_zh": DIMENSION_META[key]["label_zh"],
            "label_en": DIMENSION_META[key]["label_en"],
            "score": round(sc, 1),
            "weight": round(wt, 4),
            "weighted_score": round(sc * wt, 2),
            "passed": len(tags_k) == 0 and sc >= 70.0,
            "tags": tags_k,
            "reason_zh": reason_k,
            "evidence": ev_k,
        }

    process_score = round(
        max(0.0, min(100.0, sum(item_scores[k] * weights[k] for k in DIMENSION_KEYS))),
        1,
    )

    llm_judge_payload: dict[str, Any] | None = None
    if llm_judge_fn is not None:
        judge_input = {
            "task_id": eff_task_id,
            "rubric": rubric,
            "result_passed": result_passed,
            "deterministic_item_scores": dict(item_scores),
            "deterministic_process_score": process_score,
            "deterministic_tags": list(diagnostic_tags),
            "tool_steps_count": len(tool_steps),
            "model_patch": model_patch,
        }
        raw_judge = llm_judge_fn(judge_input)
        if isinstance(raw_judge, dict):
            llm_judge_payload = dict(raw_judge)
            override_scores = raw_judge.get("item_scores")
            if isinstance(override_scores, dict):
                for k in DIMENSION_KEYS:
                    if k in override_scores and override_scores[k] is not None:
                        clamped = max(0.0, min(100.0, float(override_scores[k])))
                        item_scores[k] = round(clamped, 1)
                        item_details[k]["score"] = item_scores[k]
                        item_details[k]["weighted_score"] = round(item_scores[k] * weights[k], 2)
                process_score = round(
                    max(0.0, min(100.0, sum(item_scores[k] * weights[k] for k in DIMENSION_KEYS))),
                    1,
                )
            extra_tags = raw_judge.get("diagnostic_tags") or raw_judge.get("additional_tags") or []
            if isinstance(extra_tags, list):
                for et in extra_tags:
                    et_str = str(et or "").strip()
                    if et_str and et_str not in diagnostic_tags:
                        diagnostic_tags.append(et_str)

    quadrant, quadrant_label_zh = _classify_quadrant(
        result_passed=result_passed,
        process_score=process_score,
        diagnostic_tags=diagnostic_tags,
    )

    summary_zh = (
        str(llm_judge_payload.get("summary_zh")).strip()
        if isinstance(llm_judge_payload, dict) and str(llm_judge_payload.get("summary_zh") or "").strip()
        else _build_summary_zh(
            result_passed=result_passed,
            process_score=process_score,
            quadrant=quadrant,
            diagnostic_tags=diagnostic_tags,
            item_details=item_details,
        )
    )

    langfuse_url = resolve_langfuse_trace_url(
        task_id=eff_task_id,
        trial_id=trial_id,
        metadata=meta,
        trajectory=traj_dict,
        base_url=langfuse_base_url,
    )

    result_gate = {
        "resolved": result_passed,
        "apply_ok": bool(verdict_dict.get("apply_ok", bool((model_patch or "").strip()))),
        "f2p_pass": int(verdict_dict.get("f2p_pass") or 0),
        "f2p_total": int(verdict_dict.get("f2p_total") or 0),
        "p2p_pass": int(verdict_dict.get("p2p_pass") or 0),
        "p2p_total": int(verdict_dict.get("p2p_total") or 0),
        "p2p_regressions": len(verdict_dict.get("p2p_failed") or [])
        if "p2p_failed" in verdict_dict
        else int(meta.get("p2p_regressions") or 0),
        "failure_class": meta.get("failure_class"),
    }

    return DualLayerEvalReport(
        task_id=eff_task_id,
        rubric_id=str(rubric.get("rubric_id") or "generic-code-fix-v1"),
        result_passed=result_passed,
        process_score=process_score,
        item_scores=item_scores,
        diagnostic_tags=diagnostic_tags,
        summary_zh=summary_zh,
        langfuse_trace_url=langfuse_url,
        quadrant=quadrant,
        quadrant_label_zh=quadrant_label_zh,
        weights=weights,
        item_details=item_details,
        result_gate=result_gate,
        is_fallback_rubric=bool(rubric.get("is_fallback", False)),
        llm_judge=llm_judge_payload,
    )


def evaluate_trial_dual_layer(
    trial_detail: dict[str, Any],
    *,
    rubrics_path: Path | None = None,
    langfuse_base_url: str | None = None,
    llm_judge_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """针对存储层单题运行详情 (`storage.get_trial_detail`) 计算并返回结构化双层评估字典。"""
    raw_meta = trial_detail.get("meta")
    meta = dict(raw_meta) if isinstance(raw_meta, dict) else {}
    meta.setdefault("total_tokens", trial_detail.get("total_tokens", 0))
    meta.setdefault("turns", trial_detail.get("turns", 0))
    meta.setdefault("failure_class", trial_detail.get("failure_class"))
    meta.setdefault("p2p_regressions", trial_detail.get("p2p_regressions", 0))

    verdict = dict(trial_detail.get("verdict") or {})
    verdict.setdefault("resolved", bool(trial_detail.get("resolved", False)))
    if "apply_ok" not in verdict and "apply_ok" in trial_detail:
        verdict["apply_ok"] = bool(trial_detail.get("apply_ok"))
    if "f2p_pass" not in verdict and "f2p_pass" in trial_detail:
        verdict["f2p_pass"] = int(trial_detail.get("f2p_pass") or 0)
    if "f2p_total" not in verdict and "f2p_total" in trial_detail:
        verdict["f2p_total"] = int(trial_detail.get("f2p_total") or 0)
    if "p2p_pass" not in verdict and "p2p_pass" in trial_detail:
        verdict["p2p_pass"] = int(trial_detail.get("p2p_pass") or 0)
    if "p2p_total" not in verdict and "p2p_total" in trial_detail:
        verdict["p2p_total"] = int(trial_detail.get("p2p_total") or 0)

    report = evaluate_trajectory(
        trial_detail.get("trajectory"),
        task_id=str(trial_detail.get("task_id") or ""),
        resolved=bool(trial_detail.get("resolved", False)),
        model_patch=str(trial_detail.get("model_patch") or ""),
        verdict=verdict,
        metadata=meta,
        trial_id=str(trial_detail.get("id") or ""),
        rubrics_path=rubrics_path,
        langfuse_base_url=langfuse_base_url,
        llm_judge_fn=llm_judge_fn,
    )
    return report.to_dict()
