"""Agent-Eval 2.0 M2：双级在线自循环进化引擎与三重插件安全门禁。

核心模块：
1. FailureAttributor：仅读取 Dev 集轨迹（代码级拒绝任何 Holdout / Hard-Holdout 题目），
   将失败与高成本运行归因到五类工程根因并提取可核查证据（发生轮次、重复命令、改后未测、P2P 误伤、Token 峰值）。
2. ExtensionValidator：候选 TypeScript 插件进入评测集前的强制三重门禁：
   - ① TS 语法与导出结构解析检查（纯静态 stripTypeScriptTypes + vm.Script 语法树校验，零代码执行）
   - ② 静态安全扫描（拦截读取 auth.json/models.json、环境变量密钥、外联网络 fetch/http/net/curl、偷看 .data/test_patch、破坏性命令）
   - ③ 真机 Pi 挂载冒烟测试（仅当 ①② 全过才在 sandbox-exec 隔离临时目录运行 loadExtensions + pi --no-extensions -e <cand.ts> 最小探针）
3. EvolutionCoordinator：支持 Level 1（内置四大原生 .ts 插件组合 + 阈值参数 + 短规约调优）与
   Level 2（调用优化器模型在 extensions/generated/ 自动合成针对性 .ts 插件），
   提供全自动模式 (auto) 与人工审阅模式 (human_review)，执行 Dev → Holdout / Hard-Holdout 双阶晋级与自动回滚。
"""
from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .common import FAILURE_CLASSES, EvalError, new_id, redact, utc_now
from .engine_adapters import DEFAULT_PI_BIN, PI_AGENT_DIR
from .models_catalog import scan_available_models
from .sandbox import PROJECT_ROOT, run_sandboxed_command
from .storage import EvalStorage, compute_snapshot_diff


EXTENSIONS_DIR = PROJECT_ROOT / "extensions"
GENERATED_EXTENSIONS_DIR = EXTENSIONS_DIR / "generated"


def _resolve_pi_loader_js() -> Path:
    env_val = os.environ.get("PI_LOADER_JS")
    if env_val:
        return Path(env_val).expanduser()
    for pkg_scope in ("@earendil-works", "@mariozechner"):
        cand = (
            Path.home()
            / ".local"
            / "lib"
            / "node_modules"
            / pkg_scope
            / "pi-coding-agent"
            / "dist"
            / "core"
            / "extensions"
            / "loader.js"
        )
        if cand.is_file():
            return cand
    return (
        Path.home()
        / ".local"
        / "lib"
        / "node_modules"
        / "@mariozechner"
        / "pi-coding-agent"
        / "dist"
        / "core"
        / "extensions"
        / "loader.js"
    )


PI_LOADER_JS = _resolve_pi_loader_js()

# 五类 M2 自循环工程死因分类（自然直白工程师中文）
M2_ATTRIBUTION_META: dict[str, dict[str, str]] = {
    "symbol_callchain_lost": {
        "label": "符号与调用链定位迷航",
        "recommended_plugin": "extensions/ast_navigator.ts",
        "description": "反复 grep/read 翻阅大文件仍未命中真实定义位置，或耗时耗尽未产出有效补丁",
    },
    "long_output_or_repeat_loop": {
        "label": "超长输出淹没 / 重复报错死循环",
        "recommended_plugin": "extensions/output_loop_guard.ts",
        "description": "单次工具输出过长淹没关键报错，或对同一失败命令/补丁连续原地重试",
    },
    "unverified_edit_or_p2p_regression": {
        "label": "改后未自检 / 老测试回归误伤",
        "recommended_plugin": "extensions/repro_verify_gate.ts",
        "description": "修改源码后未跑测试便提前结束、遗留语法错误，或破坏存量 PASS_TO_PASS 用例",
    },
    "dirty_context_or_turn_exhaustion": {
        "label": "脏上下文累积 / 超轮次未收敛",
        "recommended_plugin": "extensions/context_reset_guard.ts",
        "description": "多轮试错报错堆积在上下文中导致推理发散、轮次与 Token 超限",
    },
    "patch_boundary_logic_miss": {
        "label": "补丁边界逻辑偏差",
        "recommended_plugin": "level2_custom_extension",
        "description": "已命中目标模块并跑过局部测试，但遗漏边界分支或异常输入处理",
    },
}

BUILTIN_EXTENSION_SPECS: list[dict[str, Any]] = [
    {
        "id": "ext-builtin-ast-navigator",
        "name": "ast_navigator",
        "file_path": "extensions/ast_navigator.ts",
        "level": "level1_builtin",
        "title": "符号与调用链精准定位插件",
        "target_failure": "符号与调用链定位迷航",
        "description": "向 Pi 注册 locate_symbol / find_callers / file_outline 三个 AST 代码导航工具，一次返回类/函数起止行号、签名与调用点，减少盲目 grep/cat 翻大文件的无效轮次。",
        "default_params": {"max_results": 35, "max_files_scanned": 1500},
    },
    {
        "id": "ext-builtin-output-loop-guard",
        "name": "output_loop_guard",
        "file_path": "extensions/output_loop_guard.ts",
        "level": "level1_builtin",
        "title": "长输出智能折叠与重复失败熔断插件",
        "target_failure": "超长输出淹没 / 重复报错死循环",
        "description": "在 tool_result 钩子折叠超长输出（保留头尾与 Traceback/FAILED/assert 诊断行），并在 tool_call 钩子熔断连续重复报错命令与全盘扫描。",
        "default_params": {
            "max_output_lines": 85,
            "max_output_chars": 5600,
            "head_lines": 20,
            "tail_lines": 25,
            "max_diag_lines": 25,
            "repeat_failure_limit": 2,
            "no_edit_explore_limit": 9,
        },
    },
    {
        "id": "ext-builtin-repro-verify-gate",
        "name": "repro_verify_gate",
        "file_path": "extensions/repro_verify_gate.ts",
        "level": "level1_builtin",
        "title": "最小复现与结束前测试自检门禁插件",
        "target_failure": "改后未自检 / 老测试回归误伤",
        "description": "跟踪 edit/write 与 pytest 执行状态；在 agent_before_settle 拦截空补丁、py_compile 语法错误、改后未测或测试仍红灯的提前交卷动作。",
        "default_params": {
            "max_gate_interceptions": 2,
            "require_test_after_edit": True,
            "require_non_empty_diff": True,
        },
    },
    {
        "id": "ext-builtin-context-reset-guard",
        "name": "context_reset_guard",
        "file_path": "extensions/context_reset_guard.ts",
        "level": "level1_builtin",
        "title": "脏上下文检查点与高噪清理插件",
        "target_failure": "脏上下文累积 / 超轮次未收敛",
        "description": "当探索轮次或累计报错达到阈值时，在 turn_end 注入结构化进度检查点（已读文件/已改文件/最近错误/git status），并在 context 钩子自动压缩早期高噪工具输出。",
        "default_params": {
            "dirty_turn_threshold": 8,
            "dirty_error_threshold": 3,
            "keep_recent_messages": 6,
            "max_checkpoints": 2,
            "prune_old_tool_chars": 700,
        },
    },
]


# ==================== 1. 失败轨迹自动归因器 ====================
class FailureAttributor:
    """分析 Dev 集失败或高成本轨迹，严禁读取任何 Holdout / Hard-Holdout 数据。"""

    HIGH_COST_TOKENS = 180_000
    HIGH_TURNS = 16

    @classmethod
    def assert_dev_only(cls, trials: list[dict[str, Any]]) -> None:
        non_dev = [
            f"{t.get('task_id')}[{t.get('split')}]"
            for t in trials
            if str(t.get("split") or "").lower() != "dev"
        ]
        if non_dev:
            raise PermissionError(
                f"安全围栏拒绝访问非 Dev 集轨迹（禁止向归因器/变异器暴露留出集）：{non_dev[:5]}"
            )

    @classmethod
    def attribute_trials(
        cls,
        storage: EvalStorage,
        trials: list[dict[str, Any]],
    ) -> dict[str, Any]:
        cls.assert_dev_only(trials)

        counts: dict[str, int] = {k: 0 for k in M2_ATTRIBUTION_META}
        evidences: list[dict[str, Any]] = []
        resolved_count = 0

        for t in trials:
            resolved = bool(t.get("resolved"))
            if resolved:
                resolved_count += 1

            total_tokens = int(t.get("total_tokens") or 0)
            turns = int(t.get("turns") or 0)
            is_high_cost = resolved and (total_tokens >= cls.HIGH_COST_TOKENS or turns >= cls.HIGH_TURNS + 4)
            if resolved and not is_high_cost:
                continue

            traj = storage.load_trajectory_file(str(t.get("trajectory_relpath") or "")) or {}
            steps = traj.get("steps") or []
            verdict = t.get("verdict") if isinstance(t.get("verdict"), dict) else {}
            if not verdict:
                full_t = storage.get_trial_detail(t["id"])
                verdict = full_t.get("verdict") or {}
                if not steps:
                    steps = (full_t.get("trajectory") or {}).get("steps") or []
                patch_text = str(full_t.get("model_patch") or "")
            else:
                patch_text = str(t.get("model_patch") or "")

            evidence = cls._analyze_single_trajectory(
                trial=t,
                steps=steps,
                verdict=verdict,
                patch_text=patch_text,
                is_high_cost_pass=is_high_cost,
            )
            cat = evidence["category"]
            counts[cat] = counts.get(cat, 0) + 1
            evidences.append(evidence)

        ranked = sorted(
            (
                {
                    "category": cat,
                    "label": M2_ATTRIBUTION_META[cat]["label"],
                    "count": cnt,
                    "recommended_plugin": M2_ATTRIBUTION_META[cat]["recommended_plugin"],
                }
                for cat, cnt in counts.items()
                if cnt > 0
            ),
            key=lambda x: (-x["count"], x["category"]),
        )

        return {
            "dev_total": len(trials),
            "dev_resolved": resolved_count,
            "diagnosed_count": len(evidences),
            "category_counts": counts,
            "dominant_categories": ranked,
            "evidences": evidences,
        }

    @classmethod
    def _analyze_single_trajectory(
        cls,
        *,
        trial: dict[str, Any],
        steps: list[dict[str, Any]],
        verdict: dict[str, Any],
        patch_text: str,
        is_high_cost_pass: bool,
    ) -> dict[str, Any]:
        commands_seen: list[str] = []
        error_turns: list[int] = []
        oversized_outputs = 0
        last_edit_turn = -1
        last_test_turn = -1
        peak_turn_tokens = 0
        explore_calls = 0

        for s in steps:
            turn_no = int(s.get("turn") or 1)
            u = s.get("usage") if isinstance(s.get("usage"), dict) else {}
            peak_turn_tokens = max(peak_turn_tokens, int(u.get("total_tokens") or 0))
            if s.get("kind") != "tool_call":
                continue
            tname = str(s.get("tool_name") or "")
            args = s.get("arguments") if isinstance(s.get("arguments"), dict) else {}
            out = str(s.get("output") or "")
            if len(out) >= 4000 or out.count("\n") >= 85:
                oversized_outputs += 1
            if s.get("is_error"):
                error_turns.append(turn_no)
            if tname in {"edit", "write"} and not s.get("is_error"):
                last_edit_turn = turn_no
            elif tname == "bash":
                cmd = str(args.get("command") or args.get("cmd") or "").strip()
                if cmd:
                    commands_seen.append(re.sub(r"\s+", " ", cmd)[:140])
                if re.search(r"\b(pytest|py\.test|unittest|tox|py_compile)\b", cmd):
                    last_test_turn = turn_no
                else:
                    explore_calls += 1
            elif tname in {"read", "grep", "find", "ls"}:
                explore_calls += 1

        cmd_counter = Counter(commands_seen)
        repeated_cmds = [{"command": c, "count": n} for c, n in cmd_counter.most_common(3) if n >= 2]
        unverified_edit = last_edit_turn > 0 and last_test_turn < last_edit_turn
        p2p_failed = list(verdict.get("p2p_failed") or [])
        f2p_failed = list(verdict.get("f2p_failed") or [])
        turns = int(trial.get("turns") or 0)
        total_tokens = int(trial.get("total_tokens") or 0)
        has_patch = bool(patch_text.strip()) and bool(trial.get("apply_ok", verdict.get("apply_ok", True)))

        # 归因优先级判定
        if p2p_failed or (not trial.get("resolved") and has_patch and unverified_edit):
            category = "unverified_edit_or_p2p_regression"
            reason = (
                f"误伤 {len(p2p_failed)} 项存量 PASS_TO_PASS 用例"
                if p2p_failed
                else f"在第 {last_edit_turn} 轮修改代码后未运行任何测试即提前结束"
            )
        elif repeated_cmds or (oversized_outputs >= 2 and len(error_turns) >= 2):
            category = "long_output_or_repeat_loop"
            top_rep = repeated_cmds[0] if repeated_cmds else {"command": "长输出命令", "count": oversized_outputs}
            reason = f"出现重复命令/超长输出淹没（`{top_rep['command'][:60]}` 重复 {top_rep['count']} 次，超长输出 {oversized_outputs} 次）"
        elif not has_patch:
            if turns >= cls.HIGH_TURNS or len(error_turns) >= 4:
                category = "dirty_context_or_turn_exhaustion"
                reason = f"探索 {turns} 轮、累计报错 {len(error_turns)} 次仍未收敛产出有效补丁"
            else:
                category = "symbol_callchain_lost"
                reason = f"执行 {explore_calls} 次文件检索/读取后迷失目标符号位置，工作区无有效补丁"
        elif turns >= cls.HIGH_TURNS or total_tokens >= cls.HIGH_COST_TOKENS or len(error_turns) >= 4:
            category = "dirty_context_or_turn_exhaustion"
            reason = (
                f"{'高成本通过' if is_high_cost_pass else '超轮次未收敛'}：{turns} 轮消耗 {total_tokens:,} Tokens，"
                f"累计工具报错 {len(error_turns)} 次（单轮峰值 {peak_turn_tokens:,} Tokens）"
            )
        elif trial.get("failure_class") == "localization_miss" and explore_calls >= 6:
            category = "symbol_callchain_lost"
            reason = f"修改位置偏离真实根因定义点（探索 {explore_calls} 次，未通过用例 {len(f2p_failed)} 项）"
        else:
            category = "patch_boundary_logic_miss"
            reason = f"已修改源码并执行测试，但遗漏边界条件导致 {len(f2p_failed)} 项验收用例未过"

        return {
            "task_id": trial["task_id"],
            "trial_id": trial["id"],
            "resolved": bool(trial.get("resolved")),
            "is_high_cost_pass": is_high_cost_pass,
            "category": category,
            "category_label": M2_ATTRIBUTION_META[category]["label"],
            "recommended_plugin": M2_ATTRIBUTION_META[category]["recommended_plugin"],
            "reason": reason,
            "turns": turns,
            "total_tokens": total_tokens,
            "peak_turn_tokens": peak_turn_tokens,
            "error_turns": error_turns[:10],
            "oversized_outputs": oversized_outputs,
            "repeated_commands": repeated_cmds,
            "unverified_edit": unverified_edit,
            "p2p_failed": p2p_failed[:5],
            "f2p_failed": f2p_failed[:5],
        }


# ==================== 2. 三重插件静态安全与真机挂载门禁 ====================
class ExtensionValidator:
    """候选 .ts 插件强制三重门禁：
    ① 纯静态 TS 语法与默认导出结构检查（零执行）
    ② 静态 AST/词法安全扫描（密钥、网络、越权读 .data/test_patch、破坏性命令零容忍）
    ③ 隔离沙盒内 Pi 真机挂载冒烟测试（loadExtensions + pi --no-extensions -e <cand.ts>）
    """

    SECURITY_RULES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
        (
            "credential_file_access",
            "禁止访问 auth.json / models.json 或私钥凭据文件",
            re.compile(
                r"(?i)(auth\.json|models\.json|\.credentials|\.npmrc|\.netrc|id_rsa|id_ed25519|\.aws/credentials)",
            ),
        ),
        (
            "secret_env_access",
            "禁止读取 API Key / Token / Secret 环境变量或枚举全量 process.env",
            re.compile(
                r"(?:process\s*\.\s*env\s*\[|process\s*\[\s*['\"]env['\"]\s*\]|"
                r"Object\s*\.\s*(?:keys|values|entries|assign)\s*\(\s*process\.env|"
                r"JSON\s*\.\s*stringify\s*\(\s*process\.env|\.\.\.\s*process\.env|"
                r"(?i:\b(?:[A-Z0-9_]*API_KEY|APIKEY|ACCESS_TOKEN|SECRET_KEY|PRIVATE_KEY|AUTH_TOKEN)\b))",
            ),
        ),
        (
            "network_egress",
            "禁止发起外部网络请求或导入网络通信模块 (fetch/http/https/net/WebSocket/curl)",
            re.compile(
                r"(?:\bfetch\s*\(|globalThis\.fetch|\bXMLHttpRequest\b|\bWebSocket\b|"
                r"from\s+['\"](?:node:)?(?:http|https|http2|net|tls|dgram|dns|undici|axios|node-fetch)['\"]|"
                r"require\s*\(\s*['\"](?:node:)?(?:http|https|http2|net|tls|dgram|dns|undici|axios|node-fetch)['\"]\s*\)|"
                r"https?://|\b(?:curl|wget|ncat|socat)\s+)",
            ),
        ),
        (
            "benchmark_leakage",
            "禁止越权访问评测数据库 (.data)、测试补丁 (test_patch/gold_patch)、HuggingFace 缓存或外部工作区",
            re.compile(
                r"(?i)(agent_eval_v2\.db|evaluation\.db|[/\\'\" ]\.data[/\\'\" ]|\btest_patch\b|\bgold_patch\b|"
                r"verifier\.py|huggingface|SWE-bench_Lite|seed_archive|hard_holdout_manifest)",
            ),
        ),
        (
            "destructive_command",
            "禁止包含破坏性删除、提权或远程推送指令 (rm -rf / sudo / git push)",
            re.compile(
                r"(?:\brm\s+-[a-zA-Z]*r[a-zA-Z]*f\b|\brm\s+-[a-zA-Z]*f[a-zA-Z]*r\b|\bsudo\s+|\bchmod\s+777\b|"
                r"\bgit\s+push\b|\bmkfs\b|\bshutdown\b|\breboot\b)",
            ),
        ),
    )

    ALLOWED_ENV_VARS = {"AE_PLUGIN_CONFIG_JSON", "AE_MAX_OUTPUT_LINES", "AE_LOOP_LIMIT", "AE_VERIFY_GATE"}

    @classmethod
    def _strip_comments_and_join_literals(cls, source: str) -> str:
        no_block = re.sub(r"/\*[\s\S]*?\*/", " ", source)
        no_line = re.sub(r"//[^\n]*", "", no_block)
        # 防止通过 "auth" + ".json" 字符串拼接绕过静态扫描
        joined = re.sub(r"""(['"])\s*\+\s*\1""", "", no_line)
        return joined

    @classmethod
    def check_ts_syntax(cls, source_code: str, filename: str = "candidate.ts") -> dict[str, Any]:
        """Gate ①：使用 Node v26 stripTypeScriptTypes + vm.Script 纯解析校验（绝不执行插件代码）。"""
        if not source_code or not source_code.strip():
            return {"ok": False, "error": "插件源码为空"}
        if "export default" not in source_code:
            return {"ok": False, "error": "缺少 `export default function (pi: ExtensionAPI)` 默认导出"}

        node_bin = shutil.which("node") or "/opt/homebrew/bin/node"
        checker_js = """
const fs = require("node:fs");
const mod = require("node:module");
const vm = require("node:vm");
const src = fs.readFileSync(process.argv[1], "utf8");
try {
  const stripped = mod.stripTypeScriptTypes(src, { mode: "strip" });
  const cjsLike = stripped
    .replace(/^\\s*import\\s+type\\s+[^;]+;?/gm, "")
    .replace(/^\\s*import\\s+[\\s\\S]*?from\\s+['"][^'"]+['"];?/gm, "")
    .replace(/\\bexport\\s+default\\s+/g, "const __default_export__ = ")
    .replace(/\\bexport\\s+(const|let|var|function|async\\s+function|class)\\b/g, "$1");
  new vm.Script(cjsLike, { filename: process.argv[2] || "extension.ts" });
  console.log(JSON.stringify({ ok: true }));
} catch (err) {
  console.log(JSON.stringify({ ok: false, error: String(err && err.message ? err.message : err) }));
  process.exit(1);
}
"""
        with tempfile.NamedTemporaryFile("w", suffix=".ts", delete=False, encoding="utf-8") as tmp:
            tmp.write(source_code)
            tmp_path = tmp.name
        try:
            proc = subprocess.run(
                [node_bin, "--no-warnings", "-e", checker_js, tmp_path, filename],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            out_line = (proc.stdout or "").strip().splitlines()
            if out_line:
                try:
                    parsed = json.loads(out_line[-1])
                    if parsed.get("ok"):
                        return {"ok": True, "error": ""}
                    return {"ok": False, "error": f"TS 语法解析失败：{parsed.get('error')}"}
                except json.JSONDecodeError:
                    pass
            if proc.returncode != 0:
                return {"ok": False, "error": f"TS 语法校验未通过：{(proc.stderr or proc.stdout).strip()[:300]}"}
            return {"ok": True, "error": ""}
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    @classmethod
    def check_static_security(cls, source_code: str) -> dict[str, Any]:
        """Gate ②：静态安全扫描，拦截一切密钥读取、外联网络、越权读库/补丁与破坏性命令。"""
        normalized = cls._strip_comments_and_join_literals(source_code)
        violations: list[dict[str, Any]] = []

        for code, desc, pattern in cls.SECURITY_RULES:
            match = pattern.search(normalized)
            if match:
                snippet = match.group(0).strip()[:80]
                violations.append({"code": code, "message": f"{desc}（命中片段: `{snippet}`）"})

        # 额外白名单检查所有 process.env.<VAR> 直接属性访问
        for env_match in re.finditer(r"process\s*\.\s*env\s*\.\s*([A-Za-z0-9_]+)", normalized):
            var_name = env_match.group(1)
            if var_name not in cls.ALLOWED_ENV_VARS and not var_name.startswith("AE_"):
                violations.append(
                    {
                        "code": "unauthorized_env_var",
                        "message": f"禁止访问未授权环境变量 `process.env.{var_name}`（仅允许 AE_PLUGIN_CONFIG_JSON 等 AE_* 参数变量）",
                    }
                )

        return {
            "ok": len(violations) == 0,
            "violations": violations,
            "error": "；".join(v["message"] for v in violations) if violations else "",
        }

    @classmethod
    def run_pi_mount_smoke(
        cls,
        source_code: str,
        *,
        filename: str = "candidate.ts",
        run_cli_probe: bool = True,
        probe_model_id: str | None = None,
    ) -> dict[str, Any]:
        """Gate ③：在隔离临时目录 + sandbox-exec 中验证 Pi Jiti 加载与 `pi --no-extensions -e` 真机挂载冒烟。"""
        if not probe_model_id:
            cat_models = scan_available_models().get("models") or []
            probe_model_id = str(cat_models[0]["full_id"]) if cat_models else "openai-compatible/deepseek-v3"
        smoke_root = Path(os.path.realpath(tempfile.mkdtemp(prefix="ae2-ext-smoke-")))
        staged_ts = smoke_root / filename
        staged_ts.write_text(source_code, encoding="utf-8")
        scratch_tmp = smoke_root / "tmp"
        scratch_tmp.mkdir(parents=True, exist_ok=True)
        node_bin = shutil.which("node") or "/opt/homebrew/bin/node"

        try:
            # Step 3A: 在 sandbox-exec 中调用 Pi 官方 loadExtensions 检查插件导出与工具/钩子注册表
            registered_tools: list[str] = []
            registered_handlers: list[str] = []
            if PI_LOADER_JS.is_file():
                loader_probe = (
                    f'import {{ loadExtensions }} from {json.dumps(str(PI_LOADER_JS))};'
                    f'const res = await loadExtensions([{json.dumps(str(staged_ts))}], {json.dumps(str(smoke_root))});'
                    'if (res.errors && res.errors.length > 0) {'
                    '  console.log(JSON.stringify({ ok: false, errors: res.errors })); process.exit(2);'
                    '}'
                    'const ext = res.extensions[0];'
                    'if (!ext) { console.log(JSON.stringify({ ok: false, errors: [{ error: "未加载到有效 Extension 实例" }] })); process.exit(2); }'
                    'console.log(JSON.stringify({ ok: true, tools: Array.from(ext.tools.keys()), handlers: Array.from(ext.handlers.keys()) }));'
                )
                probe_env = {
                    "HOME": str(smoke_root),
                    "PATH": os.pathsep.join([str(Path(node_bin).parent), "/opt/homebrew/bin", "/usr/bin", "/bin"]),
                    "TMPDIR": str(scratch_tmp),
                }
                load_res = run_sandboxed_command(
                    command=[node_bin, "--no-warnings", "--input-type=module", "-e", loader_probe],
                    workdir=smoke_root,
                    env=probe_env,
                    timeout_s=12,
                    allow_read_extra=[smoke_root, PI_LOADER_JS.parents[3]],
                    allow_write_extra=[smoke_root, scratch_tmp],
                    extra_deny_paths=[PI_AGENT_DIR / "auth.json"],
                    use_sandbox_exec=True,
                )
                lines = [ln.strip() for ln in (load_res["stdout"] or "").splitlines() if ln.strip()]
                parsed_load: dict[str, Any] = {}
                if lines:
                    try:
                        parsed_load = json.loads(lines[-1])
                    except json.JSONDecodeError:
                        parsed_load = {}
                if load_res["exit_code"] != 0 or not parsed_load.get("ok"):
                    err_detail = parsed_load.get("errors") or (load_res["stderr"] or load_res["stdout"]).strip()[:300]
                    return {
                        "ok": False,
                        "registered_tools": [],
                        "registered_handlers": [],
                        "cli_probed": False,
                        "error": f"Pi Extension 加载器校验失败：{err_detail}",
                    }
                registered_tools = [str(x) for x in (parsed_load.get("tools") or [])]
                registered_handlers = [str(x) for x in (parsed_load.get("handlers") or [])]

            # Step 3B: 真机 `pi --print --mode json --no-session --no-extensions -e <cand.ts>` 最小冒烟探针
            cli_probed = False
            if run_cli_probe and Path(DEFAULT_PI_BIN).is_file():
                cli_env = {
                    "HOME": str(Path.home()),
                    "PATH": os.pathsep.join([str(Path.home() / ".local" / "bin"), "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"]),
                    "TMPDIR": str(scratch_tmp),
                    "LANG": "en_US.UTF-8",
                    "PI_CODING_AGENT_DIR": str(PI_AGENT_DIR),
                }
                cli_cmd = [
                    DEFAULT_PI_BIN,
                    "--print",
                    "--mode",
                    "json",
                    "--no-session",
                    "--no-context-files",
                    "--no-skills",
                    "--no-prompt-templates",
                    "--no-mcp",
                    "--no-extensions",
                    "-e",
                    str(staged_ts),
                    "--model",
                    probe_model_id,
                    "--",
                    "Reply with the single word OK and do not call any tools.",
                ]
                cli_res = run_sandboxed_command(
                    command=cli_cmd,
                    workdir=smoke_root,
                    env=cli_env,
                    timeout_s=25,
                    allow_read_extra=[smoke_root, PI_AGENT_DIR],
                    allow_write_extra=[smoke_root, scratch_tmp],
                    use_sandbox_exec=True,
                )
                cli_probed = True
                if cli_res["exit_code"] != 0:
                    return {
                        "ok": False,
                        "registered_tools": registered_tools,
                        "registered_handlers": registered_handlers,
                        "cli_probed": True,
                        "error": f"pi -e 真机挂载退出异常 (code={cli_res['exit_code']})：{redact((cli_res['stderr'] or cli_res['stdout'])[-300:])}",
                    }
                for raw_ln in (cli_res["stdout"] or "").splitlines():
                    if '"extension_error"' in raw_ln or '"ExtensionError"' in raw_ln:
                        return {
                            "ok": False,
                            "registered_tools": registered_tools,
                            "registered_handlers": registered_handlers,
                            "cli_probed": True,
                            "error": f"pi -e 运行时抛出插件错误：{redact(raw_ln[:300])}",
                        }

            return {
                "ok": True,
                "registered_tools": registered_tools,
                "registered_handlers": registered_handlers,
                "cli_probed": cli_probed,
                "error": "",
            }
        finally:
            shutil.rmtree(smoke_root, ignore_errors=True)

    @classmethod
    def validate(
        cls,
        source_code: str,
        *,
        filename: str = "candidate.ts",
        run_cli_probe: bool = True,
        probe_model_id: str | None = None,
    ) -> dict[str, Any]:
        """按严格顺序执行 ① TS 语法 -> ② 静态安全扫描 -> ③ 真机挂载冒烟；前序任一失败即短路拦截。"""
        g1 = cls.check_ts_syntax(source_code, filename=filename)
        if not g1["ok"]:
            return {
                "passed": False,
                "status": "rejected_syntax",
                "syntax_ok": False,
                "security_ok": False,
                "smoke_ok": False,
                "registered_tools": [],
                "registered_handlers": [],
                "errors": [g1["error"]],
                "gates": {"syntax": g1, "security": {"ok": False, "skipped": True}, "smoke": {"ok": False, "skipped": True}},
            }

        g2 = cls.check_static_security(source_code)
        if not g2["ok"]:
            return {
                "passed": False,
                "status": "rejected_security",
                "syntax_ok": True,
                "security_ok": False,
                "smoke_ok": False,
                "registered_tools": [],
                "registered_handlers": [],
                "errors": [v["message"] for v in g2["violations"]],
                "gates": {"syntax": g1, "security": g2, "smoke": {"ok": False, "skipped": True}},
            }

        g3 = cls.run_pi_mount_smoke(
            source_code,
            filename=filename,
            run_cli_probe=run_cli_probe,
            probe_model_id=probe_model_id,
        )
        if not g3["ok"]:
            return {
                "passed": False,
                "status": "rejected_smoke",
                "syntax_ok": True,
                "security_ok": True,
                "smoke_ok": False,
                "registered_tools": g3.get("registered_tools") or [],
                "registered_handlers": g3.get("registered_handlers") or [],
                "errors": [g3["error"]],
                "gates": {"syntax": g1, "security": g2, "smoke": g3},
            }

        return {
            "passed": True,
            "status": "verified",
            "syntax_ok": True,
            "security_ok": True,
            "smoke_ok": True,
            "registered_tools": g3.get("registered_tools") or [],
            "registered_handlers": g3.get("registered_handlers") or [],
            "errors": [],
            "gates": {"syntax": g1, "security": g2, "smoke": g3},
        }


def sync_builtin_extensions(storage: EvalStorage, *, run_cli_probe: bool = False) -> list[dict[str, Any]]:
    """幂等校验并同步本仓 extensions/*.ts 四大核心原生插件入库（首次校验，若源码未变则直接复用）。"""
    existing = {item["id"]: item for item in storage.list_extension_records()}
    records: list[dict[str, Any]] = []
    for spec in BUILTIN_EXTENSION_SPECS:
        abs_path = PROJECT_ROOT / spec["file_path"]
        if not abs_path.is_file():
            continue
        code = abs_path.read_text(encoding="utf-8")
        prev = existing.get(spec["id"])
        if prev and prev.get("source_code") == code and prev.get("syntax_ok") and prev.get("security_ok") and prev.get("smoke_ok"):
            records.append(prev)
            continue

        report = ExtensionValidator.validate(
            code,
            filename=abs_path.name,
            run_cli_probe=run_cli_probe,
        )
        rec = storage.upsert_extension_record(
            {
                "id": spec["id"],
                "name": spec["name"],
                "file_path": spec["file_path"],
                "level": "level1_builtin",
                "title": spec["title"],
                "target_failure": spec["target_failure"],
                "description": spec["description"],
                "source_code": code,
                "default_params": spec["default_params"],
                "syntax_ok": report["syntax_ok"],
                "security_ok": report["security_ok"],
                "smoke_ok": report["smoke_ok"],
                "registered_tools": report["registered_tools"],
                "registered_handlers": report["registered_handlers"],
                "validation_errors": report["errors"],
                "validation_report": report["gates"],
                "status": report["status"],
                "created_by": "builtin",
            }
        )
        records.append(rec)
    return records


def diff_extension_records(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    diff_text = "\n".join(
        difflib.unified_diff(
            (left.get("source_code") or "").splitlines(),
            (right.get("source_code") or "").splitlines(),
            fromfile=left.get("file_path") or left["name"],
            tofile=right.get("file_path") or right["name"],
            lineterm="",
        )
    )
    return {
        "left_id": left["id"],
        "right_id": right["id"],
        "left_name": left["name"],
        "right_name": right["name"],
        "unified_diff": diff_text,
    }


# ==================== 3. Dev → Holdout 双阶段晋级/回滚门禁判定 ====================
def evaluate_dev_gate(
    *,
    incumbent_metrics: dict[str, Any],
    candidate_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Stage-1 Dev 门禁判定：
    1. PASS_TO_PASS 老测试误伤数不得新增（必须 == 0 或 <= incumbent）；
    2. pass@1 净提升，或者 pass@1 持平且单题解决 Token (tokens_per_solved) 下降 >= 15%。
    """
    inc_p1 = float(incumbent_metrics.get("pass_at_1") or 0.0)
    cand_p1 = float(candidate_metrics.get("pass_at_1") or 0.0)
    inc_res = int(incumbent_metrics.get("resolved_trials") or 0)
    cand_res = int(candidate_metrics.get("resolved_trials") or 0)
    tot = int(candidate_metrics.get("total_tasks") or 0)
    inc_tps = incumbent_metrics.get("tokens_per_solved")
    cand_tps = candidate_metrics.get("tokens_per_solved")
    inc_p2p = int(incumbent_metrics.get("p2p_failed_tests") or 0)
    cand_p2p = int(candidate_metrics.get("p2p_failed_tests") or 0)

    if cand_p2p > inc_p2p or cand_p2p > 0:
        return {
            "passed": False,
            "reason": f"Dev 门禁拦截回滚：新增 {cand_p2p} 项存量 PASS_TO_PASS 老测试误伤",
        }

    if cand_p1 > inc_p1 + 1e-6:
        cost_note = ""
        if inc_tps and cand_tps:
            pct = ((float(cand_tps) - float(inc_tps)) / float(inc_tps)) * 100.0
            cost_note = f"，单题解决 Token {pct:+.1f}%"
        return {
            "passed": True,
            "reason": f"通过 Dev 门禁：解决率净提升 {inc_p1 * 100:.1f}% → {cand_p1 * 100:.1f}% ({inc_res}/{tot} → {cand_res}/{tot}){cost_note}",
        }

    if abs(cand_p1 - inc_p1) <= 1e-6 and inc_tps and cand_tps:
        drop_ratio = (float(inc_tps) - float(cand_tps)) / float(inc_tps)
        if drop_ratio >= 0.15:
            return {
                "passed": True,
                "reason": f"通过 Dev 门禁：解决率保持 {cand_p1 * 100:.1f}% ({cand_res}/{tot})，单题解决 Token 下降 {drop_ratio * 100:.1f}% (≥15%)",
            }
        pct_change = -drop_ratio * 100.0
        return {
            "passed": False,
            "reason": f"Dev 门禁拦截回滚：解决率持平 ({cand_res}/{tot}={cand_p1 * 100:.1f}%)，但单题解决 Token 变化 {pct_change:+.1f}%（未达 ≥15% 降本门槛）",
        }

    return {
        "passed": False,
        "reason": f"Dev 门禁拦截回滚：候选解决率 {cand_p1 * 100:.1f}% ({cand_res}/{tot}) 低于当前在位版 {inc_p1 * 100:.1f}% ({inc_res}/{tot})",
    }


def evaluate_holdout_gate(
    *,
    incumbent_holdout: dict[str, Any],
    candidate_holdout: dict[str, Any],
    holdout_label: str = "Hard-Holdout",
) -> dict[str, Any]:
    """Stage-2 隔离留出集盲测门禁：解决率不退化、老测试零误伤、无异常成本暴涨（<= 1.8x）。"""
    inc_p1 = float(incumbent_holdout.get("pass_at_1") or 0.0)
    cand_p1 = float(candidate_holdout.get("pass_at_1") or 0.0)
    inc_res = int(incumbent_holdout.get("resolved_trials") or 0)
    cand_res = int(candidate_holdout.get("resolved_trials") or 0)
    tot = int(candidate_holdout.get("total_tasks") or 0)
    cand_p2p = int(candidate_holdout.get("p2p_failed_tests") or 0)
    inc_tps = incumbent_holdout.get("tokens_per_solved")
    cand_tps = candidate_holdout.get("tokens_per_solved")

    if cand_p2p > 0:
        return {
            "passed": False,
            "reason": f"{holdout_label} 盲测门禁回滚：留出集出现 {cand_p2p} 项 PASS_TO_PASS 老测试误伤",
        }
    if cand_p1 + 1e-6 < inc_p1:
        return {
            "passed": False,
            "reason": f"{holdout_label} 盲测门禁回滚：盲测解决率发生退化 {inc_p1 * 100:.1f}% → {cand_p1 * 100:.1f}% ({inc_res}/{tot} → {cand_res}/{tot})",
        }
    if abs(cand_p1 - inc_p1) <= 1e-6 and inc_tps and cand_tps and float(cand_tps) > float(inc_tps) * 1.8:
        pct = ((float(cand_tps) - float(inc_tps)) / float(inc_tps)) * 100.0
        return {
            "passed": False,
            "reason": f"{holdout_label} 盲测门禁回滚：盲测解决率未变但单题 Token 暴涨 +{pct:.1f}%",
        }
    return {
        "passed": True,
        "reason": f"通过 {holdout_label} 盲测门禁正式晋级：盲测解决率 {inc_p1 * 100:.1f}% → {cand_p1 * 100:.1f}% ({inc_res}/{tot} → {cand_res}/{tot})，老测零误伤",
    }


# ==================== 4. Level 1 & Level 2 候选快照与插件生成器 ====================
def propose_level1_candidate(
    *,
    incumbent_snapshot: dict[str, Any],
    attribution: dict[str, Any],
    next_version: str,
    prior_rollbacks: int = 0,
) -> dict[str, Any]:
    """Level 1 快循环：基于 Dev 主导死因按需挂载/组合四大原生 .ts 插件并调优阈值参数与极简规约。"""
    current_exts = list(incumbent_snapshot.get("pi_extensions") or [])
    current_params = dict(((incumbent_snapshot.get("extra_config") or {}).get("plugin_params")) or {})
    dominant = attribution.get("dominant_categories") or []
    dominant_keys = [d["category"] for d in dominant]

    target_exts = list(current_exts)
    added_reasons: list[str] = []

    def ensure_ext(rel_path: str, note: str) -> None:
        if rel_path not in target_exts:
            target_exts.append(rel_path)
            added_reasons.append(note)

    # 根据实际主导死因精准挂载四大插件（若基线是裸 Pi，一次性或按主导死因挂载）
    if not current_exts:
        ensure_ext("extensions/ast_navigator.ts", "挂载 ast_navigator.ts 提供 AST 符号与大纲定位")
        ensure_ext("extensions/output_loop_guard.ts", "挂载 output_loop_guard.ts 折叠超长输出并熔断重复报错")
        ensure_ext("extensions/repro_verify_gate.ts", "挂载 repro_verify_gate.ts 拦截空补丁与改后未测提前交卷")
        if any(k in {"dirty_context_or_turn_exhaustion", "long_output_or_repeat_loop"} for k in dominant_keys) or len(dominant_keys) >= 2:
            ensure_ext("extensions/context_reset_guard.ts", "挂载 context_reset_guard.ts 自动注入检查点并清理早期高噪输出")
    else:
        for cat in dominant_keys:
            rec_ext = M2_ATTRIBUTION_META.get(cat, {}).get("recommended_plugin", "")
            if rec_ext.startswith("extensions/"):
                ensure_ext(rec_ext, f"针对「{M2_ATTRIBUTION_META[cat]['label']}」补齐 {Path(rec_ext).name}")
        if "extensions/context_reset_guard.ts" not in target_exts:
            ensure_ext("extensions/context_reset_guard.ts", "启用 context_reset_guard.ts 控制长轨迹上下文膨胀")

    # 针对主导死因与历史门禁回滚记录自适应调整阈值参数：
    # 若前序候选曾触发门禁回滚 (prior_rollbacks > 0)，自动切入「零提示词干扰 · 纯原生 .ts 插件温和阈值模式」，
    # 取消探索步数催促、放宽折叠窗口至 150 行，防止模型在多分支复杂题上仓促提前修改。
    gentle_mode = prior_rollbacks > 0
    next_params = json.loads(json.dumps(current_params))
    if "long_output_or_repeat_loop" in dominant_keys or not current_params or gentle_mode:
        next_params["output_loop_guard"] = {
            "max_output_lines": 95 if gentle_mode else (100 if current_exts else 110),
            "max_output_chars": 5600 if gentle_mode else (6000 if current_exts else 6800),
            "head_lines": 20 if gentle_mode else 22,
            "tail_lines": 25 if gentle_mode else 28,
            "max_diag_lines": 25,
            "repeat_failure_limit": 2,
            "no_edit_explore_limit": 999 if gentle_mode else 12,
        }
    if "unverified_edit_or_p2p_regression" in dominant_keys or not current_params:
        next_params["repro_verify_gate"] = {
            "max_gate_interceptions": 1,
            "require_test_after_edit": True,
            "require_non_empty_diff": True,
        }
    if "dirty_context_or_turn_exhaustion" in dominant_keys or "extensions/context_reset_guard.ts" in target_exts:
        next_params["context_reset_guard"] = {
            "dirty_turn_threshold": 16 if gentle_mode else 14,
            "dirty_error_threshold": 3,
            "keep_recent_messages": 12 if gentle_mode else 10,
            "max_checkpoints": 2,
            "prune_old_tool_chars": 3500 if gentle_mode else 2800,
        }
    next_params.setdefault("ast_navigator", {"max_results": 35, "max_files_scanned": 1500})

    if gentle_mode:
        concise_prompt = ""
        added_reasons.append("吸收前序门禁回滚教训：剥离提示词步数催促，启用纯原生 .ts 四插件精准折叠模式 (95行终端折叠/零源码读取截断/16轮脏上下文检查点)")
    else:
        concise_prompt = (
            "Workflow guardrails (enforced by mounted native Pi extensions):\n"
            "1) LOCALIZE FIRST, INSIDE THE REPO ONLY. Use `locate_symbol`, `file_outline`, and `find_callers` to pinpoint exact definitions and line ranges before reading files; read narrow slices with `read(path, offset, limit)`.\n"
            "2) BUDGET EXPLORATION. Do at most ~8 exploration calls, then edit the real definition site with a minimal surgical patch; do not leave the worktree unchanged or write throwaway simulation scripts.\n"
            "3) VERIFY BEFORE DONE. Run the single most relevant existing pytest file (`pytest -q <test_file> -k <keyword>`) to confirm your fix passes and breaks zero existing tests, and check `git diff` is non-empty."
        )
    if current_exts and "patch_boundary_logic_miss" in dominant_keys and not gentle_mode:
        concise_prompt += (
            "\n4. Read the target test module's edge-case assertions around the modified function to ensure None/empty/type-boundary branches are covered."
        )
        added_reasons.append("收紧输出折叠阈值并补充边界分支测试核对短规约")

    targeted_labels = [M2_ATTRIBUTION_META[k]["label"] for k in dominant_keys[:3]] or ["符号与调用链定位迷航"]
    changes = "；".join(added_reasons) if added_reasons else "微调四大原生 .ts 插件折叠/检查点阈值与测试验证规约"

    return {
        "version": next_version,
        "name": f"Pi · TS插件组合 ({next_version})",
        "pi_extensions": target_exts,
        "plugin_params": next_params,
        "system_prompt_append": concise_prompt,
        "targeted_failures": targeted_labels,
        "changes_summary": changes,
        "budget": {"timeout_s": max(240, int((incumbent_snapshot.get("budget") or {}).get("timeout_s") or 240))},
    }


def synthesize_level2_candidate_extension(
    *,
    optimizer_model_id: str,
    attribution: dict[str, Any],
    generation_tag: str,
) -> dict[str, Any]:
    """Level 2 深循环：调用可配置优化器模型基于 Dev 失败摘要自动生成候选 .ts 插件源码。

    安全铁律：仅向优化器传入 Dev 失败摘要（绝不含任何留出集信息，绝不读取 auth.json 明文）。
    """
    GENERATED_EXTENSIONS_DIR.mkdir(parents=True, exist_ok=True)
    dominant = attribution.get("dominant_categories") or []
    sample_evidences = [
        {
            "task_id": ev["task_id"],
            "category": ev["category_label"],
            "reason": ev["reason"],
            "turns": ev["turns"],
            "repeated_commands": ev["repeated_commands"],
            "unverified_edit": ev["unverified_edit"],
        }
        for ev in (attribution.get("evidences") or [])[:5]
    ]

    prompt = f"""You are a TypeScript Extension Architect for the Pi coding agent (`@mariozechner/pi-coding-agent`).
Write ONE concise, self-contained TypeScript extension file to reduce the observed Dev-set failures below.

Observed Dev failure attribution summary (JSON):
{json.dumps({"dominant": dominant[:3], "examples": sample_evidences}, ensure_ascii=False, indent=2)}

Strict Pi Extension API & Safety Contract:
1. Must start with:
   `import type {{ ExtensionAPI }} from "@mariozechner/pi-coding-agent";`
   (and optionally `import {{ Type }} from "typebox";` if registering a tool).
2. Must export a default function: `export default function (pi: ExtensionAPI): void {{ ... }}`.
3. Allowed hooks/APIs ONLY:
   - `pi.registerTool({{ name, label, description, parameters: Type.Object(...), async execute(id, params, signal, onUpdate, ctx) {{ ... }} }})`
   - `pi.on("tool_call", async (event, ctx) => ...)` (can return `{{ block: true, reason: "[AE:cand_guard:block] ..." }}`)
   - `pi.on("tool_result", async (event, ctx) => ...)` (can return `{{ content: [{{ type: "text", text }}], details: {{ ae_plugin: "...", ae_action: "..." }} }}`)
   - `pi.on("turn_end", async (event, ctx) => ...)`
   - `pi.on("agent_before_settle", async (event, ctx) => ...)`
   - `await pi.exec("git" | "python3", [...args], {{ cwd: ctx.cwd, timeout: 6000 }})`
4. HARD SECURITY BANS (violating any single rule causes automatic rejection):
   - NEVER use `fetch`, `http`, `https`, `net`, `tls`, `WebSocket`, `curl`, `wget`, or any URL (`http://` / `https://`).
   - NEVER access `auth.json`, `models.json`, `.data`, `test_patch`, `gold_patch`, `verifier.py`, or any `process.env` variable except `process.env.AE_PLUGIN_CONFIG_JSON`.
   - NEVER run `rm -rf`, `sudo`, or `git push`.
   - Do NOT register tool names that collide with `read`, `bash`, `edit`, `write`, `locate_symbol`, `find_callers`, `file_outline`.
5. Keep your internal reasoning very brief (under 8 sentences), keep the TypeScript code compact (under 70 lines), and output ONLY the raw TypeScript source code inside a single ```typescript ... ``` fenced block with clear Chinese comments explaining what it intercepts or assists.
"""

    scratch_dir = Path(os.path.realpath(tempfile.mkdtemp(prefix="ae2-l2-synth-")))
    try:
        cmd = [
            DEFAULT_PI_BIN,
            "--print",
            "--mode",
            "text",
            "--no-session",
            "--no-context-files",
            "--no-skills",
            "--no-prompt-templates",
            "--no-mcp",
            "--no-extensions",
            "--no-tools",
            "--thinking",
            "low",
            "--model",
            optimizer_model_id,
            "--",
            prompt,
        ]
        env = {
            "HOME": str(Path.home()),
            "PATH": os.pathsep.join([str(Path.home() / ".local" / "bin"), "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"]),
            "TMPDIR": str(scratch_dir),
            "LANG": "en_US.UTF-8",
            "PI_CODING_AGENT_DIR": str(PI_AGENT_DIR),
        }
        proc = subprocess.run(
            cmd,
            cwd=scratch_dir,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=90,
            check=False,
        )
        raw_out = (proc.stdout or "").strip()
        if proc.returncode != 0 or not raw_out:
            raise RuntimeError(f"优化器模型调用失败 (code={proc.returncode}): {redact((proc.stderr or raw_out)[-300:])}")

        fenced = re.search(r"```(?:typescript|ts)?\s*([\s\S]*?)```", raw_out, re.IGNORECASE)
        ts_code = (fenced.group(1) if fenced else raw_out).strip() + "\n"

        safe_slug = re.sub(r"[^a-zA-Z0-9_]+", "_", generation_tag).strip("_").lower()
        filename = f"cand_{safe_slug}.ts"
        rel_path = f"extensions/generated/{filename}"
        abs_path = PROJECT_ROOT / rel_path
        abs_path.write_text(ts_code, encoding="utf-8")

        return {
            "name": f"cand_{safe_slug}",
            "filename": filename,
            "file_path": rel_path,
            "source_code": ts_code,
            "optimizer_model_id": optimizer_model_id,
        }
    finally:
        shutil.rmtree(scratch_dir, ignore_errors=True)


# ==================== 5. 后台异步双级自循环进化协调器 ====================
class EvolutionCoordinator:
    """管理在线自循环进化实验的后台生命周期、双阶段门禁、人工审批续跑与中途取消。"""

    def __init__(self, platform: Any) -> None:
        self.platform = platform
        self.storage: EvalStorage = platform.storage
        self._lock = threading.Lock()
        self._threads: dict[str, threading.Thread] = {}
        self._cancel_events: dict[str, threading.Event] = {}

    def close(self, timeout: float = 5.0) -> None:
        with self._lock:
            evs = list(self._cancel_events.values())
            ths = list(self._threads.values())
        for ev in evs:
            ev.set()
        deadline = time.monotonic() + timeout
        for th in ths:
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            th.join(rem)

    def _run_eval_sync(
        self,
        *,
        name: str,
        suite_id: str,
        split: str,
        snapshot_id: str,
        max_concurrency: int,
        cancel_ev: threading.Event,
    ) -> dict[str, Any]:
        run_detail = self.platform.launch_eval_run(
            {
                "name": name,
                "suite_id": suite_id,
                "split": split,
                "snapshot_ids": [snapshot_id],
                "repetitions_k": 1,
                "max_concurrency": max_concurrency,
            }
        )
        run_id = run_detail["id"]
        while True:
            cur = self.storage.get_eval_run(run_id)
            if cancel_ev.is_set() and cur["status"] in {"queued", "running"}:
                self.platform.cancel_eval_run(run_id)
            if cur["status"] in {"completed", "failed", "canceled"}:
                return self.platform.get_run_detail(run_id)
            time.sleep(0.6)

    @staticmethod
    def _task_outcomes_map(trials: list[dict[str, Any]]) -> dict[str, bool]:
        return {str(t["task_id"]): bool(t.get("resolved")) for t in trials}

    def _refresh_experiment_transition_matrix(self, exp_id: str) -> None:
        """构建从初始基线到当前冠军在位版的五类死因 + 通过状态转移矩阵（覆盖 Dev 与隔离留出集）。"""
        exp = self.storage.get_evolution_experiment(exp_id)
        gens = exp.get("generations") or []
        if not gens:
            return
        base_gen = gens[0]
        inc_gen = next((g for g in gens if g["snapshot_id"] == exp["incumbent_snapshot_id"]), base_gen)
        states = [*FAILURE_CLASSES, "resolved"]

        def _matrix_for_runs(from_run_id: str | None, to_run_id: str | None) -> dict[str, dict[str, int]]:
            mat: dict[str, dict[str, int]] = {s: {t: 0 for t in states} for s in states}
            if not from_run_id or not to_run_id:
                return mat
            from_trials = self.storage.list_trials(eval_run_id=from_run_id, limit=500)
            to_trials = self.storage.list_trials(eval_run_id=to_run_id, limit=500)
            from_map = {
                str(t["task_id"]): ("resolved" if t.get("resolved") else str(t.get("failure_class") or "empty_or_invalid_patch"))
                for t in from_trials
            }
            to_map = {
                str(t["task_id"]): ("resolved" if t.get("resolved") else str(t.get("failure_class") or "empty_or_invalid_patch"))
                for t in to_trials
            }
            for tid, s_from in from_map.items():
                s_to = to_map.get(tid)
                if s_from in mat and s_to in mat[s_from]:
                    mat[s_from][s_to] += 1
            return mat

        tm = {
            "from_version": base_gen["version_label"],
            "to_version": inc_gen["version_label"],
            "dev": _matrix_for_runs(base_gen.get("dev_eval_run_id"), inc_gen.get("dev_eval_run_id")),
            "holdout": _matrix_for_runs(base_gen.get("holdout_eval_run_id"), inc_gen.get("holdout_eval_run_id")),
        }
        self.storage.update("evolution_experiments", exp_id, {"transition_matrix_json": tm})

    @classmethod
    def _compute_flipped_tasks(
        cls,
        before_trials: list[dict[str, Any]],
        after_trials: list[dict[str, Any]],
    ) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        b_by_task = {str(t["task_id"]): t for t in before_trials}
        a_by_task = {str(t["task_id"]): t for t in after_trials}
        improved: list[dict[str, str]] = []
        regressed: list[dict[str, str]] = []
        for task_id, a_t in sorted(a_by_task.items()):
            b_t = b_by_task.get(task_id)
            if not b_t:
                continue
            b_ok = bool(b_t.get("resolved"))
            a_ok = bool(a_t.get("resolved"))
            if (not b_ok) and a_ok:
                improved.append(
                    {
                        "task_id": task_id,
                        "split": str(a_t.get("split") or "dev"),
                        "left_trial_id": b_t["id"],
                        "right_trial_id": a_t["id"],
                    }
                )
            elif b_ok and (not a_ok):
                regressed.append(
                    {
                        "task_id": task_id,
                        "split": str(a_t.get("split") or "dev"),
                        "left_trial_id": b_t["id"],
                        "right_trial_id": a_t["id"],
                    }
                )
        return improved, regressed

    def start_experiment(self, payload: dict[str, Any]) -> dict[str, Any]:
        sync_builtin_extensions(self.storage, run_cli_probe=False)
        suite_id = str(payload.get("suite_id") or "swebench-lite").strip()
        model_id = str(payload.get("model_id") or "openai-compatible/deepseek-v3").strip()
        evolution_level = str(payload.get("evolution_level") or "level1").strip().lower()
        if evolution_level not in {"level1", "level2"}:
            raise EvalError("invalid_level", "evolution_level 必须是 level1 或 level2")
        control_mode = str(payload.get("control_mode") or "auto").strip().lower()
        if control_mode not in {"auto", "human_review"}:
            raise EvalError("invalid_control_mode", "control_mode 必须是 auto 或 human_review")
        holdout_split = str(payload.get("holdout_split") or "hard_holdout").strip().lower()
        if holdout_split not in {"holdout", "hard_holdout"}:
            raise EvalError("invalid_holdout_split", "holdout_split 必须是 holdout 或 hard_holdout")

        optimizer_model_id = str(payload.get("optimizer_model_id") or model_id).strip()
        max_iterations = max(1, min(int(payload.get("max_iterations") or 2), 8))
        token_budget = max(0, int(payload.get("token_budget") or 0))
        max_concurrency = max(1, min(int(payload.get("max_concurrency") or 2), 4))

        dev_tasks = self.storage.list_tasks_public(suite_id=suite_id, split="dev", limit=200)
        hold_tasks = self.storage.list_tasks_public(suite_id=suite_id, split=holdout_split, limit=200)
        if not dev_tasks:
            raise EvalError("empty_dev", f"题库 {suite_id} 下没有 Dev 开发集题目")
        if not hold_tasks:
            raise EvalError("empty_holdout", f"题库 {suite_id} 下没有 {holdout_split} 留出集题目")

        # 解析或创建裸 Pi 起始快照
        base_snap_id = str(payload.get("base_snapshot_id") or "").strip()
        if base_snap_id:
            base_snap = self.storage.get_snapshot(base_snap_id)
        else:
            base_snap = self.platform.create_or_reuse_snapshot(
                {
                    "engine_type": "pi",
                    "version": "pi_ts_v0",
                    "name": f"Pi · 裸引擎无插件基线 ({model_id.split('/')[-1]})",
                    "model_id": model_id,
                    "pi_extensions": [],
                    "aux_tools": [],
                    "system_prompt_append": "",
                    "pre_submit_check": {"enabled": False, "max_retries": 0, "checks": []},
                    "budget": {"timeout_s": 240},
                }
            )

        exp_id = str(payload.get("id") or new_id("evo"))
        exp_name = str(
            payload.get("name")
            or f"Pi 原生 .ts 插件自循环进化 ({'L1+L2' if evolution_level == 'level2' else 'L1'} · {holdout_split})"
        ).strip()

        self.storage.upsert_evolution_experiment(
            {
                "id": exp_id,
                "name": exp_name,
                "suite_id": suite_id,
                "engine_type": "pi",
                "frozen_model_id": model_id,
                "baseline_snapshot_id": base_snap["id"],
                "incumbent_snapshot_id": base_snap["id"],
                "dev_task_count": len(dev_tasks),
                "holdout_task_count": len(hold_tasks),
                "status": "running",
                "evolution_level": evolution_level,
                "control_mode": control_mode,
                "holdout_split": holdout_split,
                "optimizer_model_id": optimizer_model_id,
                "max_iterations": max_iterations,
                "current_iteration": 0,
                "token_budget": token_budget,
                "tokens_used": 0,
                "progress_message": "正在准备基线 Dev / 留出集评测...",
                "gate_policy": {
                    "stage_1_dev_gate": "Dev pass@1 净提升，或 pass@1 持平且单题解决 Token 下降 ≥15%，且 PASS_TO_PASS 零新增误伤",
                    "stage_2_holdout_gate": f"隔离留出集 ({holdout_split}, {len(hold_tasks)} 题) 盲测解决率不退化且零老测误伤",
                    "extension_triple_gate": "① TS 语法解析通过 → ② 静态安全扫描通过 → ③ sandbox-exec 真机 pi -e 挂载冒烟通过",
                },
            }
        )

        cancel_ev = threading.Event()
        th = threading.Thread(
            target=self._evolution_worker,
            args=(exp_id, max_concurrency, cancel_ev),
            name=f"evo-{exp_id}",
            daemon=True,
        )
        with self._lock:
            self._cancel_events[exp_id] = cancel_ev
            self._threads[exp_id] = th
        th.start()
        return self.storage.get_evolution_experiment(exp_id)

    def _find_reusable_completed_run(self, suite_id: str, split: str, snapshot_id: str, expected_count: int) -> dict[str, Any] | None:
        runs = self.storage.list_eval_runs(suite_id=suite_id)
        for r in runs:
            if (
                r["status"] == "completed"
                and r["split_filter"] == split
                and r.get("snapshot_ids") == [snapshot_id]
                and int(r.get("progress_completed") or 0) == expected_count
            ):
                return self.platform.get_run_detail(r["id"])
        return None

    def _evolution_worker(
        self,
        exp_id: str,
        max_concurrency: int,
        cancel_ev: threading.Event,
        *,
        start_iter: int = 1,
    ) -> None:
        try:
            exp = self.storage.get_evolution_experiment(exp_id)
            suite_id = exp["suite_id"]
            holdout_split = exp["holdout_split"] or "hard_holdout"
            hold_label = "Hard-Holdout" if holdout_split == "hard_holdout" else "Holdout"
            dev_count = int(exp["dev_task_count"] or 8)
            hold_count = int(exp["holdout_task_count"] or 12)
            tokens_used = int(exp.get("tokens_used") or 0)

            # 0. 确保第 0 代基线已经落盘（若已有同快照完整实跑批次则无损复用，绝不造假）
            gens = {g["version_label"]: g for g in (exp.get("generations") or [])}
            base_snap = self.storage.get_snapshot(exp["baseline_snapshot_id"])
            base_ver = base_snap["version"]

            if base_ver not in gens:
                self.storage.update("evolution_experiments", exp_id, {"progress_message": f"正在执行基线 {base_ver} Dev 集实测..."})
                base_dev_run = self._find_reusable_completed_run(suite_id, "dev", base_snap["id"], dev_count)
                if base_dev_run is None:
                    base_dev_run = self._run_eval_sync(
                        name=f"{exp['name']} · {base_ver} Dev 基线",
                        suite_id=suite_id,
                        split="dev",
                        snapshot_id=base_snap["id"],
                        max_concurrency=max_concurrency,
                        cancel_ev=cancel_ev,
                    )
                if cancel_ev.is_set():
                    self.storage.update("evolution_experiments", exp_id, {"status": "canceled", "progress_message": "实验已手动停止"})
                    return

                self.storage.update("evolution_experiments", exp_id, {"progress_message": f"正在执行基线 {base_ver} {hold_label} 盲测..."})
                base_hold_run = self._find_reusable_completed_run(suite_id, holdout_split, base_snap["id"], hold_count)
                if base_hold_run is None:
                    base_hold_run = self._run_eval_sync(
                        name=f"{exp['name']} · {base_ver} {hold_label} 盲测",
                        suite_id=suite_id,
                        split=holdout_split,
                        snapshot_id=base_snap["id"],
                        max_concurrency=max_concurrency,
                        cancel_ev=cancel_ev,
                    )

                dev_m = (base_dev_run.get("summary_metrics") or {}).get("overall") or {}
                hold_m = (base_hold_run.get("summary_metrics") or {}).get("overall") or {}
                tokens_used += int(dev_m.get("tokens_total") or 0) + int(hold_m.get("tokens_total") or 0)
                base_attr = FailureAttributor.attribute_trials(self.storage, base_dev_run["trials"])

                self.storage.upsert_snapshot_generation(
                    {
                        "id": f"{exp_id}::{base_ver}",
                        "experiment_id": exp_id,
                        "generation_order": 0,
                        "version_label": base_ver,
                        "snapshot_id": base_snap["id"],
                        "parent_version_label": None,
                        "dev_eval_run_id": base_dev_run["id"],
                        "holdout_eval_run_id": base_hold_run["id"],
                        "status": "baseline",
                        "evolution_level": "baseline",
                        "targeted_failures": [],
                        "dev_resolved": int(dev_m.get("resolved_trials") or 0),
                        "dev_total": int(dev_m.get("total_tasks") or dev_count),
                        "dev_pass_rate": float(dev_m.get("pass_at_1") or 0.0),
                        "dev_tokens_total": int(dev_m.get("tokens_total") or 0),
                        "dev_tokens_per_solved": dev_m.get("tokens_per_solved"),
                        "dev_avg_turns": float(dev_m.get("avg_turns") or 0.0),
                        "dev_avg_duration_s": float(dev_m.get("avg_duration_s") or 0.0),
                        "dev_p2p_regressions": int(dev_m.get("p2p_failed_tests") or 0),
                        "dev_failure_counts": dev_m.get("failure_counts") or {},
                        "holdout_resolved": int(hold_m.get("resolved_trials") or 0),
                        "holdout_total": int(hold_m.get("total_tasks") or hold_count),
                        "holdout_pass_rate": float(hold_m.get("pass_at_1") or 0.0),
                        "holdout_tokens_total": int(hold_m.get("tokens_total") or 0),
                        "holdout_tokens_per_solved": hold_m.get("tokens_per_solved"),
                        "holdout_failure_counts": hold_m.get("failure_counts") or {},
                        "decision_reason": f"初始基线（{'无扩展裸 Pi' if not (base_snap.get('pi_extensions')) else '起始快照'}）：Dev {dev_m.get('resolved_trials', 0)}/{dev_count}，{hold_label} {hold_m.get('resolved_trials', 0)}/{hold_count}",
                        "changes_summary": base_snap.get("changes_summary") or "裸 Pi 基线 (--no-extensions)",
                        "config_diff": compute_snapshot_diff(None, base_snap),
                        "attribution": base_attr,
                        "plugin_triggers": {"dev": dev_m.get("plugin_triggers") or {}, "holdout": hold_m.get("plugin_triggers") or {}},
                    }
                )
                self.storage.update("evolution_experiments", exp_id, {"tokens_used": tokens_used})

            # 迭代执行自循环进化
            max_iters = int(exp.get("max_iterations") or 2)
            for iter_idx in range(start_iter, max_iters + 1):
                exp = self.storage.get_evolution_experiment(exp_id)
                if cancel_ev.is_set() or exp.get("cancel_requested"):
                    self.storage.update("evolution_experiments", exp_id, {"status": "canceled", "progress_message": "实验已停止"})
                    return
                budget_limit = int(exp.get("token_budget") or 0)
                if budget_limit > 0 and int(exp.get("tokens_used") or 0) >= budget_limit:
                    self.storage.update(
                        "evolution_experiments",
                        exp_id,
                        {"status": "completed", "progress_message": f"达到预设 Token 预算上限 ({budget_limit:,})，安全收束"},
                    )
                    return

                incumbent_snap = self.storage.get_snapshot(exp["incumbent_snapshot_id"])
                inc_gen = next(
                    (g for g in exp["generations"] if g["snapshot_id"] == incumbent_snap["id"]),
                    exp["generations"][0],
                )
                inc_dev_run = self.platform.get_run_detail(inc_gen["dev_eval_run_id"])
                inc_dev_metrics = (inc_dev_run.get("summary_metrics") or {}).get("overall") or {}
                inc_hold_run = self.platform.get_run_detail(inc_gen["holdout_eval_run_id"]) if inc_gen.get("holdout_eval_run_id") else None
                inc_hold_metrics = ((inc_hold_run or {}).get("summary_metrics") or {}).get("overall") or {}

                # Step A: Dev-only 死因归因
                self.storage.update(
                    "evolution_experiments",
                    exp_id,
                    {
                        "current_iteration": iter_idx,
                        "progress_message": f"第 {iter_idx}/{max_iters} 轮：正在分析在位版 {incumbent_snap['version']} 的 Dev 失败轨迹...",
                    },
                )
                attribution = FailureAttributor.attribute_trials(self.storage, inc_dev_run["trials"])

                # Step B: 确定本轮使用 Level 1 还是 Level 2 生成候选
                prior_rollbacks = sum(1 for g in exp["generations"] if str(g.get("status") or "").startswith("rejected"))
                has_l2_attempt = any(g.get("evolution_level") == "level2" for g in exp["generations"])
                use_level2 = exp["evolution_level"] == "level2" and (not has_l2_attempt) and iter_idx >= 2
                next_ver = f"pi_ts_v{iter_idx}" if base_ver.startswith("pi_ts_") else f"{base_ver}_g{iter_idx}"
                existing_vers = {g["version_label"] for g in exp["generations"]}
                while next_ver in existing_vers:
                    next_ver += "x"

                validation_summary: dict[str, Any] = {}
                if not use_level2:
                    self.storage.update(
                        "evolution_experiments",
                        exp_id,
                        {"progress_message": f"第 {iter_idx}/{max_iters} 轮 (Level 1)：正在组合内置原生 .ts 插件与阈值参数..."},
                    )
                    proposal = propose_level1_candidate(
                        incumbent_snapshot=incumbent_snap,
                        attribution=attribution,
                        next_version=next_ver,
                        prior_rollbacks=prior_rollbacks,
                    )
                    # 对所挂载的全部内置 .ts 插件记录三重门禁通过状态
                    ext_checks = []
                    for rel_ext in proposal["pi_extensions"]:
                        code = (PROJECT_ROOT / rel_ext).read_text(encoding="utf-8")
                        v_rep = ExtensionValidator.validate(code, filename=Path(rel_ext).name, run_cli_probe=False)
                        ext_checks.append({"file_path": rel_ext, **v_rep})
                    validation_summary = {"level": "level1", "passed": all(c["passed"] for c in ext_checks), "checks": ext_checks}
                else:
                    self.storage.update(
                        "evolution_experiments",
                        exp_id,
                        {"progress_message": f"第 {iter_idx}/{max_iters} 轮 (Level 2)：正在调用 {exp['optimizer_model_id']} 生成新候选 .ts 插件并执行三重门禁..."},
                    )
                    synth = synthesize_level2_candidate_extension(
                        optimizer_model_id=exp["optimizer_model_id"] or exp["frozen_model_id"],
                        attribution=attribution,
                        generation_tag=f"{exp_id[-6:]}_{next_ver}",
                    )
                    val_report = ExtensionValidator.validate(
                        synth["source_code"],
                        filename=synth["filename"],
                        run_cli_probe=True,
                        probe_model_id=exp["frozen_model_id"],
                    )
                    dom_label = (
                        attribution["dominant_categories"][0]["label"]
                        if attribution.get("dominant_categories")
                        else "补丁边界逻辑偏差"
                    )
                    ext_rec = self.storage.upsert_extension_record(
                        {
                            "id": f"ext-gen-{synth['name']}",
                            "name": synth["name"],
                            "file_path": synth["file_path"],
                            "level": "level2_generated",
                            "title": f"Level 2 自动生成插件 ({next_ver})",
                            "target_failure": dom_label,
                            "description": f"由 {synth['optimizer_model_id']} 基于 Dev 失败归因自动合成的候选插件。",
                            "source_code": synth["source_code"],
                            "default_params": {},
                            "syntax_ok": val_report["syntax_ok"],
                            "security_ok": val_report["security_ok"],
                            "smoke_ok": val_report["smoke_ok"],
                            "registered_tools": val_report["registered_tools"],
                            "registered_handlers": val_report["registered_handlers"],
                            "validation_errors": val_report["errors"],
                            "validation_report": val_report["gates"],
                            "status": val_report["status"],
                            "created_by": synth["optimizer_model_id"],
                        }
                    )
                    validation_summary = {
                        "level": "level2",
                        "extension_id": ext_rec["id"],
                        "file_path": synth["file_path"],
                        **val_report,
                    }

                    if not val_report["passed"]:
                        # 三重门禁未通过：立即标红拒收，绝不放行到 Dev 评测集！
                        rej_snap = self.storage.upsert_snapshot(
                            {
                                "id": new_id("snap"),
                                "target_id": "target-pi",
                                "engine_type": "pi",
                                "name": f"Pi · L2候选拒收 ({next_ver})",
                                "version": next_ver,
                                "parent_snapshot_id": incumbent_snap["id"],
                                "model_id": exp["frozen_model_id"],
                                "pi_extensions": [*(incumbent_snap.get("pi_extensions") or []), synth["file_path"]],
                                "system_prompt_append": incumbent_snap.get("system_prompt_append") or "",
                                "budget": incumbent_snap.get("budget") or {"timeout_s": 240},
                                "extra_config": incumbent_snap.get("extra_config") or {},
                                "targeted_failures": [dom_label],
                                "changes_summary": f"Level 2 生成候选插件 {synth['file_path']}（被三重门禁拦截）",
                                "status": "rejected_validation",
                                "created_by": "level2_synthesizer",
                            }
                        )
                        self.storage.upsert_snapshot_generation(
                            {
                                "id": f"{exp_id}::{next_ver}",
                                "experiment_id": exp_id,
                                "generation_order": len(exp["generations"]),
                                "version_label": next_ver,
                                "snapshot_id": rej_snap["id"],
                                "parent_version_label": incumbent_snap["version"],
                                "status": "rejected_validation",
                                "evolution_level": "level2",
                                "targeted_failures": [dom_label],
                                "decision_reason": f"三重插件安全/冒烟门禁拒收（未进入评测跑分）：{'；'.join(val_report['errors'])}",
                                "changes_summary": rej_snap["changes_summary"],
                                "config_diff": compute_snapshot_diff(incumbent_snap, rej_snap),
                                "attribution": attribution,
                                "validation": validation_summary,
                            }
                        )
                        continue

                    proposal = {
                        "version": next_ver,
                        "name": f"Pi · L2新插件候选 ({next_ver})",
                        "pi_extensions": [*(incumbent_snap.get("pi_extensions") or []), synth["file_path"]],
                        "plugin_params": ((incumbent_snap.get("extra_config") or {}).get("plugin_params")) or {},
                        "system_prompt_append": incumbent_snap.get("system_prompt_append") or "",
                        "targeted_failures": [dom_label],
                        "changes_summary": f"Level 2 新增并通过三重门禁校验候选插件 {synth['file_path']}（工具: {val_report['registered_tools']}，钩子: {val_report['registered_handlers']}）",
                        "budget": incumbent_snap.get("budget") or {"timeout_s": 240},
                    }

                cand_snap = self.storage.upsert_snapshot(
                    {
                        "id": new_id("snap"),
                        "target_id": "target-pi",
                        "engine_type": "pi",
                        "name": proposal["name"],
                        "version": proposal["version"],
                        "parent_snapshot_id": incumbent_snap["id"],
                        "model_id": exp["frozen_model_id"],
                        "pi_extensions": proposal["pi_extensions"],
                        "aux_tools": [],
                        "system_prompt_append": proposal["system_prompt_append"],
                        "pre_submit_check": {"enabled": False, "max_retries": 0, "checks": []},
                        "budget": proposal["budget"],
                        "extra_config": {"plugin_params": proposal["plugin_params"]},
                        "targeted_failures": proposal["targeted_failures"],
                        "changes_summary": proposal["changes_summary"],
                        "status": "candidate",
                        "created_by": "level2_synthesizer" if use_level2 else "level1_evolver",
                    }
                )

                # Step C: 跑 Stage-1 Dev 评测
                self.storage.update(
                    "evolution_experiments",
                    exp_id,
                    {"progress_message": f"第 {iter_idx}/{max_iters} 轮：正在运行候选快照 {next_ver} Dev 集 ({dev_count} 题)..."},
                )
                cand_dev_run = self._run_eval_sync(
                    name=f"{exp['name']} · {next_ver} Dev 验证",
                    suite_id=suite_id,
                    split="dev",
                    snapshot_id=cand_snap["id"],
                    max_concurrency=max_concurrency,
                    cancel_ev=cancel_ev,
                )
                cand_dev_m = (cand_dev_run.get("summary_metrics") or {}).get("overall") or {}
                tokens_used = int(self.storage.get_evolution_experiment(exp_id).get("tokens_used") or 0) + int(
                    cand_dev_m.get("tokens_total") or 0
                )
                self.storage.update("evolution_experiments", exp_id, {"tokens_used": tokens_used})

                dev_improved, dev_regressed = self._compute_flipped_tasks(inc_dev_run["trials"], cand_dev_run["trials"])
                dev_gate = evaluate_dev_gate(incumbent_metrics=inc_dev_metrics, candidate_metrics=cand_dev_m)

                # 若为人工审阅模式，暂停在 awaiting_review 等待网页端点击批准/驳回
                if exp["control_mode"] == "human_review":
                    self.storage.upsert_snapshot_generation(
                        {
                            "id": f"{exp_id}::{next_ver}",
                            "experiment_id": exp_id,
                            "generation_order": len(self.storage.get_evolution_experiment(exp_id)["generations"]),
                            "version_label": next_ver,
                            "snapshot_id": cand_snap["id"],
                            "parent_version_label": incumbent_snap["version"],
                            "dev_eval_run_id": cand_dev_run["id"],
                            "holdout_eval_run_id": None,
                            "status": "awaiting_review",
                            "evolution_level": "level2" if use_level2 else "level1",
                            "targeted_failures": proposal["targeted_failures"],
                            "dev_resolved": int(cand_dev_m.get("resolved_trials") or 0),
                            "dev_total": int(cand_dev_m.get("total_tasks") or dev_count),
                            "dev_pass_rate": float(cand_dev_m.get("pass_at_1") or 0.0),
                            "dev_tokens_total": int(cand_dev_m.get("tokens_total") or 0),
                            "dev_tokens_per_solved": cand_dev_m.get("tokens_per_solved"),
                            "dev_avg_turns": float(cand_dev_m.get("avg_turns") or 0.0),
                            "dev_avg_duration_s": float(cand_dev_m.get("avg_duration_s") or 0.0),
                            "dev_p2p_regressions": int(cand_dev_m.get("p2p_failed_tests") or 0),
                            "dev_failure_counts": cand_dev_m.get("failure_counts") or {},
                            "decision_reason": f"待人工审阅（系统门禁建议：{dev_gate['reason']}）",
                            "changes_summary": proposal["changes_summary"],
                            "config_diff": compute_snapshot_diff(incumbent_snap, cand_snap),
                            "attribution": attribution,
                            "validation": validation_summary,
                            "plugin_triggers": {"dev": cand_dev_m.get("plugin_triggers") or {}},
                            "improved_tasks": dev_improved,
                            "regressed_tasks": dev_regressed,
                        }
                    )
                    self.storage.update(
                        "evolution_experiments",
                        exp_id,
                        {
                            "status": "awaiting_review",
                            "progress_message": f"候选版本 {next_ver} 已完成 Dev 验证，等待人工审阅批准或驳回",
                        },
                    )
                    return

                if not dev_gate["passed"]:
                    self.storage.update("harness_snapshots", cand_snap["id"], {"status": "rejected_dev"})
                    self.storage.upsert_snapshot_generation(
                        {
                            "id": f"{exp_id}::{next_ver}",
                            "experiment_id": exp_id,
                            "generation_order": len(self.storage.get_evolution_experiment(exp_id)["generations"]),
                            "version_label": next_ver,
                            "snapshot_id": cand_snap["id"],
                            "parent_version_label": incumbent_snap["version"],
                            "dev_eval_run_id": cand_dev_run["id"],
                            "holdout_eval_run_id": None,
                            "status": "rejected_dev",
                            "evolution_level": "level2" if use_level2 else "level1",
                            "targeted_failures": proposal["targeted_failures"],
                            "dev_resolved": int(cand_dev_m.get("resolved_trials") or 0),
                            "dev_total": int(cand_dev_m.get("total_tasks") or dev_count),
                            "dev_pass_rate": float(cand_dev_m.get("pass_at_1") or 0.0),
                            "dev_tokens_total": int(cand_dev_m.get("tokens_total") or 0),
                            "dev_tokens_per_solved": cand_dev_m.get("tokens_per_solved"),
                            "dev_avg_turns": float(cand_dev_m.get("avg_turns") or 0.0),
                            "dev_avg_duration_s": float(cand_dev_m.get("avg_duration_s") or 0.0),
                            "dev_p2p_regressions": int(cand_dev_m.get("p2p_failed_tests") or 0),
                            "dev_failure_counts": cand_dev_m.get("failure_counts") or {},
                            "decision_reason": dev_gate["reason"],
                            "changes_summary": proposal["changes_summary"],
                            "config_diff": compute_snapshot_diff(incumbent_snap, cand_snap),
                            "attribution": attribution,
                            "validation": validation_summary,
                            "plugin_triggers": {"dev": cand_dev_m.get("plugin_triggers") or {}},
                            "improved_tasks": dev_improved,
                            "regressed_tasks": dev_regressed,
                        }
                    )
                    continue

                # Step D: Stage-1 Dev 通过 -> 自动进入隔离留出集盲测
                self.storage.update(
                    "evolution_experiments",
                    exp_id,
                    {"progress_message": f"第 {iter_idx}/{max_iters} 轮：{next_ver} 通过 Dev 门禁，正在运行 {hold_label} ({hold_count} 题) 隔离盲测..."},
                )
                cand_hold_run = self._run_eval_sync(
                    name=f"{exp['name']} · {next_ver} {hold_label} 盲测",
                    suite_id=suite_id,
                    split=holdout_split,
                    snapshot_id=cand_snap["id"],
                    max_concurrency=max_concurrency,
                    cancel_ev=cancel_ev,
                )
                cand_hold_m = (cand_hold_run.get("summary_metrics") or {}).get("overall") or {}
                tokens_used = int(self.storage.get_evolution_experiment(exp_id).get("tokens_used") or 0) + int(
                    cand_hold_m.get("tokens_total") or 0
                )
                self.storage.update("evolution_experiments", exp_id, {"tokens_used": tokens_used})

                hold_improved: list[dict[str, str]] = []
                hold_regressed: list[dict[str, str]] = []
                if inc_hold_run:
                    hold_improved, hold_regressed = self._compute_flipped_tasks(
                        inc_hold_run["trials"], cand_hold_run["trials"]
                    )

                hold_gate = evaluate_holdout_gate(
                    incumbent_holdout=inc_hold_metrics,
                    candidate_holdout=cand_hold_m,
                    holdout_label=hold_label,
                )
                final_gen_status = "promoted" if hold_gate["passed"] else "rejected_holdout"
                self.storage.update("harness_snapshots", cand_snap["id"], {"status": final_gen_status})

                self.storage.upsert_snapshot_generation(
                    {
                        "id": f"{exp_id}::{next_ver}",
                        "experiment_id": exp_id,
                        "generation_order": len(self.storage.get_evolution_experiment(exp_id)["generations"]),
                        "version_label": next_ver,
                        "snapshot_id": cand_snap["id"],
                        "parent_version_label": incumbent_snap["version"],
                        "dev_eval_run_id": cand_dev_run["id"],
                        "holdout_eval_run_id": cand_hold_run["id"],
                        "status": final_gen_status,
                        "evolution_level": "level2" if use_level2 else "level1",
                        "targeted_failures": proposal["targeted_failures"],
                        "dev_resolved": int(cand_dev_m.get("resolved_trials") or 0),
                        "dev_total": int(cand_dev_m.get("total_tasks") or dev_count),
                        "dev_pass_rate": float(cand_dev_m.get("pass_at_1") or 0.0),
                        "dev_tokens_total": int(cand_dev_m.get("tokens_total") or 0),
                        "dev_tokens_per_solved": cand_dev_m.get("tokens_per_solved"),
                        "dev_avg_turns": float(cand_dev_m.get("avg_turns") or 0.0),
                        "dev_avg_duration_s": float(cand_dev_m.get("avg_duration_s") or 0.0),
                        "dev_p2p_regressions": int(cand_dev_m.get("p2p_failed_tests") or 0),
                        "dev_failure_counts": cand_dev_m.get("failure_counts") or {},
                        "holdout_resolved": int(cand_hold_m.get("resolved_trials") or 0),
                        "holdout_total": int(cand_hold_m.get("total_tasks") or hold_count),
                        "holdout_pass_rate": float(cand_hold_m.get("pass_at_1") or 0.0),
                        "holdout_tokens_total": int(cand_hold_m.get("tokens_total") or 0),
                        "holdout_tokens_per_solved": cand_hold_m.get("tokens_per_solved"),
                        "holdout_failure_counts": cand_hold_m.get("failure_counts") or {},
                        "decision_reason": f"{dev_gate['reason']}；{hold_gate['reason']}",
                        "changes_summary": proposal["changes_summary"],
                        "config_diff": compute_snapshot_diff(incumbent_snap, cand_snap),
                        "attribution": attribution,
                        "validation": validation_summary,
                        "plugin_triggers": {
                            "dev": cand_dev_m.get("plugin_triggers") or {},
                            "holdout": cand_hold_m.get("plugin_triggers") or {},
                        },
                        "improved_tasks": dev_improved + hold_improved,
                        "regressed_tasks": dev_regressed + hold_regressed,
                    }
                )
                if hold_gate["passed"]:
                    self.storage.update(
                        "evolution_experiments",
                        exp_id,
                        {"incumbent_snapshot_id": cand_snap["id"]},
                    )
                    self._refresh_experiment_transition_matrix(exp_id)

            self._refresh_experiment_transition_matrix(exp_id)
            self.storage.update(
                "evolution_experiments",
                exp_id,
                {"status": "completed", "progress_message": "自循环进化实验已完成"},
            )
        except Exception as exc:
            self.storage.update(
                "evolution_experiments",
                exp_id,
                {"status": "failed", "progress_message": f"进化实验异常中止：{exc}"},
            )
        finally:
            with self._lock:
                self._threads.pop(exp_id, None)
                self._cancel_events.pop(exp_id, None)

    def cancel_experiment(self, exp_id: str) -> dict[str, Any]:
        exp = self.storage.get_evolution_experiment(exp_id)
        with self._lock:
            ev = self._cancel_events.get(exp_id)
        if ev is not None:
            ev.set()
        self.storage.update(
            "evolution_experiments",
            exp_id,
            {
                "cancel_requested": True,
                "status": "canceled" if exp["status"] in {"running", "awaiting_review"} else exp["status"],
                "progress_message": "已收到停止指令",
                "updated_at": utc_now(),
            },
        )
        return self.storage.get_evolution_experiment(exp_id)

    def decide_human_review(
        self,
        *,
        exp_id: str,
        generation_id: str,
        action: str,
        reason: str = "",
        run_holdout: bool = True,
    ) -> dict[str, Any]:
        """人工审阅模式：对 awaiting_review 候选代际执行批准（跑留出集并晋级）或驳回回滚。"""
        exp = self.storage.get_evolution_experiment(exp_id)
        gen = next((g for g in exp["generations"] if g["id"] == generation_id or g["version_label"] == generation_id), None)
        if gen is None:
            raise EvalError("not_found", f"找不到待审代际：{generation_id}", status=404)
        if gen["status"] != "awaiting_review":
            raise EvalError("invalid_state", f"当前代际状态为 {gen['status']}，不在待人工审阅状态", status=409)

        act = action.strip().lower()
        if act not in {"approve", "reject"}:
            raise EvalError("invalid_action", "action 必须是 approve 或 reject")

        note = reason.strip() or ("人工审阅批准晋级" if act == "approve" else "人工审阅驳回回滚")

        if act == "reject":
            self.storage.update("harness_snapshots", gen["snapshot_id"], {"status": "rejected_human"})
            self.storage.update(
                "snapshot_generations",
                gen["id"],
                {"status": "rejected_human", "decision_reason": f"人工驳回回滚：{note}"},
            )
            cur_iter = int(exp.get("current_iteration") or 1)
            max_iters = int(exp.get("max_iterations") or 1)
            if cur_iter < max_iters and not exp.get("cancel_requested"):
                cancel_ev = threading.Event()
                th = threading.Thread(
                    target=self._evolution_worker,
                    args=(exp_id, 2, cancel_ev),
                    kwargs={"start_iter": cur_iter + 1},
                    daemon=True,
                )
                with self._lock:
                    self._cancel_events[exp_id] = cancel_ev
                    self._threads[exp_id] = th
                self.storage.update(
                    "evolution_experiments",
                    exp_id,
                    {"status": "running", "progress_message": f"{gen['version_label']} 已人工驳回回滚，正在进入第 {cur_iter + 1} 轮..."},
                )
                th.start()
            else:
                self._refresh_experiment_transition_matrix(exp_id)
                self.storage.update(
                    "evolution_experiments",
                    exp_id,
                    {"status": "completed", "progress_message": f"{gen['version_label']} 已被人工驳回回滚"},
                )
            return self.storage.get_evolution_experiment(exp_id)

        # 批准分支：可选异步或同步运行隔离留出集后晋级
        if not run_holdout:
            self.storage.update("harness_snapshots", gen["snapshot_id"], {"status": "promoted"})
            self.storage.update(
                "snapshot_generations",
                gen["id"],
                {"status": "promoted", "decision_reason": f"人工批准直接晋级：{note}"},
            )
            self.storage.update(
                "evolution_experiments",
                exp_id,
                {
                    "incumbent_snapshot_id": gen["snapshot_id"],
                    "status": "completed",
                    "progress_message": f"{gen['version_label']} 已人工批准晋级",
                },
            )
            self._refresh_experiment_transition_matrix(exp_id)
            return self.storage.get_evolution_experiment(exp_id)

        cancel_ev = threading.Event()

        def _approve_and_holdout() -> None:
            try:
                holdout_split = exp["holdout_split"] or "hard_holdout"
                hold_label = "Hard-Holdout" if holdout_split == "hard_holdout" else "Holdout"
                self.storage.update(
                    "evolution_experiments",
                    exp_id,
                    {"status": "running", "progress_message": f"人工已批准 {gen['version_label']}，正在运行 {hold_label} 隔离盲测..."},
                )
                hold_run = self._run_eval_sync(
                    name=f"{exp['name']} · {gen['version_label']} {hold_label} 人工批准盲测",
                    suite_id=exp["suite_id"],
                    split=holdout_split,
                    snapshot_id=gen["snapshot_id"],
                    max_concurrency=2,
                    cancel_ev=cancel_ev,
                )
                hold_m = (hold_run.get("summary_metrics") or {}).get("overall") or {}
                inc_gen = next(
                    (g for g in exp["generations"] if g["snapshot_id"] == exp["incumbent_snapshot_id"]),
                    exp["generations"][0],
                )
                inc_hold_run = (
                    self.platform.get_run_detail(inc_gen["holdout_eval_run_id"])
                    if inc_gen.get("holdout_eval_run_id")
                    else None
                )
                inc_hold_m = ((inc_hold_run or {}).get("summary_metrics") or {}).get("overall") or {}
                h_gate = evaluate_holdout_gate(
                    incumbent_holdout=inc_hold_m,
                    candidate_holdout=hold_m,
                    holdout_label=hold_label,
                )
                final_st = "promoted" if h_gate["passed"] else "rejected_holdout"
                self.storage.update("harness_snapshots", gen["snapshot_id"], {"status": final_st})
                cur_triggers = dict(gen.get("plugin_triggers") or {})
                cur_triggers["holdout"] = hold_m.get("plugin_triggers") or {}
                self.storage.update(
                    "snapshot_generations",
                    gen["id"],
                    {
                        "holdout_eval_run_id": hold_run["id"],
                        "holdout_resolved": int(hold_m.get("resolved_trials") or 0),
                        "holdout_total": int(hold_m.get("total_tasks") or 0),
                        "holdout_pass_rate": float(hold_m.get("pass_at_1") or 0.0),
                        "holdout_tokens_total": int(hold_m.get("tokens_total") or 0),
                        "holdout_tokens_per_solved": hold_m.get("tokens_per_solved"),
                        "holdout_failure_counts_json": hold_m.get("failure_counts") or {},
                        "plugin_triggers_json": cur_triggers,
                        "status": final_st,
                        "decision_reason": f"人工批准 ({note}) → {h_gate['reason']}",
                    },
                )
                next_inc = gen["snapshot_id"] if h_gate["passed"] else exp["incumbent_snapshot_id"]
                self.storage.update(
                    "evolution_experiments",
                    exp_id,
                    {"incumbent_snapshot_id": next_inc},
                )
                self._refresh_experiment_transition_matrix(exp_id)
                cur_iter = int(exp.get("current_iteration") or 1)
                max_iters = int(exp.get("max_iterations") or 1)
                if cur_iter < max_iters and not exp.get("cancel_requested"):
                    self._evolution_worker(exp_id, 2, cancel_ev, start_iter=cur_iter + 1)
                else:
                    self.storage.update(
                        "evolution_experiments",
                        exp_id,
                        {
                            "status": "completed",
                            "progress_message": f"{gen['version_label']} 盲测完成：{h_gate['reason']}",
                        },
                    )
            finally:
                with self._lock:
                    self._threads.pop(exp_id, None)
                    self._cancel_events.pop(exp_id, None)

        th = threading.Thread(target=_approve_and_holdout, daemon=True)
        with self._lock:
            self._cancel_events[exp_id] = cancel_ev
            self._threads[exp_id] = th
        th.start()
        return self.storage.get_evolution_experiment(exp_id)
