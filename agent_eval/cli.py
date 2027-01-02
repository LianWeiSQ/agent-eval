"""Agent-Eval Harness 变更门禁 CLI。"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

from .api import serve
from .common import redact
from .engine_adapters import ENGINE_ADAPTERS
from .eval_engine import AgentEvalPlatform
from .gate_runner import run_gate
from .openharness_bundle import EXPERIENCE_DEFAULTS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = Path(os.environ.get("AGENT_EVAL_DATA_DIR", PROJECT_ROOT / ".data"))


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str):
        super().error(redact(message))


def _parser() -> argparse.ArgumentParser:
    parser = _ArgumentParser(prog="agent-eval", description="Agent-Eval Harness 变更门禁")
    subparsers = parser.add_subparsers(dest="command", required=True)

    gate = subparsers.add_parser("run", help="对比基线与候选并生成离线门禁报告", allow_abbrev=False)
    gate.add_argument("--agent", required=True,
                      help=f"mock、{', '.join(ENGINE_ADAPTERS)} 或 script:<path>（例如 script:./runner.py）")
    gate.add_argument("--baseline", required=True, help="基线配置路径，mock 可用 mock:pass 或 mock:fail")
    gate.add_argument("--candidate", required=True, help="候选配置路径，mock 可用 mock:pass 或 mock:fail")
    gate.add_argument("--suite", required=True, help="swe-lite-32、已注册的题集 ID 或任务 JSON 路径")
    gate.add_argument("--runs", type=int, default=1, help="每题配对轮数（默认 1）")
    gate.add_argument("--aa-runs", type=int, default=0, help="每题额外基线轮数（默认 0）")
    gate.add_argument("--report", type=Path, required=True, help="输出 verdict.json 和 report.html 的目录")
    gate.add_argument("--yes", action="store_true", help="仍打印预算，跳过确认")
    gate.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)

    importer = subparsers.add_parser("import-trajectories", help="导入 OTel GenAI 或通用 JSONL 轨迹",
                                    allow_abbrev=False)
    importer.add_argument("--input", type=Path, required=True, help="待导入的本地轨迹文件")
    importer.add_argument("--output", type=Path, required=True, help="StandardTrajectory 2.1 JSONL 文件")
    importer.add_argument("--format", choices=("auto", "otel", "jsonl"), default="auto")

    serve_p = subparsers.add_parser("serve", help="启动 Agent-Eval REST API")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8780)
    serve_p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)

    init_p = subparsers.add_parser("init", help="初始化 .data 存储并幂等迁入真实种子轨迹与题库")
    init_p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)

    suites_p = subparsers.add_parser("suites", help="列出已接入的题库与题目数量")
    suites_p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)

    models_p = subparsers.add_parser("models", help="只读安全列出本机已配置的可用模型 ID")
    models_p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)

    matrix_p = subparsers.add_parser("matrix", help="在终端输出当前横评矩阵概览")
    matrix_p.add_argument("--suite-id", default=None)
    matrix_p.add_argument("--split", default=None)
    matrix_p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)

    eval_run_p = subparsers.add_parser("eval-run", help="通过 CLI 发起 Agent-Eval 真实横评批次")
    eval_run_p.add_argument("--name", default=None)
    eval_run_p.add_argument("--suite-id", required=True)
    eval_run_p.add_argument("--split", default="dev")
    eval_run_p.add_argument("--engine", default="pi", choices=tuple(ENGINE_ADAPTERS))
    eval_run_p.add_argument("--base-snapshot-id")
    eval_run_p.add_argument("--preset")
    eval_run_p.add_argument("--strict", action="store_true", default=None)
    eval_run_p.add_argument("--profile", choices=("G0", "G1", "G2", "bare_loop", "hard_guard", "experience_pack"))
    eval_run_p.add_argument("--experience-pack-path")
    eval_run_p.add_argument("--min-similarity-threshold", type=float)
    eval_run_p.add_argument("--top-k", type=int)
    eval_run_p.add_argument("--max-chars-per-item", type=int)
    eval_run_p.add_argument("--placement", choices=("user_tail_guarded", "system_head"))
    eval_run_p.add_argument("--include-guardrail", action=argparse.BooleanOptionalAction)
    eval_run_p.add_argument("--model", action="append", required=True)
    eval_run_p.add_argument("--task-id", action="append")
    eval_run_p.add_argument("--repetitions", type=int, default=1)
    eval_run_p.add_argument("--max-concurrency", type=int, default=2)
    eval_run_p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)

    job_run = subparsers.add_parser("job-run", help="Legacy EvalJob runner compatibility subcommand.")
    job_run.add_argument("--name", default="CLI evaluation")
    job_run.add_argument("--benchmark-id", required=True)
    job_run.add_argument("--snapshot-id", action="append", required=True)
    job_run.add_argument("--supervisor-snapshot-id", default=None)
    job_run.add_argument("--repetitions", type=int, default=1)
    job_run.add_argument("--max-concurrency", type=int, default=2)
    job_run.add_argument("--task-id", action="append")
    job_run.add_argument("--allow-incompatible", action="store_true")
    job_run.add_argument("--no-wait", action="store_true")
    job_run.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)

    snapshot_create = subparsers.add_parser("snapshot-create", help="Create an immutable snapshot.")
    snapshot_create.add_argument("--name", required=True)
    snapshot_create.add_argument("--version", required=True)
    snapshot_create.add_argument("--adapter", default="pi")
    snapshot_create.add_argument("--engine", default="pi")
    snapshot_create.add_argument("--model", default="openai-compatible/deepseek-v3")
    snapshot_create.add_argument("--config", default="{}")
    snapshot_create.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "import-trajectories":
        from .trajectory_importer import import_trajectories

        try:
            print(import_trajectories(args.input, args.output, args.format))
            return 0
        except (OSError, UnicodeError):
            print("import-trajectories: Cannot read UTF-8 input or write output", file=sys.stderr)
            return 2
        except ValueError as exc:
            print(f"import-trajectories: {redact(str(exc))}", file=sys.stderr)
            return 2
        except (TypeError, OverflowError, RuntimeError, AttributeError):
            print("import-trajectories: Invalid trajectory structure or field type", file=sys.stderr)
            return 2

    if args.command == "run":
        try:
            return run_gate(args)
        except (Exception, KeyboardInterrupt) as exc:
            print(f"agent-eval run: {redact(str(exc)) or type(exc).__name__}", file=sys.stderr)
            return 2

    if args.command == "init":
        platform = AgentEvalPlatform(args.data_dir, auto_seed=False)
        print(json.dumps(platform.bootstrap(), ensure_ascii=False, indent=2))
        return 0

    platform = AgentEvalPlatform(args.data_dir, auto_seed=True)
    if args.command == "eval-run":
        config = {
            key: getattr(args, key) for key in ("profile", "preset", "strict", "experience_pack_path", *EXPERIENCE_DEFAULTS)
            if getattr(args, key) is not None
        }
        try:
            run = platform.launch_eval_run({
                "name": args.name, "suite_id": args.suite_id, "split": args.split, "engine_type": args.engine,
                "base_snapshot_id": args.base_snapshot_id or ("snap-pi-v1" if args.engine == "pi" else None),
                "model_ids": args.model, "task_ids": args.task_id, "repetitions_k": args.repetitions,
                "max_concurrency": args.max_concurrency, "extra_config": config or None,
            })
            result = platform.wait_for_eval_run(run["id"])
            print(json.dumps({key: result[key] for key in ("id", "status", "progress_completed", "progress_total")}))
            return int(result["status"] != "completed" or any(t["status"] != "completed" for t in result["trials"]))
        finally:
            platform.close()
    if args.command == "snapshot-create" and args.engine in ("openharness", "claude-code"):
        try:
            snapshot = platform.create_or_reuse_snapshot({
                "name": args.name, "version": args.version, "engine_type": args.engine,
                "model_id": args.model, "config": json.loads(args.config),
            })
            print(json.dumps({"id": snapshot["id"], "version": snapshot["version"]}))
            return 0
        finally:
            platform.close()
    if args.command == "serve":
        serve(platform, host=args.host, port=args.port)
        return 0
    if args.command == "suites":
        for s in platform.storage.list_suites():
            print(f"{s['id']}\t{s['name']}\t{s['task_count']} 题\t{s['split_counts']}")
        return 0
    if args.command == "models":
        cat = platform.get_overview()["models_catalog"]
        for m in cat.get("models") or []:
            print(f"{m['full_id']}\t{m['vendor_group']}")
        return 0
    if args.command == "matrix":
        rows = platform.storage.build_matrix_rows(suite_id=args.suite_id, split=args.split)
        for r in rows:
            p1 = f"{r['pass_at_1'] * 100:.1f}%"
            tps = f"{r['tokens_per_solved']:.0f}" if r["tokens_per_solved"] is not None else "-"
            print(
                f"{r['suite_id']}[{r['split']}]\t{r['engine_type']}\t{r['snapshot_version']}\t{r['model_id']}\t"
                f"pass@1={p1}\tTok/Solved={tps}\t{r['admission_tier']['label']}"
            )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
