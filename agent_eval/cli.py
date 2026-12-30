"""Agent-Eval 2.0 CLI 入口（默认监听 http://127.0.0.1:8780）。"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from dataclasses import asdict
from http.client import HTTPException
from pathlib import Path
from typing import Sequence

from .api import serve
from .common import EvalError
from .engine_adapters import ENGINE_ADAPTERS
from .eval_engine import AgentEvalPlatform
from .openharness_bundle import EXPERIENCE_DEFAULTS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = Path(os.environ.get("AGENT_EVAL_DATA_DIR", PROJECT_ROOT / ".data"))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-eval", description="Agent-Eval 2.0: Coding / CLI Agent 评测准入与 Pi 自循环调优平台")
    subparsers = parser.add_subparsers(dest="command", required=True)

    from .stateful import EXAMS
    exams = subparsers.add_parser("stateful-exams", help="列出或执行有状态跨局考卷")
    action = exams.add_mutually_exclusive_group(required=True)
    action.add_argument("--list", action="store_true", help="显示考卷、指标定义与阈值")
    action.add_argument("--run", choices=(*EXAMS, "all"))
    exams.add_argument("--engine", choices=("mock", "openharness"), default="mock")
    endpoint = exams.add_mutually_exclusive_group()
    endpoint.add_argument("--mock-llm", action="store_true", help="启动本地回环模型")
    endpoint.add_argument("--base-url", help="显式指定回环模型地址")
    exams.add_argument("--openharness-bin")
    exams.add_argument("--format", choices=("text", "json"), default="json")
    exams.add_argument("--output-json", type=Path)

    serve_p = subparsers.add_parser("serve", help="启动 Agent-Eval 2.0 Web 控制台与 REST API")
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

    eval_run_p = subparsers.add_parser("eval-run", help="通过 CLI 发起 Agent-Eval 2.0 真实横评批次")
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


def _stateful_exams(args: argparse.Namespace) -> int:
    from .stateful import (
        EXAMS, SUITES, LoopbackStatefulMockLLM, MockEpisodeExecutor,
        OpenHarnessStatefulExecutor, StatefulEpisodeRunner,
    )
    if args.list:
        print(json.dumps(EXAMS, ensure_ascii=False, indent=2))
        return 0
    reports = []
    with ExitStack() as stack:
        native = args.engine == "openharness"
        if native and not (args.mock_llm or args.base_url):
            raise ValueError("openharness requires --mock-llm or an explicit loopback --base-url")
        peer = stack.enter_context(LoopbackStatefulMockLLM()) if native and args.mock_llm else None
        for kind in EXAMS if args.run == "all" else [args.run]:
            suite = SUITES[kind]()
            if native:
                root = stack.enter_context(tempfile.TemporaryDirectory(prefix="agent-eval-chronos-"))
                executor = OpenHarnessStatefulExecutor(
                    suite, Path(root), openharness_bin=args.openharness_bin,
                    base_url=peer.base_url if peer else args.base_url,
                )
            else:
                executor = MockEpisodeExecutor(suite)
            start = len(peer.observed_tools_sha256) if peer else 0
            report = asdict(StatefulEpisodeRunner(suite.build_exam_spec(), executor).run())
            if peer:
                for episode in report["episodes"]:
                    stop = start + episode["steps"]
                    episode["verifier_evidence"]["observed_tools_sha256"] = peer.observed_tools_sha256[start:stop]
                    start = stop
                if start != len(peer.observed_tools_sha256):
                    raise ValueError("Wire request count disagrees with OpenHarness step count")
            if native:
                receipts = iter(executor.rollback_receipts)
                for episode in report["episodes"]:
                    if episode["rollback_triggered"]:
                        episode["verifier_evidence"]["rollback_receipt"] = next(receipts, None)
            reports.append(report)
        if peer and (peer.errors or len(set(peer.observed_tools_sha256)) != 1):
            raise ValueError("Invalid loopback dialogue or inconsistent wire tool schema")
    passed = all(r["passed_gate"] for r in reports)
    result = {"exams": reports, "all_passed": passed} if args.run == "all" else reports[0]
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output_json:
        args.output_json.write_text(text + "\n", encoding="utf-8")
    if args.format == "json":
        print(text)
    else:
        for row in reports:
            verdict = "PASS" if row["passed_gate"] else "FAIL"
            print(f"{verdict} {row['exam_kind']} ({row['engine_type']})")
            for name, value in row["metrics"].items():
                print(f"  {name} = {value}")
            if row["gate_reasons"]:
                print("  " + ", ".join(row["gate_reasons"]))
    return int(not passed)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "stateful-exams":
        try:
            return _stateful_exams(args)
        except (EvalError, HTTPException, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            print(f"stateful-exams: {exc}", file=sys.stderr)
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
