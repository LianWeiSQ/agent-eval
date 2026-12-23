#!/usr/bin/env python3
"""幂等导入本地自包含种子归档 SWE-bench_Lite 真实运行记录、自循环账本与 Terminal-Bench 2 官方题库。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_eval.seed_migration import run_idempotent_seed_migration
from agent_eval.storage import EvalStorage


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / ".data", help="目标 .data 存储目录")
    parser.add_argument("--seed-dir", type=Path, default=None, help="只读自包含种子归档目录 (.data/seed_archive/self_evolve)")
    parser.add_argument("--tb2-dir", type=Path, default=None, help="只读 terminal-bench-2 任务目录")
    parser.add_argument("--force-reparse", action="store_true", help="强制重新解析全部 events.jsonl 轨迹文件")
    args = parser.parse_args()

    storage = EvalStorage(args.data_dir)
    summary = run_idempotent_seed_migration(
        storage,
        seed_dir=args.seed_dir,
        tb2_dir=args.tb2_dir,
        force_reparse_trajectories=args.force_reparse,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
