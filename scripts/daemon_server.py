#!/usr/bin/env python3
"""脱离 TTY 静默后台启动/重启/检查 Agent-Eval 2.0 Web 服务（固定端口 127.0.0.1:8780）。"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / ".data"


def _stop_existing(pid_file: Path) -> None:
    if not pid_file.is_file():
        return
    try:
        old_pid = int(pid_file.read_text(encoding="utf-8").strip())
        os.kill(old_pid, signal.SIGTERM)
        for _ in range(20):
            time.sleep(0.1)
            try:
                os.kill(old_pid, 0)
            except ProcessLookupError:
                break
    except (ValueError, ProcessLookupError, PermissionError):
        pass
    try:
        pid_file.unlink()
    except OSError:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--stop", action="store_true")
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    pid_file = data_dir / f"server-{args.port}.pid"
    log_file = data_dir / f"server-{args.port}.log"

    _stop_existing(pid_file)
    if args.stop:
        print("Stopped.")
        return 0

    log_handle = open(log_file, "a", encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "agent_eval",
            "serve",
            "--host",
            args.host,
            "--port",
            str(args.port),
            "--data-dir",
            str(data_dir),
        ],
        cwd=str(ROOT),
        stdin=subprocess.DEVNULL,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )
    pid_file.write_text(str(proc.pid), encoding="utf-8")

    url = f"http://{args.host}:{args.port}/health"
    for _ in range(40):
        time.sleep(0.25)
        if proc.poll() is not None:
            raise SystemExit(f"服务进程提前退出 (code={proc.returncode})，请检查 {log_file}")
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    print(f"RUNNING pid={proc.pid} url=http://{args.host}:{args.port}")
                    return 0
        except Exception:
            continue
    raise SystemExit(f"等待服务就绪超时，请检查 {log_file}")


if __name__ == "__main__":
    raise SystemExit(main())
