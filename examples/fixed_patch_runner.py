"""Offline example. Apply a fixed unified diff from the arm's JSON config."""
import json
import subprocess
import sys
from pathlib import Path

task = json.load(sys.stdin)
config = task["config"]
if config.get("patch"):
    subprocess.run(["git", "apply", "-"], input=config["patch"].encode(), check=True)
trace = {
    "schema_version": "2.1", "task_id": task["task_id"], "stop_reason": "completed",
    "usage": {"total_tokens": 0}, "steps": [],
    "kernel_protection": {"harness_config_sha256": "", "tool_error_classes": {},
                          "harness_config_summary": {"variant": config.get("variant")}},
}
Path("trace.json").write_text(json.dumps(trace), encoding="utf-8")
print(json.dumps({"status": "completed", "trajectory_path": "trace.json"}))
