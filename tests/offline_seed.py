"""Temporary synthetic migration input for API tests. No private ledger or downloaded tasks."""
import json
from pathlib import Path
from unittest.mock import patch

from agent_eval.eval_engine import AgentEvalPlatform
from agent_eval.process_rubric import load_rubrics_bundle
from agent_eval.seed_migration import FINAL_RUN_DIRS_MAP, SNAPSHOT_FILES_MAP


def _events(path, solved):
    def message(*content):
        return json.dumps({"type": "message_end", "message": {"role": "assistant", "content": content}})

    def tool(name, **args):
        return {"type": "toolCall", "name": name, "id": str(len(events)), "arguments": args}

    events = []
    if solved:
        for offset in range(0, 160, 20):
            events.append(message(tool("read", path=path, offset=offset, limit=20)))
        events.append(message(tool("bash", command="pytest -q tests/test_requests.py")))
    events.append(message(tool("edit", path=path)))
    if solved:
        events.append(message(tool("bash", command="pytest -q tests/test_requests.py tests/test_utils.py")))
    events.append(message({"type": "text", "text": "DONE"}))
    return "\n".join(events)


def seeded_platform(root: Path) -> AgentEvalPlatform:
    seed = root / "seed"
    tb = root / "tb"
    tasks = load_rubrics_bundle()["tasks"]
    groups = {split: [k for k, v in tasks.items() if v["split"] == split] for split in ("dev", "holdout")}
    (seed / "data").mkdir(parents=True)
    (seed / "data/split.json").write_text(json.dumps(groups))
    (seed / "snapshots").mkdir()
    for version, _, _, filename, _ in SNAPSHOT_FILES_MAP:
        (seed / "snapshots" / filename).write_text(json.dumps({"name": version}))
    for folder, _, _, _, version, split in FINAL_RUN_DIRS_MAP:
        for i, key in enumerate(groups[split]):
            dest = seed / "runs/final" / folder / key
            dest.mkdir(parents=True)
            solved = (i >= 6 if version == "v0" else i < (4 if version == "v2_rejected" else 5))
            path = tasks[key]["target_module_prefixes"][0]
            (dest / "record.json").write_text(json.dumps({
                "resolved": solved, "verdict": {"apply_ok": True},
                "meta": {"ran_tests": solved, "total_usage": {"totalTokens": 500000 if version == "v2" else 10000}},
            }))
            (dest / "events.jsonl").write_text(_events(path, solved))
            (dest / "model_patch.diff").write_text(
                f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n"
                "@@ -1 +1 @@ def stream_decode_response_unicode():\n-return 0\n+return 1\n"
            )
    for i in range(89):
        dest = tb / f"sample-{i}"
        dest.mkdir(parents=True)
        (dest / "task.toml").write_text('[metadata]\ncategory = "test"\n')
        (dest / "instruction.md").write_text(f"Task {i}")
    parquet = {key: {"test_patch": "private", "patch": "gold", "repo": task["repo"]}
               for key, task in tasks.items() if task["split"] != "hard_holdout"}
    with patch("agent_eval.benchmarks_ingestor.load_swebench_parquet_map", return_value=parquet):
        return AgentEvalPlatform(root, seed_dir=seed, tb2_dir=tb)
