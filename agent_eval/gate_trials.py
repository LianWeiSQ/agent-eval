"""Inputs and trial execution for the synchronous gate. No platform bootstrap."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Event
from zipfile import is_zipfile

from .adapters.openharness import resolve_profile, session_options, snapshot_config
from .adapters.script_runner import run_script, script_budget, script_command, script_snapshot
from .common import redact
from .engine_adapters import get_engine_adapter
from .openharness_bundle import MANIFEST, verify_openharness_bundle
from .process_rubric import load_rubrics_bundle
from .storage import EvalStorage
from .verdict import TrialRecord
from .verifier import CONTEXT_TOKEN_LIMIT, verify_local_git_task


def load_tasks(suite: str, agent: str, data_dir: Path) -> list[dict]:
    path = Path(suite)
    if suite == "swe-lite-32":
        # Use the packaged IDs and split assignments. Never silently evaluate a
        # smaller subset when the local checkout lacks some of the 32 tasks.
        tasks = [{"id": k, "split": v["split"]} for k, v in load_rubrics_bundle()["tasks"].items()]
        if agent != "mock":
            storage = EvalStorage(data_dir)
            for task in tasks:
                stored = storage.get_task_internal(task["id"])
                if stored["suite_id"] != "swebench-lite" or stored["split"] != task["split"]:
                    raise ValueError(f"Unexpected suite or split for {task['id']}")
                task.update(stored)
    elif path.is_file():
        raw = json.loads(path.read_text(encoding="utf-8"))
        tasks = raw["tasks"] if isinstance(raw, dict) else raw
    else:
        storage = EvalStorage(data_dir)
        storage.get_suite(suite)
        tasks = storage.all(
            "SELECT * FROM task_instances WHERE suite_id=? AND split IN ('dev','holdout','hard_holdout') "
            "ORDER BY split, id", (suite,),
        )
    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"No gate tasks in suite {suite}")
    seen = set()
    for t in tasks:
        task_id = t.get("id", t.get("task_id"))
        if not isinstance(task_id, str) or not task_id.strip() or task_id in seen:
            raise ValueError(f"Missing or duplicate task ID: {task_id}")
        t["id"] = task_id
        seen.add(task_id)
        if t.get("split") not in ("dev", "holdout", "hard_holdout"):
            raise ValueError(f"Invalid split for {task_id}")
        if agent.startswith("script:"):
            t["problem_statement"] = t.get("problem_statement") or t.get("prompt")
            if not isinstance(t["problem_statement"], str):
                raise ValueError(f"Expected a text description for {task_id}")
        if agent != "mock" and (
            not t.get("base_commit") or not t.get("problem_statement")
            or (t.get("verifier_config") or {}).get("mode") == "docker_harbor"
        ):
            raise ValueError(f"Expected a local Git task: {task_id}")
    return tasks


def load_snapshot(ref: str, agent: str) -> dict:
    if agent.startswith("script:"):
        return {"command": script_command(agent), **script_snapshot(ref)}
    if agent == "mock" and ref in ("mock:pass", "mock:fail"):
        return {"solved": ref == "mock:pass"}
    path = Path(ref)
    if not path.exists():
        raise ValueError(f"Configuration not found: {ref}")
    if agent == "openharness" and (path.is_dir() or is_zipfile(path)):
        if path.is_dir() and not (path / MANIFEST).is_file():
            raise ValueError(f"Missing bundle manifest: {ref}")
        if path.is_file() and path.suffix not in (".bundle", ".openharness", ".zip"):
            raise ValueError(f"Unsupported bundle archive suffix: {ref}")
        manifest = verify_openharness_bundle(path)
        summary = (manifest.get("gate_summary") or {}).get("harness_config_summary")
        snapshot = {
            "version": manifest["version"],
            "config": {"experience_pack_path": str(path.resolve()), "preset": manifest.get("preset")},
            "harness_config_summary": summary or {
                key: manifest[key] for key in ("bundle_sha256", "preset", "domain_scope") if key in manifest
            },
        }
    else:
        snapshot = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(snapshot, dict) or not snapshot or snapshot.get("engine_type", agent) != agent:
            raise ValueError(f"Invalid {agent} configuration: {ref}")
    if agent == "mock" and "solved" not in snapshot and not snapshot.get("tasks"):
        raise ValueError(f"Expected solved or per-task mock results: {ref}")
    if snapshot.get("harness_config_summary") is not None and not isinstance(snapshot["harness_config_summary"], dict):
        raise ValueError(f"Expected a harness_config_summary object: {ref}")
    if agent == "openharness":
        # Check both arms before spending anything on the first one.
        snapshot["config"] = {"strict": True, "langfuse": False, **snapshot_config(snapshot)}
        config = snapshot["config"]
        session_options(resolve_profile(config), config, snapshot)
    return snapshot


def _mock_values(snapshot: dict, task_id: str, index: int) -> dict:
    # Optional per-task overrides may supply one observation per repetition.
    override = snapshot.get("tasks", {}).get(task_id, {})
    if isinstance(override, list):
        if index >= len(override):
            raise ValueError(f"Missing mock run {index} for {task_id}")
        override = override[index]
    return {**snapshot, **override}


def token_estimate(agent: str, snapshot: dict, tasks: list[dict], runs: int) -> int:
    def checked(n: int) -> int:
        if type(n) is not int or n < 0:
            raise ValueError("Expected nonnegative integer token estimate")
        return n

    if agent == "mock":
        return sum(checked(_mock_values(snapshot, t["id"], i).get("tokens", 1000))
                   for t in tasks for i in range(runs))
    if agent.startswith("script:"):
        return runs * sum(checked(script_budget(snapshot, t)["estimated_tokens"]) for t in tasks)
    per_trial = snapshot.get("budget", {}).get("estimated_tokens", CONTEXT_TOKEN_LIMIT)
    return runs * len(tasks) * checked(per_trial)


def _mock_trial(snapshot: dict, task: dict, index: int) -> tuple[dict, dict, dict]:
    values = _mock_values(snapshot, task["id"], index)
    solved = values.get("solved")
    if type(solved) is not bool:
        raise ValueError(f"Expected boolean solved for {task['id']}, run {index}")
    failed = values.get("p2p_failed_tests", [])
    count = values.get("p2p_failed", len(failed))
    ungraded = values.get("p2p_ungradable", 0)
    if solved and (count or ungraded or values.get("env_failure")):
        raise ValueError("A failed or ungradable mock trial cannot be solved")
    total = values.get("f2p_total", 1)
    counts = dict(
        solved=solved, f2p_total=total, f2p_passed=values.get("f2p_passed", total if solved else 0),
        p2p_passed=values.get("p2p_passed", int(not (count or ungraded))),
        p2p_failed=count, p2p_failed_tests=failed, p2p_ungradable=ungraded,
        tokens=values.get("tokens", 1000), duration=values.get("duration", 1.0), cost=values.get("cost"),
    )
    return counts, values, values.get("trajectory", {})


def _git_trial(agent: str, snapshot: dict, task: dict, arm: str, data_dir: Path) -> tuple[dict, dict, dict]:
    if agent.startswith("script:"):
        output = run_script(snapshot, task, arm, data_dir)
    else:
        adapter = get_engine_adapter(agent)
        # Grading evidence is private to the outer verifier.
        public = {k: v for k, v in task.items() if k not in ("gold_patch", "test_patch", "fail_to_pass", "pass_to_pass")}
        output = adapter.execute_git_task(
            snapshot=snapshot, task=public, data_dir=data_dir, cancel_event=Event(),
        )
    trajectory = output["trajectory"]
    timeout = output.get("timed_out", False)
    if output.get("canceled") or (not timeout and trajectory.get("stop_reason") in ("failed", "cancelled")):
        raise RuntimeError(f"{agent} execution failed on {task['id']}")
    grade = verify_local_git_task(task=task, model_patch=output["model_patch"], data_dir=data_dir)
    # The legacy verifier includes missing and skipped tests in p2p_failed.
    # Only observed failures can establish a new regression.
    graded = grade.get("graded", {})
    failures = [name for name in grade["p2p_failed"] if graded.get(name, "failed") == "failed"]
    env = (timeout or grade.get("exit_code") == -1 or grade.get("test_patch_apply_ok") is False
           or any(graded.get(name) in ("missing", "skipped") for name in grade.get("f2p_failed", [])))
    usage = trajectory["usage"]
    counts = dict(
        solved=grade["resolved"] and output.get("runner_status", "completed") == "completed",
        f2p_passed=grade["f2p_pass"], f2p_total=grade["f2p_total"],
        p2p_passed=grade["p2p_pass"], p2p_failed=len(failures), p2p_failed_tests=failures,
        p2p_ungradable=grade["p2p_total"] - grade["p2p_pass"] - len(failures),
        tokens=usage["total_tokens"], duration=output["duration_s"],
        # Several registered adapters emit estimated_cost=0 for unknown prices.
        cost=usage.get("cost", usage.get("estimated_cost") or None),
    )
    return counts, {**output, "env_failure": env or output.get("env_failure", False)}, trajectory


CATEGORIES = ("environment", "harness", "model", "unknown")


def _attribution(counts: dict, output: dict, trajectory: dict) -> tuple[str | None, str | None]:
    confidence = output.get("attribution_confidence") or trajectory.get("attribution_confidence")
    if output.get("env_failure"):
        return "environment", confidence or "low"
    if counts["solved"]:
        return None, None
    category = output.get("failure_category") or trajectory.get("failure_category")
    if category:
        return category if category in CATEGORIES else "unknown", confidence or "low"
    try:
        from .attribution import attribute_trial
    except ModuleNotFoundError as exc:
        if exc.name != "agent_eval.attribution":
            raise
        return ("unknown" if counts["p2p_ungradable"] else "model"), confidence or "low"
    result = attribute_trial({**output, **counts}, trajectory)
    return result.category, confidence or result.confidence


def execute_trial(
    agent: str, snapshot: dict, task: dict, arm: str, index: int, data_dir: Path,
) -> tuple[TrialRecord, dict, dict | None]:
    if agent == "mock":
        counts, output, trajectory = _mock_trial(snapshot, task, index)
    else:
        counts, output, trajectory = _git_trial(agent, snapshot, task, arm, data_dir)
    if type(output.get("env_failure", False)) is not bool:
        raise ValueError("env_failure must be boolean")
    labels = {}
    if agent.startswith("script:"):
        from .attribution import attribute_trial

        cause = attribute_trial({**output, **counts}, trajectory)
        category = "environment" if output["env_failure"] else cause.category
        confidence = cause.confidence
        labels = {key: output[key] for key in ("runner_status", "runner_exit_code", "runner_error")}
        labels["error_class_counts"] = cause.error_class_counts
    else:
        category, confidence = _attribution(counts, output, trajectory)
    record = TrialRecord(
        task_id=task["id"], split="dev" if task["split"] == "dev" else "holdout",
        arm=arm, run_index=index, env_failure=category == "environment", **counts,
    )
    kernel = trajectory.get("kernel_protection") or trajectory.get("metadata", {}).get("openharness_kernel") or {}
    summary = kernel.get("harness_config_summary")
    labels.update(failure_category=category, attribution_confidence=confidence)
    return record, labels, redact(summary)
