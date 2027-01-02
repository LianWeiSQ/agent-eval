"""Deterministic trial attribution for StandardTrajectory 2.0 and 2.1.

Pass decoded JSONL rows in execution order. No engine, filesystem or model is
needed. For a report and gate using the same evidence::

    cause = attribute_trial(record, trajectory)
    report_row = cause.to_dict()
    gate_row = apply_attribution_to_trial_record(record, cause)
    verdict = evaluate_verdict([gate_row, ...])
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal

from .verdict import TrialRecord

Row = Mapping[str, Any]
Trajectory = Row | Iterable[Row] | None
Category = Literal["environment", "harness", "model", "unknown"]

# Closed OH-4 vocabulary. An arbitrary "env.*" string cannot exclude a task.
_ENV = ("env.timeout", "env.network", "env.missing_dependency", "env.sandbox_denied")
_FRICTION = ("usage.invalid_args", "usage.path_not_found", "guard.policy_block", "guard.hook_veto")
ERROR_CLASSES = (*_ENV, *_FRICTION, "unknown")


@dataclass(frozen=True)
class FailureAttribution:
    category: Category | None
    confidence: Literal["high", "low"] | None
    error_class_counts: dict[str, int]
    reasons: list[str]

    @property
    def env_failure(self) -> bool:
        return self.category == "environment"

    def to_dict(self) -> dict:
        return asdict(self)


def _row(value: Any) -> Row:
    return value if isinstance(value, Mapping) else {}


def _rows(value: Any) -> list[Row]:
    if not isinstance(value, Iterable) or isinstance(value, (str, bytes, Mapping)):
        return []
    return [row for row in value if isinstance(row, Mapping)]


def _count(value: Any) -> int:
    return value if type(value) is int and value > 0 else 0


def _kernel(turn: Row) -> Row:
    return _row(turn.get("kernel_protection")) or _row(_row(turn.get("metadata")).get("openharness_kernel"))


def _error_class(call: Row) -> str | None:
    # Native ToolResult, AE tool_call projection and replayed ledger messages.
    meta = _row(call.get("metadata"))
    for source in (call, meta, _row(call.get("tool_result")), _row(meta.get("tool_result"))):
        value = source.get("error_class")
        if value in ERROR_CLASSES:
            return value
    return None


def _turn_evidence(turn: Row) -> tuple[Counter[str], bool, bool]:
    """Return counts, evidence of successful work, and whether the last tool failed environmentally."""
    kernel = _kernel(turn)
    summary = _row(kernel.get("tool_error_classes"))
    counts = Counter({key: n for key in ERROR_CLASSES if (n := _count(summary.get(key)))})
    steps = _rows(turn.get("steps"))
    calls = _rows(turn.get("tool_results")) or [
        step for step in steps if step.get("kind") in ("tool_call", "tool_result") or _error_class(step)
    ]
    if not calls and ("call_id" in turn or _error_class(turn)):
        calls = [turn]

    # Counts and calls describe the same turn. Keep extra summary-only events
    # (e.g. vetoes), without adding a second copy of any reported call.
    individual: Counter[str] = Counter()
    successful = False
    last_env = False
    for call in calls:
        if cls := _error_class(call):
            individual[cls] += 1
            last_env = cls in _ENV
        elif not call.get("is_error") and not call.get("error") and not call.get("error_class") and (
            call.get("call_id") or call.get("name") or call.get("tool_name") or call.get("is_error") is False
        ):
            successful = True
            last_env = False

    # An aggregate alone cannot order the errors relative to successful calls.
    counts |= individual
    usage = _row(turn.get("usage"))
    if _count(usage.get("tool_calls")) > counts.total():
        successful = True
    if not individual and any(counts[k] for k in _ENV):
        last_env = not successful
    # A completed no-tool answer is also an execution signal. Bare "completed"
    # is insufficient: standard_trajectory supplies it even for an empty row.
    answered = bool(turn.get("final_text")) or any(
        s.get("kind") == "assistant_message" and s.get("text") for s in steps
    ) or (turn.get("stop_reason") == "completed" and _count(usage.get("output_tokens")) > 0)
    worked = successful or answered or turn.get("ran_tests") is True
    return counts, worked, last_env


# Restrict text matching to adapter diagnostics. Commands, tool output, patch
# contents and assistant messages are untrusted and never exclusions.
_INFRA = re.compile(
    r"\b(?:time[ _-]?out|timed[ _-]?out|deadline exceeded|connection (?:refused|reset)|"
    r"network is unreachable|sandbox denied|out of memory|oomkilled|"
    r"(?:container|process|runner|sidecar) (?:crashed|killed|died|lost|"
    r"exited (?:unexpectedly|(?:with (?:exit )?(?:code|status) )?-?[1-9]\d*)))\b",
    re.IGNORECASE,
)
_INFRA_CODES = (
    "infra", "infra_failed", "environment_preparing", "agent_timeout", "runner_lost",
    "provider_unavailable", "provider_rate_limited", "verifier_setup_failed", "harbor_runtime_error",
    "sidecar_io_error", "agent_termination_failed", "agent_crash", "container_error", "container_crash",
)


def _timed_out(source: Row) -> bool:
    return source.get("timed_out") is True or source.get("timeout") is True or any(
        source.get(key) in ("timed_out", "timeout", "agent_timeout", "turn_timeout")
        for key in ("status", "stop_reason", "termination_reason")
    )


def _legacy_environment(source: Row) -> bool:
    if source.get("env_failure") is True or _timed_out(source):
        return True
    code = source.get("exit_code", source.get("returncode"))
    if type(code) is int and (code < 0 or code in (124, 127, 137)):
        return True
    for key in ("failure", "failure_type", "failure_stage", "outcome", "status", "stop_reason",
                "termination_reason", "execution_issue", "error", "error_message", "stderr", "errors"):
        value = source.get(key)
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, Mapping):
                item = item.get("message")
            if isinstance(item, str) and (item in _INFRA_CODES or _INFRA.search(item)):
                return True
    return False


def attribute_trial(
    trial: TrialRecord | Row, trajectory: Trajectory = None, *, harness_threshold: int = 2,
) -> FailureAttribution:
    """Classify an AE-2 record or a raw result with boolean solved (AE storage: resolved).

    A trajectory is one turn, a sequence of turns, or a mapping with a turns
    list. A raw result may embed it under trajectory. Counters are merged by
    per-class maximum within each turn, then summed across turns. A strict
    majority of environmental errors dominates, except for one recovered
    failure. Explicit veto exhaustion or a matching terminal timeout takes
    precedence. Usage and guard errors share an inclusive threshold.
    Only positive, recognized OH-4 counts confer high confidence.
    """
    if type(harness_threshold) is not int or harness_threshold < 1:
        raise ValueError("harness_threshold must be a positive integer")
    raw = vars(trial) if isinstance(trial, TrialRecord) else trial
    solved = raw.get("solved", raw.get("resolved"))
    if type(solved) is not bool:
        raise ValueError("Expected a boolean solved or resolved")
    if solved:
        return FailureAttribution(None, None, {}, [])

    if trajectory is None:
        trajectory = raw.get("trajectory", raw)
    if isinstance(trajectory, Mapping):
        turns = _rows(trajectory.get("turns")) or [trajectory]
    else:
        turns = _rows(trajectory)

    counts: Counter[str] = Counter()
    worked = bool(raw.get("model_patch") or raw.get("ran_tests") or raw.get("apply_ok"))
    last_env = False
    last_counts: Counter[str] = Counter()
    for turn in turns:
        last_counts, progress, ends_env = _turn_evidence(turn)
        counts.update(last_counts)
        if last_counts or progress:
            last_env = ends_env
        worked |= progress

    last = turns[-1] if turns else {}
    kernel = _kernel(last)
    meta = _row(raw.get("meta"))
    attempts = _rows(raw.get("attempts_meta")) or _rows(meta.get("attempts"))
    terminal = (raw, last, kernel, attempts[-1] if attempts else {})
    veto = kernel.get("hook_veto_exhausted") is True or any(
        source.get("stop_reason") == "hook_veto_exhausted" for source in terminal
    )
    env = sum(counts[k] for k in _ENV)
    friction = sum(counts[k] for k in _FRICTION)
    reasons: list[str] = []

    def result(category: Category, reason: str) -> FailureAttribution:
        return FailureAttribution(
            category, "high" if counts else "low", dict(sorted(counts.items())), [*reasons, reason]
        )

    if not counts:
        reasons.append("No classified OH-4 errors. Using adapter heuristics.")
        diagnostics = (*terminal, meta, _row(raw.get("process")), _row(raw.get("verdict")))
        if any(_legacy_environment(s) for s in diagnostics):
            return result("environment", "Adapter reported infrastructure failure or timeout.")
        friction = sum(_count(_kernel(t).get(k)) for t in turns for k in (
            "policy_blocked_commands", "hook_pre_tool_blocks", "hook_before_finish_vetoes",
        ))

    if veto:
        return result("harness", "The hook veto budget was exhausted.")
    if last_counts["env.timeout"] and any(_timed_out(s) for s in terminal):
        return result("environment", "The final turn recorded env.timeout and terminated on timeout.")
    if env == 1 and not last_env:
        reasons.append("Single environmental error followed by progress or lacking evidence of interruption.")
    elif 2 * env > counts.total():
        return result("environment", f"Environmental failures dominate ({env}/{counts.total()} errors).")
    if friction >= harness_threshold:
        return result("harness", f"Usage or guard failures reached the threshold ({friction} >= {harness_threshold}).")
    if worked or friction or env:
        return result("model", "Unsolved after execution without a dominant environmental or repeated harness failure.")
    return result("unknown", "Insufficient evidence of execution or a specific cause.")


def apply_attribution_to_trial_record(
    record: TrialRecord, trajectory: Trajectory | FailureAttribution = None, *, harness_threshold: int = 2,
) -> TrialRecord:
    """Return a new AE-2 gate input. Pass a trajectory or reuse a previously computed attribution."""
    cause = (
        trajectory if isinstance(trajectory, FailureAttribution)
        else attribute_trial(record, trajectory, harness_threshold=harness_threshold)
    )
    return replace(record, env_failure=not record.solved and cause.env_failure)
