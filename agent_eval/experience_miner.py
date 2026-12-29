"""Dev-only mining of portable troubleshooting strategies from StandardTrajectory trials."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import unicodedata
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import urlsplit

from .process_rubric import evaluate_trial_dual_layer, load_rubrics_bundle
from .storage import EvalStorage


class HoldoutLeakageError(PermissionError):
    """The entire input batch is rejected before scoring or distillation."""


class SanitizerRejectionReason(str, Enum):
    SECRET = "secret"
    REPOSITORY = "repository_name"
    PATH = "source_path"
    ISSUE = "issue_id"
    COMMIT = "commit_sha"
    PATCH = "patch_literal"
    TOO_LONG = "strategy_over_200_chars"
    INVALID = "invalid_record"


class SanitizerRejection(ValueError):
    def __init__(self, reason: SanitizerRejectionReason):
        self.reason = reason
        super().__init__(f"Rejected experience: {reason.value}")


@dataclass(frozen=True)
class ExperienceRecord:
    exp_id: str
    version: int
    domain: str
    source_trace_ids: list[str]
    langfuse_url_hint: str
    trigger_keywords: list[str]
    tool_error_fingerprint: str
    scenario_summary: str
    pitfall: str
    strategy: str
    created_at_ms: int
    status: str
    ablation_metrics: dict[str, float]
    domain_scope: str = "global"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DOMAIN_SCOPE = re.compile(r"[a-z0-9][a-z0-9/_-]{0,63}")


def domain_scope_allows(record_scope: str, active_scope: str | None) -> bool:
    """A scoped session inherits global records and whole-segment ancestors."""
    return (active_scope in (None, "global") or record_scope in ("global", active_scope)
            or active_scope.startswith(record_scope + "/"))


_SECRET = re.compile(
    r"(?<![a-z0-9])(?:sk-|pk-lf-|gh[pousr]_|github_pat_|AKIA|ASIA[A-Z0-9]{16})"
    r"|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----|Bearer\s+\S+"
    r"|(?:api[_-]?key|secret[_-]?key|password|(?:access|refresh)[_-]?token|authorization)[\"']?\s*[:=]\s*\S+"
    r"|https?://[^\s/]+@", re.I,
)
_REPO = re.compile(
    r"(?<![a-z0-9])(?:astropy|django|sympy|sklearn|scikit[-_ ]?learn|matplotlib|pylint(?:-dev)?|"
    r"pytest[-_]dev|requests|flask|xarray|sphinx(?:-doc)?|seaborn|pydata|psf|pallets|mwaskom)"
    r"(?![a-z0-9])", re.I,
)
_ISSUE = re.compile(r"(?:#\s*|(?:issue|bug|pr|题号)\s*[:#-]?\s*)\d+|[a-z][\w.-]*[-_]\d{3,}\b", re.I)
_PATH = re.compile(r"(?:[\w.-]+[/\\]){2}[\w.-]+|[\w.-]+[/\\][\w.-]+\.[a-z0-9]+|[\w.-]+\.(?:py|rs|js|ts|java|cpp)\b", re.I)
_COMMIT = re.compile(r"(?<![a-z0-9])[0-9a-f]{7,40}(?![a-z0-9])", re.I)
_PATCH = re.compile(
    r"(?m)^\s*(?:diff --git |@@ |[+-].{40,})|\x60{3}|\x60[^\x60]{41,}\x60"
    r"|[a-zA-Z0-9_.()[\]{}<>+=:;,/'\"-]{41,}"
    r"|(?:^\s*(?:def|class|return|import|from|if|assert|function)\s|\w+\s*=\s*).{40,}"
)
_ID = re.compile(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]{0,127}")


def _normalize(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c) != "Cf").strip()


def assert_no_secrets(value: Any) -> None:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False)
    if _SECRET.search(_normalize(text)):
        raise SanitizerRejection(SanitizerRejectionReason.SECRET)


def validate_host(host: str) -> str:
    parts = urlsplit(host)
    if (parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None
            or parts.query or parts.fragment or any(ch.isspace() for ch in host)):
        raise SanitizerRejection(SanitizerRejectionReason.INVALID)
    return host.rstrip("/")


class ExperienceSanitizer:
    """Reject before persistence, and again at the export and verification boundaries."""

    @staticmethod
    def validate_and_clean(record: ExperienceRecord | dict) -> ExperienceRecord:
        data = record.to_dict() if isinstance(record, ExperienceRecord) else dict(record)
        data.setdefault("domain_scope", data.get("domain") or "global")
        reason = SanitizerRejectionReason
        assert_no_secrets(data)
        try:
            card = ExperienceRecord(**data)
        except TypeError as exc:
            raise SanitizerRejection(reason.INVALID) from exc
        if (not isinstance(card.domain_scope, str) or not DOMAIN_SCOPE.fullmatch(card.domain_scope)
                or card.status != "active" or not isinstance(card.source_trace_ids, list) or not card.source_trace_ids
                or not isinstance(card.trigger_keywords, list) or not card.trigger_keywords
                or type(card.version) is not int or not 1 <= card.version <= 0xFFFFFFFF
                or type(card.created_at_ms) is not int or card.created_at_ms < 0
                or not isinstance(card.ablation_metrics, dict)
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in card.ablation_metrics.values())
                or not all(isinstance(i, str) and _ID.fullmatch(i)
                           for i in (card.exp_id, *card.source_trace_ids))
                or not isinstance(card.langfuse_url_hint, str)):
            raise SanitizerRejection(reason.INVALID)
        host, sep, trace_id = card.langfuse_url_hint.rpartition("/trace/")
        if not sep or trace_id not in card.source_trace_ids:
            raise SanitizerRejection(reason.INVALID)
        validate_host(host)
        if isinstance(card.strategy, str) and len(_normalize(card.strategy)) > 200:
            raise SanitizerRejection(reason.TOO_LONG)

        def clean(raw: str) -> str:
            if not isinstance(raw, str) or not (text := _normalize(raw)):
                raise SanitizerRejection(reason.INVALID)
            for pattern, code in (
                (_ISSUE, reason.ISSUE), (_PATH, reason.PATH), (_REPO, reason.REPOSITORY),
                (_COMMIT, reason.COMMIT), (_PATCH, reason.PATCH),
            ):
                if pattern.search(text):
                    raise SanitizerRejection(code)
            return text

        for key in ("domain", "tool_error_fingerprint", "scenario_summary", "pitfall", "strategy"):
            data[key] = clean(data[key])
        data["trigger_keywords"] = list(dict.fromkeys(clean(k) for k in card.trigger_keywords))
        return ExperienceRecord(**data)


# Only these generic signals can cross the distiller boundary. Do not interpolate
# task text, test names, original shell arguments, model patches or tool outputs.
_TEMPLATES = {
    "contrast": (
        ["retry", "failure", "verification"], "Attempts on the same task have different outcomes.",
        "Continuing an unsuccessful approach without comparing the evidence from other attempts.",
        "Compare the first failing check with the successful run. Identify one changed assumption and test "
        "it independently before expanding the patch.",
    ),
    "import_error": (
        ["ImportError", "ModuleNotFoundError", "PYTHONPATH"],
        "Tests fail during module collection.", "Editing application logic before checking the import environment.",
        "Check the interpreter and active environment. Run the smallest failing test from the project root, "
        "then verify the import search path before changing source code.",
    ),
    "redundant_tool_loop": (
        ["repeat", "read", "loop"], "Repeated reads return unchanged context.",
        "Issuing identical calls without testing a new hypothesis.",
        "Record the last observation. Replace the next repeated read with one targeted search or a minimal test "
        "that distinguishes the remaining hypotheses.",
    ),
    "blind_edit_without_repro": (
        ["reproduce", "test", "edit"], "A defect needs a reproducible failure.",
        "Editing before observing the failing behavior.",
        "Isolate the smallest failing case, confirm its expected and actual behavior, then inspect the defining "
        "function and change only the responsible branch.",
    ),
    "large_output": (
        ["log", "traceback", "folded"], "Large logs hide the first relevant failure.",
        "Reading a full log repeatedly consumes the context budget.",
        "Find the first failing assertion or exception, inspect a short window around it, then retrieve more "
        "lines from the folded artifact only if the cause is still unclear.",
    ),
    "step_budget_overrun": (
        ["budget", "tokens", "steps"], "Investigation is consuming the remaining step budget.",
        "Exploring unrelated paths without reserving a verification step.",
        "Summarize the evidence, prioritize one falsifiable hypothesis and reserve enough steps to run a focused "
        "test and check the final diff.",
    ),
    "excessive_blast_radius": (
        ["diff", "patch", "scope"], "A small fix touches unrelated code.",
        "Mixing refactoring or scratch files into a bug fix.",
        "Inspect the changed files and remove unrelated edits. Keep only the minimal change that passes the "
        "reproduction and adjacent regression tests.",
    ),
    "unverified_final_patch": (
        ["verify", "pytest", "regression"], "The final edit lacks a passing check.",
        "Relying on test results from before the last edit.",
        "Rerun the original failing test and nearby regression tests after the last edit. Confirm their exit "
        "status before reporting success.",
    ),
}


@dataclass(frozen=True)
class _Signal:
    task_id: str
    trace_id: str
    passed: bool
    score: float
    tokens: int
    tags: tuple[str, ...]


def _signal(row: dict) -> _Signal:
    traj = row.get("trajectory") or row
    metadata = traj.get("metadata") or {}
    trace = metadata.get("trace_id") or row.get("trace_id") or row.get("trial_id") or row.get("id")
    if not trace:
        raise ValueError("Missing source trace ID")
    report = row.get("process_rubric") or row.get("dual_layer_report") or row
    if "diagnostic_tags" not in report:
        report = evaluate_trial_dual_layer({**row, "trajectory": traj})
    tokens = int(row.get("total_tokens") or (traj.get("usage") or {}).get("total_tokens") or 0)
    tags = set(report.get("diagnostic_tags") or [])
    outputs = [str(s.get("output", "")) for s in traj.get("steps", []) if s.get("kind") == "tool_call"]
    if any(re.search(r"ImportError|ModuleNotFoundError|PYTHONPATH", str(t), re.I)
           for t in [*tags, *outputs, *(traj.get("errors") or []), row.get("tool_error_fingerprint")]):
        tags.add("import_error")
    if (metadata.get("openharness_kernel") or {}).get("artifacts") or any(len(s) > 16384 for s in outputs):
        tags.add("large_output")
    return _Signal(
        str(row["task_id"]), str(trace), bool(row.get("resolved", report.get("result_passed"))),
        float(report.get("process_score", 0)), tokens, tuple(t for t in _TEMPLATES if t in tags),
    )


class ExperienceMiner:
    """Pass trial detail dictionaries to mine(), or read sealed Dev rows via mine_from_storage()."""

    def __init__(
        self, *, holdout_ids: Iterable[str] = (), langfuse_host: str | None = None,
        llm_distill_fn: Callable[[dict], dict] | None = None,
    ):
        manifest = json.loads(Path(__file__).with_name("hard_holdout_manifest.json").read_text(encoding="utf-8"))
        frozen = set(manifest["instance_ids"]) | {item["instance_id"] for item in manifest["items"]}
        frozen.update(k for k, spec in load_rubrics_bundle()["tasks"].items() if spec["split"] != "dev")
        self._excluded = frozenset(_normalize(i).casefold() for i in (*frozen, *holdout_ids))
        self.langfuse_host = validate_host(
            langfuse_host or os.getenv("OPENHARNESS_LANGFUSE_HOST") or os.getenv("LANGFUSE_HOST")
            or os.getenv("LANGFUSE_BASE_URL") or "http://127.0.0.1:3000"
        )
        self.llm_distill_fn = llm_distill_fn

    def _seal(self, row: dict) -> None:
        def key(value: Any) -> str:
            return _normalize(str(value or "")).casefold()

        identity = key(row.get("task_id") or row.get("instance_id"))
        if not identity or key(row.get("split")) != "dev":
            raise HoldoutLeakageError("Only explicitly labelled Dev trials with task IDs may be mined")
        # Check each independent identity, including a stale/mislabelled nested trajectory.
        traj = row.get("trajectory") or {}
        task = row.get("task") or {}
        sources = (row, task, traj, traj.get("metadata"), row.get("metadata"), row.get("meta"), row.get("verdict"),
                   row.get("process_rubric"), row.get("dual_layer_report"))
        ids = {identity, key(task.get("id"))} - {""}
        for src in sources:
            if not isinstance(src, dict):
                continue
            if any(key(src[k]) != "dev" for k in ("split", "task_split") if k in src):
                raise HoldoutLeakageError("Conflicting trial split")
            ids.update(key(src[k]) for k in ("task_id", "instance_id") if src.get(k))
        if len(ids) != 1 or ids & self._excluded or key(row.get("id")) in self._excluded:
            raise HoldoutLeakageError("Frozen or inconsistent task identity")

    def mine_from_storage(self, storage: EvalStorage, *, eval_run_id: str | None = None) -> list[ExperienceRecord]:
        # Query the labels first, so even a relabelled frozen ID never opens a trajectory file.
        sql = """SELECT tr.id, tr.task_id, tr.split, ti.split AS task_split
                 FROM trial_results tr JOIN task_instances ti ON ti.id = tr.task_id
                 WHERE tr.status = 'completed' AND tr.split = 'dev'"""
        rows = storage.all(sql + (" AND tr.eval_run_id=?" if eval_run_id else ""), [eval_run_id] if eval_run_id else [])
        for row in rows:
            self._seal(row)
        return self.mine(storage.get_trial_detail(row["id"]) for row in rows)

    def mine(self, trials: Iterable[dict], *, created_at_ms: int | None = None) -> list[ExperienceRecord]:
        batch = []
        for row in trials:
            self._seal(row)
            batch.append({**row, "task_id": row.get("task_id") or row.get("instance_id")})
        signals = sorted(map(_signal, batch), key=lambda s: (s.passed, s.score, -s.tokens, s.trace_id))
        winners = [s for s in signals if s.passed and s.score >= 80]
        timestamp = int(time.time() * 1000) if created_at_ms is None else created_at_ms
        cards = {}
        for sample in signals:
            better = [
                s for s in winners if s.trace_id != sample.trace_id and (
                    not sample.passed or s.score > sample.score
                    or (s.tokens and s.tokens <= sample.tokens * 0.85 and s.score >= sample.score)
                )
            ]
            same_task = [s for s in better if s.task_id == sample.task_id]
            tags = sample.tags
            if not tags and same_task:
                tags = ("contrast",)
            for tag in tags:
                matches = same_task or [s for s in better if tag in s.tags]
                winner = min(matches, key=lambda s: (-s.score, s.tokens, s.trace_id), default=None)
                # Retain one reproducible example per strategy, preferring paired evidence.
                if tag not in cards or (winner and cards[tag][1] is None):
                    cards[tag] = (sample, winner)
        return [self._distill(tag, *cards[tag], timestamp) for tag in sorted(cards)]

    def _distill(self, tag: str, sample: _Signal, winner: _Signal | None, timestamp: int) -> ExperienceRecord:
        keywords, summary, pitfall, strategy = _TEMPLATES[tag]
        fields = dict(trigger_keywords=list(keywords), scenario_summary=summary, pitfall=pitfall, strategy=strategy)
        traces = [sample.trace_id]
        metrics = {"source_process_score": sample.score, "source_tokens": sample.tokens}
        if winner:
            traces.append(winner.trace_id)
            metrics.update(winner_process_score=winner.score, winner_tokens=winner.tokens)
        if self.llm_distill_fn:
            distilled = self.llm_distill_fn({
                "diagnostic_tag": tag, "paired": bool(winner), "metrics": dict(metrics),
                "source_passed": sample.passed, "template": dict(fields),
            })
            if not isinstance(distilled, dict) or distilled.keys() - fields.keys():
                raise SanitizerRejection(SanitizerRejectionReason.INVALID)
            fields.update(distilled)
        identity = json.dumps([tag, traces, fields], sort_keys=True, ensure_ascii=False)
        record = ExperienceRecord(
            exp_id="exp-" + hashlib.sha256(identity.encode()).hexdigest()[:16],
            version=1, domain="coding", domain_scope="coding", source_trace_ids=traces,
            langfuse_url_hint=f"{self.langfuse_host}/trace/{traces[0]}", tool_error_fingerprint=tag,
            created_at_ms=timestamp, status="active", ablation_metrics=metrics, **fields,
        )
        return ExperienceSanitizer.validate_and_clean(record)
