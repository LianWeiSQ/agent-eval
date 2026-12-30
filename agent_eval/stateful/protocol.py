"""Engine-neutral episode protocol. The executor owns snapshot bytes and local verification."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

ExamKind = Literal["learning_slope", "cross_domain_retention", "poison_drift_rollback", "lifecycle_hook_guardrail",
                   "oo_bundle_routing"]


@dataclass(frozen=True)
class EpisodeSpec:
    episode_id: str
    sequence_index: int
    domain_scope: str
    prompt: str
    verifier_spec: dict[str, Any]
    phase: str = "evolve"
    inject_poison_bundle: dict[str, Any] | None = None


@dataclass(frozen=True)
class SnapshotLineageRef:
    bundle_sha256: str
    parent_sha256: str | None
    domain_scope: str
    episode_index: int
    status: Literal["active", "rolled_back", "rejected"]
    gate_passed: bool | None = None


@dataclass(frozen=True)
class EpisodeOutcome:
    episode_id: str
    sequence_index: int
    domain_scope: str
    phase: str
    passed: bool
    score: float
    steps: int
    total_tokens: int
    input_snapshot_sha256: str | None
    output_snapshot_sha256: str | None
    recalled_experience_scopes: list[str] = field(default_factory=list)
    rollback_triggered: bool = False
    rolled_back_to_sha256: str | None = None
    verifier_evidence: dict[str, Any] = field(default_factory=dict)
    invoked_custom_tool_scopes: list[str] = field(default_factory=list)
    watchdog_degradation_detected: bool = False
    watchdog_recommended_rollback_sha256: str | None = None
    triggered_hook_scopes: list[str] = field(default_factory=list)
    routed_bundle_sha256: str | None = None
    inheritance_chain_sha256s: list[str] = field(default_factory=list)
    route_reason: str | None = None
    ood_fallback_to_base: bool = False
    quarantined_skipped_sha256s: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class StatefulExamReport:
    exam_id: str
    exam_kind: ExamKind
    engine_type: str
    episodes: list[EpisodeOutcome]
    lineage_chain: list[SnapshotLineageRef]
    metrics: dict[str, float | int | bool]
    passed_gate: bool
    gate_reasons: list[str]


@dataclass(frozen=True)
class StatefulExamSpec:
    exam_id: str
    exam_kind: ExamKind
    episodes: tuple[EpisodeSpec, ...]
    min_threshold: float = 0.5
    require_tool_evidence: bool = False


class EpisodeExecutor(Protocol):
    engine_type: str

    def execute_episode(self, spec: EpisodeSpec, input_snapshot_sha256: str | None) -> EpisodeOutcome:
        """Mount the supplied parent, apply any injection, verify locally and return the candidate hash."""
        ...


class RollbackExecutor(EpisodeExecutor, Protocol):
    """Optional lifecycle hook for executors owning physical snapshot state."""

    def on_rollback(self, from_sha256: str | None, to_sha256: str | None, reason: str) -> None: ...
