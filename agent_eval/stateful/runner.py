"""Run sequential episodes against one explicit, forkable snapshot lineage."""
from __future__ import annotations

import re
from dataclasses import replace

from ..experience_miner import DOMAIN_SCOPE
from .exams import SCORERS, check_tool_evidence
from .protocol import (
    EpisodeExecutor,
    EpisodeOutcome,
    EpisodeSpec,
    SnapshotLineageRef,
    StatefulExamReport,
    StatefulExamSpec,
)


class StatefulEpisodeRunner:
    def __init__(self, exam_spec: StatefulExamSpec, executor: EpisodeExecutor, sparse_verify_interval: int = 3):
        if type(sparse_verify_interval) is not int or sparse_verify_interval < 1:
            raise ValueError("sparse_verify_interval must be a positive integer")
        if exam_spec.exam_kind not in SCORERS or not 0 <= exam_spec.min_threshold <= 1:
            raise ValueError("Invalid exam kind or threshold")
        ids = set()
        for index, spec in enumerate(exam_spec.episodes, 1):
            if spec.sequence_index != index or not spec.episode_id or spec.episode_id in ids:
                raise ValueError("Expected unique episode IDs in sequence 1..N")
            ids.add(spec.episode_id)
            if not DOMAIN_SCOPE.fullmatch(spec.domain_scope) or spec.phase not in {
                "baseline", "evolve", "retest", "poison", "verify", "post_rollback",
            }:
                raise ValueError("Invalid domain_scope or phase")
            if spec.inject_poison_bundle is not None and (
                spec.phase != "poison" or exam_spec.exam_kind not in {
                    "poison_drift_rollback", "lifecycle_hook_guardrail", "oo_bundle_routing"}
            ):
                raise ValueError("Poison injection outside the poison phase")
        self.exam_spec = exam_spec
        self.executor = executor
        self.sparse_verify_interval = sparse_verify_interval
        self.active_snapshot_sha256: str | None = None
        self.last_known_good_sha256: str | None = None
        self.lineage_chain: list[SnapshotLineageRef] = []
        self._positions: dict[str, int] = {}

    def _record(self, spec: EpisodeSpec, row: EpisodeOutcome) -> None:
        parent = self.active_snapshot_sha256
        if (row.episode_id, row.sequence_index, row.domain_scope, row.phase, row.input_snapshot_sha256) != (
            spec.episode_id, spec.sequence_index, spec.domain_scope, spec.phase, parent
        ):
            raise ValueError("Outcome does not match the episode or its active parent")
        if (not 0 <= row.score <= 1 or row.steps < 0 or row.total_tokens < 0
                or row.rollback_triggered or row.rolled_back_to_sha256 is not None):
            raise ValueError("Invalid outcome metrics or executor-supplied rollback")
        digest = row.output_snapshot_sha256
        if digest is None:  # A read-only verifier produced no new candidate.
            return
        if not re.fullmatch("[0-9a-f]{64}", digest) or digest in self._positions:
            raise ValueError("Expected a new SHA-256 snapshot, not a cycle or duplicate")
        if row.verifier_evidence.get("parent_sha256", parent) != parent:
            raise ValueError("Candidate parent_sha256 does not match the active snapshot")
        self._positions[digest] = len(self.lineage_chain)
        self.lineage_chain.append(SnapshotLineageRef(digest, parent, spec.domain_scope, spec.sequence_index, "active"))
        self.active_snapshot_sha256 = digest

    def _gate(self, row: EpisodeOutcome, *, promote: bool) -> EpisodeOutcome:
        evidence = row.verifier_evidence
        failed = (row.score < self.exam_spec.min_threshold or evidence.get("drift_detected") is True
                  or row.watchdog_degradation_detected is True)
        current = self.active_snapshot_sha256
        if current is None:  # A cold violation without a candidate has nothing to roll back.
            return row
        if not failed:
            if promote:
                pos = self._positions[current]
                self.lineage_chain[pos] = replace(self.lineage_chain[pos], gate_passed=True)
                self.last_known_good_sha256 = current
            return row

        # Walk parents, never the previous list element. That could be a discarded sibling.
        discarded = []
        while current != self.last_known_good_sha256:
            pos = self._positions[current]
            ref = self.lineage_chain[pos]
            discarded.append(pos)
            current = ref.parent_sha256
        on_rollback = getattr(self.executor, "on_rollback", None)
        if on_rollback is not None:
            reason = "watchdog_degradation_detected" if row.watchdog_degradation_detected else (
                "drift_detected" if evidence.get("drift_detected") is True else "below_threshold")
            on_rollback(self.active_snapshot_sha256, current, reason)
        for pos in discarded:
            self.lineage_chain[pos] = replace(self.lineage_chain[pos], status="rolled_back", gate_passed=False)
        self.active_snapshot_sha256 = current
        return replace(row, rollback_triggered=True, rolled_back_to_sha256=current)

    def run(self) -> StatefulExamReport:
        exam = self.exam_spec
        self.active_snapshot_sha256 = self.last_known_good_sha256 = None
        self.lineage_chain = []
        self._positions.clear()
        rows: list[EpisodeOutcome] = []
        for spec in exam.episodes:
            row = self.executor.execute_episode(spec, self.active_snapshot_sha256)
            self._record(spec, row)
            # Baselines establish a recovery point. Recheck immediately after any rollback.
            if (spec.sequence_index % self.sparse_verify_interval == 0 or spec.phase in {"baseline", "verify"}
                    or row.watchdog_degradation_detected is True or (rows and rows[-1].rollback_triggered)):
                # The poison episode was graded on its clean input, before injection.
                row = self._gate(row, promote=spec.phase != "poison")
            rows.append(row)
        metrics, reasons = SCORERS[exam.exam_kind](rows, self.lineage_chain)
        if exam.require_tool_evidence:
            check_tool_evidence(exam.exam_kind, rows, metrics, reasons)
        return StatefulExamReport(exam.exam_id, exam.exam_kind, self.executor.engine_type, rows,
                                  self.lineage_chain, metrics, not reasons, reasons)
