"""Stateful multi-episode evaluation with in-memory and local sidecar engines."""
from .exams import EXAMS, example_exam
from .mock_executor import MockEpisodeExecutor
from .mock_llm import LoopbackStatefulMockLLM
from .openharness_executor import OpenHarnessStatefulExecutor
from .protocol import (
    EpisodeExecutor,
    EpisodeOutcome,
    EpisodeSpec,
    SnapshotLineageRef,
    StatefulExamReport,
    StatefulExamSpec,
)
from .runner import StatefulEpisodeRunner
from .suites import (
    SUITES,
    CrossDomainInterferenceSuite,
    LifecycleHookGuardrailSuite,
    OOBundleRoutingHierarchySuite,
    PoisonAndRuleDriftSuite,
    StatefulExamSuite,
    ZeroPriorRuleDiscoverySuite,
)

__all__ = [
    "EXAMS",
    "SUITES",
    "CrossDomainInterferenceSuite",
    "EpisodeExecutor",
    "EpisodeOutcome",
    "EpisodeSpec",
    "LifecycleHookGuardrailSuite",
    "OOBundleRoutingHierarchySuite",
    "LoopbackStatefulMockLLM",
    "MockEpisodeExecutor",
    "OpenHarnessStatefulExecutor",
    "PoisonAndRuleDriftSuite",
    "SnapshotLineageRef",
    "StatefulEpisodeRunner",
    "StatefulExamReport",
    "StatefulExamSpec",
    "StatefulExamSuite",
    "ZeroPriorRuleDiscoverySuite",
    "example_exam",
]
