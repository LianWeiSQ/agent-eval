"""Compatibility exports for the engine registry."""
from .adapters import (
    DEFAULT_CODEX_BIN,
    DEFAULT_PI_BIN,
    ENGINE_ADAPTERS,
    PI_AGENT_DIR,
    AdapterUnavailableError,
    ClaudeCodeAdapter,
    CodexAdapter,
    DeepSeekHarnessAdapter,
    HarnessEngineAdapter,
    OpenHarnessAdapter,
    PiAdapter,
    get_engine_adapter,
    probe_all_engines,
)
from .adapters.base import (
    _infer_related_py_tests,
    build_coding_task_prompt,
    run_pre_submit_checks,
)
from .sandbox import extract_git_diff_head

__all__ = [
    "DEFAULT_CODEX_BIN",
    "DEFAULT_PI_BIN",
    "ENGINE_ADAPTERS",
    "PI_AGENT_DIR",
    "AdapterUnavailableError",
    "ClaudeCodeAdapter",
    "CodexAdapter",
    "DeepSeekHarnessAdapter",
    "HarnessEngineAdapter",
    "OpenHarnessAdapter",
    "PiAdapter",
    "_infer_related_py_tests",
    "build_coding_task_prompt",
    "extract_git_diff_head",
    "get_engine_adapter",
    "probe_all_engines",
    "run_pre_submit_checks",
]
