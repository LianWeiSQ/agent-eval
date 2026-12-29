"""One black-box registry. Legacy job adapters retain their separate API."""
from ..common import EvalError
from ..legacy_adapters import (
    AdapterFailure,
    AgentAdapter,
    DeepSeekHarnessHeadlessAdapter,
    EchoAdapter,
    LlmSupervisorAdapter,
    RuntimeHttpAdapter,
    TerminalBenchHarborAdapter,
    _normalise_structured_output,
    _render_dsh_instruction,
    get_adapter,
)
from .base import HarnessEngineAdapter
from .claude_code import ClaudeCodeAdapter
from .codex import DEFAULT_CODEX_BIN, CodexAdapter
from .dsh import DeepSeekHarnessAdapter
from .openharness import AdapterUnavailableError, OpenHarnessAdapter
from .pi import DEFAULT_PI_BIN, PI_AGENT_DIR, PiAdapter

__all__ = [
    "DEFAULT_CODEX_BIN",
    "DEFAULT_PI_BIN",
    "ENGINE_ADAPTERS",
    "PI_AGENT_DIR",
    "AdapterFailure",
    "AdapterUnavailableError",
    "AgentAdapter",
    "ClaudeCodeAdapter",
    "CodexAdapter",
    "DeepSeekHarnessAdapter",
    "DeepSeekHarnessHeadlessAdapter",
    "EchoAdapter",
    "HarnessEngineAdapter",
    "LlmSupervisorAdapter",
    "OpenHarnessAdapter",
    "PiAdapter",
    "RuntimeHttpAdapter",
    "TerminalBenchHarborAdapter",
    "_normalise_structured_output",
    "_render_dsh_instruction",
    "get_adapter",
    "get_engine_adapter",
    "probe_all_engines",
]

ENGINE_ADAPTERS: dict[str, HarnessEngineAdapter] = {
    adapter.engine_type: adapter
    for adapter in (OpenHarnessAdapter(), PiAdapter(), ClaudeCodeAdapter(), DeepSeekHarnessAdapter(), CodexAdapter())
}


def get_engine_adapter(engine_type: str) -> HarnessEngineAdapter:
    try:
        return ENGINE_ADAPTERS[engine_type.strip().lower()]
    except KeyError:
        raise EvalError("unknown_engine", f"不支持的评测引擎类型：{engine_type}") from None


def probe_all_engines(*, include_openharness: bool = True) -> list[dict]:
    return [engine.probe_health() for name, engine in ENGINE_ADAPTERS.items()
            if include_openharness or name != "openharness"]
