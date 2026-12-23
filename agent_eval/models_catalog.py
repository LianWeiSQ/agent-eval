"""只读安全扫描本机可用模型目录（如 ~/.pi/agent/models.json）。

安全铁律：
1. 严禁读取、打开或探测 ~/.pi/agent/auth.json 的任何内容。
2. 严禁读取或返回环境变量中的任何 API Key / Token 明文。
3. 解析 models.json 时仅白名单提取 provider 名与模型非敏感元数据（id/name/reasoning/contextWindow/maxTokens），
   彻底丢弃 apiKey、headers、auth、token、secret 等任何凭据字段。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


DEFAULT_PI_MODELS_PATH = Path.home() / ".pi" / "agent" / "models.json"

PROVIDER_PRIORITY = {
    "openai-compatible": 0,
    "deepseek": 1,
    "openrouter": 2,
    "openai": 3,
    "anthropic": 4,
}


def scan_available_models(models_json_path: Path | None = None) -> dict[str, Any]:
    """Return a strictly credential-free catalog of configured models."""
    target = (models_json_path or DEFAULT_PI_MODELS_PATH).expanduser()
    if target.name == "auth.json":
        raise PermissionError("安全策略禁止读取 auth.json")
    if not target.is_file():
        return {
            "source_exists": False,
            "providers": [],
            "models": [],
        }
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {
            "source_exists": False,
            "providers": [],
            "models": [],
        }

    providers_map = raw.get("providers") if isinstance(raw, dict) else None
    if not isinstance(providers_map, dict):
        return {
            "source_exists": True,
            "providers": [],
            "models": [],
        }

    models: list[dict[str, Any]] = []
    providers_summary: list[dict[str, Any]] = []

    ordered_providers = sorted(
        providers_map.keys(),
        key=lambda p: (PROVIDER_PRIORITY.get(str(p), 99), str(p)),
    )
    for provider_key in ordered_providers:
        provider_obj = providers_map.get(provider_key)
        if not isinstance(provider_obj, dict):
            continue
        provider_name = str(provider_key).strip()
        if not provider_name:
            continue
        raw_models = provider_obj.get("models")
        if not isinstance(raw_models, list):
            continue
        count = 0
        for entry in raw_models:
            if not isinstance(entry, dict):
                continue
            model_id = str(entry.get("id") or "").strip()
            if not model_id:
                continue
            display_name = str(entry.get("name") or model_id).strip()
            ctx_win = entry.get("contextWindow")
            max_tok = entry.get("maxTokens")
            models.append(
                {
                    "provider": provider_name,
                    "id": model_id,
                    "full_id": f"{provider_name}/{model_id}",
                    "name": display_name,
                    "reasoning": bool(entry.get("reasoning", False)),
                    "context_window": int(ctx_win) if isinstance(ctx_win, int) else None,
                    "max_tokens": int(max_tok) if isinstance(max_tok, int) else None,
                    "vendor_group": provider_name,
                }
            )
            count += 1
        if count > 0:
            providers_summary.append(
                {
                    "provider": provider_name,
                    "model_count": count,
                }
            )

    return {
        "source_exists": True,
        "providers": providers_summary,
        "models": models,
    }
