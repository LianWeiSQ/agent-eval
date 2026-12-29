from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4


ROLES = {"platform_admin", "project_admin", "project_operator", "reviewer"}
ADMIN_ROLES = {"platform_admin", "project_admin"}

# 五类标准失败归因（自然直白工程师中文）
FAILURE_CLASSES: tuple[str, ...] = (
    "empty_or_invalid_patch",
    "localization_miss",
    "premature_stop_unverified",
    "pass_to_pass_regression",
    "context_bloat_or_loop",
)

FAILURE_CLASS_META: dict[str, dict[str, str]] = {
    "empty_or_invalid_patch": {
        "label": "空补丁或补丁损坏",
        "short": "空/坏补丁",
        "color": "#ef4444",
        "description": "未产出代码修改，或补丁无法干净应用到基线提交",
    },
    "localization_miss": {
        "label": "根因定位偏差",
        "short": "定位偏差",
        "color": "#f59e0b",
        "description": "改错了文件/调用方，或修改未能覆盖目标验收测试",
    },
    "premature_stop_unverified": {
        "label": "未跑测试提前交卷",
        "short": "未验交卷",
        "color": "#8b5cf6",
        "description": "修改代码后未执行测试验证便结束任务",
    },
    "pass_to_pass_regression": {
        "label": "老测试误伤回归",
        "short": "误伤老测",
        "color": "#ec4899",
        "description": "破坏了原本通过的存量回归测试 (PASS_TO_PASS)",
    },
    "context_bloat_or_loop": {
        "label": "上下文膨胀或死循环",
        "short": "循环超限",
        "color": "#06b6d4",
        "description": "陷入反复试错循环、轮次过多或 Token 消耗超阈值",
    },
}


class EvalError(Exception):
    def __init__(self, code: str, message: str, *, status: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid4().hex[:12]}"


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def content_hash(value: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def parse_json(text: str, *, label: str = "JSON") -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise EvalError(
            "invalid_json",
            f"{label} 无法解析：第 {exc.lineno} 行第 {exc.colno} 列，{exc.msg}",
        ) from exc


_BEARER_RE = re.compile(r"(?i)bearer\s+[a-z0-9._~+/=-]+")
_SK_KEY_RE = re.compile(r"\b((?:sk-|pk-lf-|ghp_)[a-zA-Z0-9_-]{10,}|AKIA[A-Z0-9]{16})\b")
_ENV_SECRET_RE = re.compile(
    r"(?i)\bOPENHARNESS_(?:SECRET_\w+|SERVER_TOKEN|API_KEY|LANGFUSE_(?:SECRET|PUBLIC)_KEY)"
    r"\s*=\s*[^\s]+"
)


def redact(value: Any) -> Any:
    """Remove common credential forms before evidence is persisted or returned."""
    if isinstance(value, dict):
        return {
            str(key): "[REDACTED]" if _secret_key(str(key)) else redact(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, str):
        cleaned = _BEARER_RE.sub("Bearer [REDACTED]", value)
        cleaned = _SK_KEY_RE.sub("[REDACTED_KEY]", cleaned)
        return _ENV_SECRET_RE.sub("[REDACTED]", cleaned)
    return value


def _secret_key(key: str) -> bool:
    normalised = key.lower().replace("-", "_")
    if normalised.startswith("openharness_secret_") or normalised.endswith(
        ("langfuse_public_key", "langfuse_secret_key", "openharness_token")
    ):
        return True
    if normalised.endswith("_env") or normalised.endswith("_ref"):
        return False
    if normalised in {
        "authorization",
        "cookie",
        "password",
        "secret",
        "token",
        "api_key",
        "apikey",
        "access_token",
        "refresh_token",
        "private_key",
    }:
        return True
    return normalised.endswith(
        ("_password", "_secret", "_api_key", "_apikey", "_access_token", "_refresh_token", "_token")
    )


def require_role(role: str, allowed: set[str]) -> None:
    if role not in ROLES:
        raise EvalError("invalid_role", f"未知角色：{role}", status=403)
    if role not in allowed:
        raise EvalError("permission_denied", "当前角色没有执行此操作的权限", status=403)


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return round(ordered[lower] * (1 - weight) + ordered[upper] * weight, 3)


def compute_admission_tier(
    *,
    pass_at_1: float,
    tokens_per_solved: float | None,
    p2p_regressions: int,
    completed_trials: int,
) -> dict[str, str]:
    """面向生产编码网关的模型×引擎准入定档标签（完全基于真实跑分与成本指标计算）。"""
    if completed_trials <= 0:
        return {
            "code": "pending",
            "label": "待实跑评测",
            "tone": "neutral",
            "reason": "尚未完成任何实测题目",
        }
    if p2p_regressions > 0:
        return {
            "code": "blocked_regression",
            "label": "禁入 · 误伤老测",
            "tone": "danger",
            "reason": f"破坏了 {p2p_regressions} 项存量 PASS_TO_PASS 测试",
        }
    if pass_at_1 >= 0.60:
        if tokens_per_solved is not None and tokens_per_solved <= 700_000:
            return {
                "code": "tier_a_admitted",
                "label": "主力准入 · 高性价比",
                "tone": "success",
                "reason": f"解决率 {pass_at_1 * 100:.1f}% 且单题解决成本 ≤ 700k Tokens",
            }
        return {
            "code": "tier_b_cost_watch",
            "label": "准入观察 · 成本偏高",
            "tone": "warning",
            "reason": f"解决率达标 ({pass_at_1 * 100:.1f}%)，但单题解决 Token 偏高",
        }
    if pass_at_1 >= 0.45:
        return {
            "code": "tier_c_candidate",
            "label": "实验候选 · 待调优",
            "tone": "info",
            "reason": f"解决率 {pass_at_1 * 100:.1f}%，建议通过 Pi 自循环进一步收敛死因",
        }
    return {
        "code": "rejected_low_pass",
        "label": "未达准入 · 需进化",
        "tone": "danger",
        "reason": f"解决率 {pass_at_1 * 100:.1f}% 低于准入线 (60%)",
    }
