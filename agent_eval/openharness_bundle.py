"""Export, audit and deploy OpenHarness experience, tool and lifecycle hook bundles."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import time
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Iterator

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib

from .common import canonical_json
from .experience_miner import (
    DOMAIN_SCOPE,
    ExperienceRecord,
    ExperienceSanitizer,
    assert_no_secrets,
    domain_scope_allows,
    validate_host,
)

BUNDLE_SCHEMA_VERSION = "openharness.bundle.v2"
LEGACY_SCHEMA_VERSION = "openharness.bundle.v1"
# Workspace paths are distinct from the portable files accepted by openharness --bundle.
CONFIG = ".openharness.toml"
BANK = ".openharness/experiences.jsonl"
MANIFEST = "manifest.json"
POLICY = "policy.toml"
EXPERIENCES = "experiences.jsonl"
TOOLS_MANIFEST = "tools_manifest.json"
TOOLS_SCHEMA_VERSION = "openharness.tools_manifest.v1"
WORKSPACE_TOOLS_DIR = ".openharness/tools"
HOOKS_MANIFEST = "hooks_manifest.json"
HOOKS_SCHEMA_VERSION = "openharness.hooks_manifest.v1"
WORKSPACE_HOOKS_DIR = ".openharness/hooks"
ROUTING_MANIFEST = "routing_manifest.json"
ROUTING_SCHEMA_VERSION = "openharness.routing_manifest.v1"
MAX_INHERITANCE_DEPTH = 8
MAX_BUNDLES_PER_LIBRARY = 64
MAX_PROBE_READ_BYTES = 16 * 1024
_ASSET_MANIFESTS = (TOOLS_MANIFEST, HOOKS_MANIFEST, ROUTING_MANIFEST)
_ROLES = {POLICY: "policy", EXPERIENCES: "experiences", TOOLS_MANIFEST: "tools_manifest",
          HOOKS_MANIFEST: "hooks_manifest", ROUTING_MANIFEST: "routing_manifest"}
_REGISTRIES = {TOOLS_MANIFEST: WORKSPACE_TOOLS_DIR, HOOKS_MANIFEST: WORKSPACE_HOOKS_DIR}
_BUILTIN_TOOLS = {
    "cluster_exec", "log_window", "read", "write", "edit", "glob", "grep", "ls", "custom_tool",
    "bash", "web_fetch", "code_search", "read_artifact", "memory_read", "memory_write", "todowrite",
    "todoread", "question", "task", "lifecycle_hook",
}
_TOOL_FIELDS = {
    "name", "description", "runtime", "domain_scope", "args_schema", "self_test_cmd",
    "source_code", "source_sha256", "created_at_ms", "verified_self_test",
}
_HOOK_FIELDS = (_TOOL_FIELDS - {"args_schema"}) | {"phase", "priority", "timeout_ms", "target_tools"}
# Additional native SecretRedactor formats outside the experience bank's credential rules.
_HOOK_SECRET = re.compile(
    r"""\b(?:[A-Za-z][A-Za-z0-9+.-]{1,15}://[^/\s:@"'<>\[\]?#]*:[^/\s@"'<>\[\]?#]+@"""
    r"|(?:ABIA|ACCA)[0-9A-Z]{16}\b|LTAI[0-9A-Za-z]{12,24}\b|AKID[0-9A-Za-z]{32}\b"
    r"|xox[baprs]-[A-Za-z0-9-]{16,}|sk_(?:live|test)_[A-Za-z0-9]{16,}\b"
    r"|hf_[A-Za-z0-9]{24,}\b|AIza[A-Za-z0-9_-]{35}|eyJ[\w-]{10,}\.e[yYwW][\w-]{10,}\.[\w-]{15,}"
    r"|(?i:(?:client-key|client-certificate|certificate-authority)-data)[\"']?\s*[:=]\s*[\"']?[\w+/=-]{32,}"
    r"|(?i:(?:\w+_)?(?:access_?key(?:_?(?:id|secret))?|secret_?(?:access_?key|id)|service_?account_?token"
    r"|kube_?token|k8s_?token))[\"']?\s*[:=]\s*[\"']?[\w.~+/=-]{16,}"
    r"|(?i:(?:[\w.-]+_)?(?:passwd|pwd|passphrase))[\"']?\s*[:=]\s*[\"']?[\w!#$%&*+./:?@^~|=-]{4,}"
    r"|token\s*:\s*[\"']?[\w.~+/=-]{20,})", re.ASCII,
)
_MANIFEST_FIELDS = {
    "schema_version", "bundle_id", "version", "domain", "domain_scope", "parent_sha256",
    "preset", "issuer", "created_at_ms", "gate_summary", "files", "bundle_sha256",
}
_EVIDENCE = {"scorecards", "source_trace_ids", "experience_count", "zero_secret_scan"}
_MAX_BYTES = 32 * 1024 * 1024
EXPERIENCE_DEFAULTS = {
    "min_similarity_threshold": 0.60, "top_k": 1, "max_chars_per_item": 200,
    "placement": "user_tail_guarded", "include_guardrail": True,
}


def experience_settings(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    patch = dict(overrides or {})
    if "threshold" in patch:
        patch.setdefault("min_similarity_threshold", patch.pop("threshold"))
    settings = {"enabled": True, **EXPERIENCE_DEFAULTS, **patch}
    if "active_domain_scope" in settings:
        _validate_scope(settings["active_domain_scope"])
    if settings.keys() - EXPERIENCE_DEFAULTS.keys() - {"enabled", "active_domain_scope"}:
        raise ValueError("Unknown experience setting")
    threshold = settings["min_similarity_threshold"]
    if type(threshold) not in (float, int) or not 0 <= threshold <= 1:
        raise ValueError("min_similarity_threshold must be in [0, 1]")
    for key in ("top_k", "max_chars_per_item"):
        if type(settings[key]) is not int or not 0 <= settings[key] < 2**64:
            raise ValueError(f"{key} must be a nonnegative integer")
    if settings["placement"] not in ("user_tail_guarded", "system_head"):
        raise ValueError("Unknown experience placement")
    if type(settings["include_guardrail"]) is not bool or type(settings["enabled"]) is not bool:
        raise ValueError("enabled and include_guardrail must be booleans")
    return settings


def _table(name: str, fields: dict) -> str:
    return f"[{name}]\n" + "".join(
        f"{key} = {json.dumps(value, ensure_ascii=False, allow_nan=False)}\n" for key, value in fields.items()
    )


def _validate_runtime(runtime: dict) -> dict:
    limits = {"max_steps": 256, "max_before_finish_vetoes_per_turn": 5}
    if not isinstance(runtime, dict) or any(
            k not in limits or type(v) is not int or not 1 <= v <= limits[k] for k, v in runtime.items()):
        raise ValueError("Invalid runtime budget")
    return runtime


def _policy(preset: str, settings: dict, runtime: dict | None = None) -> bytes:
    text = f"preset = {json.dumps(preset)}\n\n" + _table("experience", settings)
    if runtime is not None:
        text += "\n" + _table("runtime", _validate_runtime(runtime))
    return text.encode()


def merge_experience_toml(text: str, overrides: dict) -> tuple[str, dict]:
    """Preserve comments, telemetry and flat CLI defaults outside the experience table."""
    original = tomllib.loads(text).get("experience", {})
    if original.pop("store_path", BANK) != BANK:
        raise ValueError("Experience store must be the trial-local bank")
    settings = experience_settings({**original, **overrides})
    retained = []
    inside = False
    for line in text.splitlines(keepends=True):
        if line.lstrip().startswith("["):
            inside = line.partition("#")[0].strip() == "[experience]"
        if not inside:
            retained.append(line)
    merged = "".join(retained).rstrip() + "\n\n" + _table("experience", settings)
    if tomllib.loads(merged)["experience"] != settings:
        raise ValueError("Could not override workspace experience settings")
    return merged, settings


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()


def _check_scorecard(value: Any) -> None:
    # A gate may contribute aggregate measurements, never the trials behind them.
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"task_id", "instance_id", "trial_id", "trace_id", "source_trace_ids", "trajectory",
                       "model_patch", "gold_patch", "test_patch", "problem_statement", "steps"}:
                raise ValueError("Admission scorecards must contain only aggregate results")
            _check_scorecard(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_scorecard(item)


def _validate_scope(scope: str) -> None:
    if not isinstance(scope, str) or not DOMAIN_SCOPE.fullmatch(scope):
        raise ValueError("Invalid domain_scope")


def _validate_tools_manifest(raw: dict) -> dict:
    if (not isinstance(raw, dict) or raw.keys() != {"schema_version", "tools"}
            or raw["schema_version"] != TOOLS_SCHEMA_VERSION
            or not isinstance(raw["tools"], list) or len(raw["tools"]) > 32):
        raise ValueError("Invalid tools_manifest schema or tool count")
    assert_no_secrets(raw)
    names = set()
    for tool in raw["tools"]:
        if not isinstance(tool, dict) or tool.keys() != _TOOL_FIELDS:
            raise ValueError("Invalid tools_manifest record")
        name, schema = tool["name"], tool["args_schema"]
        if (not isinstance(name, str) or not re.fullmatch("[a-z][a-z0-9_-]{1,47}", name)
                or name in names or name in _BUILTIN_TOOLS or tool["runtime"] not in ("python3", "sh")
                or not isinstance(schema, dict) or schema.get("type") != "object"
                or not isinstance(schema.get("properties", {}), dict)
                or not isinstance(schema.get("required", []), list)
                or any(not isinstance(k, str) for k in schema.get("required", []))
                or tool["verified_self_test"] is not True or type(tool["created_at_ms"]) is not int
                or not 0 <= tool["created_at_ms"] < 2**64):
            raise ValueError("Invalid or unverified custom tool")
        names.add(name)
        _validate_scope(tool["domain_scope"])
        for field in ("description", "self_test_cmd", "source_code"):
            value = tool[field]
            if not isinstance(value, str) or not value.strip() or "\0" in value:
                raise ValueError(f"Invalid tool {field}")
            assert_no_secrets(value)
        source = tool["source_code"].encode("utf-8")
        if (len(source) > 32768 or len(tool["description"]) > 240
                or len(tool["self_test_cmd"].encode()) > 2048 or tool["source_sha256"] != _digest(source)):
            raise ValueError("Invalid custom tool size or source_sha256")
    return raw


def tools_for_scope(manifest: dict, active_scope: str | None) -> list[dict]:
    """Apply the same visibility rule to a verified registry as the runtime."""
    return [tool for tool in manifest["tools"] if domain_scope_allows(tool["domain_scope"], active_scope)]


def _validate_hooks_manifest(raw: dict) -> dict:
    """Apply the native record schema, including the two serde array defaults."""
    if (not isinstance(raw, dict) or raw.keys() - {"schema_version", "hooks"}
            or raw.get("schema_version") != HOOKS_SCHEMA_VERSION
            or not isinstance(raw.get("hooks", []), list) or len(raw.get("hooks", [])) > 16):
        raise ValueError("Invalid hooks_manifest schema or hook count")
    names = set()
    hooks = []
    for record in raw.get("hooks", []):
        if not isinstance(record, dict) or (record.keys() | {"target_tools"}) != _HOOK_FIELDS:
            raise ValueError("Invalid hooks_manifest record")
        hook = {"target_tools": [], **record}
        name, phase, targets = hook["name"], hook["phase"], hook["target_tools"]
        if (not isinstance(name, str) or not re.fullmatch("[a-z][a-z0-9_-]{1,47}", name)
                or name in names or name in _BUILTIN_TOOLS or hook["runtime"] not in ("python3", "sh")
                or hook["verified_self_test"] is not True):
            raise ValueError("Invalid or unverified lifecycle hook")
        names.add(name)
        _validate_scope(hook["domain_scope"])
        for field, low, high in (("priority", 0, 1000), ("timeout_ms", 500, 15000), ("created_at_ms", 0, 2**64 - 1)):
            if type(hook[field]) is not int or not low <= hook[field] <= high:
                raise ValueError(f"Invalid lifecycle hook {field}")
        if phase not in ("pre_tool_use", "post_tool_use", "before_finish") or not isinstance(targets, list):
            raise ValueError("Invalid lifecycle hook phase or target_tools")
        if phase == "before_finish":
            if targets:
                raise ValueError("before_finish requires empty target_tools")
        elif (not 1 <= len(targets) <= 16 or any(
                not isinstance(t, str) or t == "lifecycle_hook"
                or (t != "*" and not re.fullmatch("[a-z][a-z0-9_-]{1,63}", t)) for t in targets)
                or len(set(targets)) != len(targets)):
            raise ValueError("Invalid lifecycle hook target_tools")
        for field in ("description", "self_test_cmd", "source_code"):
            value = hook[field]
            if not isinstance(value, str) or not value.strip() or (field != "description" and "\0" in value):
                raise ValueError(f"Invalid lifecycle hook {field}")
            assert_no_secrets(value)
        source = hook["source_code"].encode("utf-8")
        if (len(source) > 32768 or len(hook["description"]) > 240
                or len(hook["self_test_cmd"].encode()) > 2048 or hook["source_sha256"] != _digest(source)):
            raise ValueError("Invalid lifecycle hook size or source_sha256")
        assert_no_secrets(hook)
        if any(_HOOK_SECRET.search(value) for value in (name, *targets, hook["domain_scope"], hook["description"],
                                                        hook["self_test_cmd"], hook["source_code"])):
            raise ValueError("Secret detected in lifecycle hook")
        hooks.append(hook)
    return {"schema_version": HOOKS_SCHEMA_VERSION, "hooks": hooks}


def _read_hooks_manifest(data: bytes) -> dict:
    def unique_fields(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("Duplicate hooks_manifest field")
        return fields

    return _validate_hooks_manifest(json.loads(data.decode("utf-8"), object_pairs_hook=unique_fields))


def hooks_for_scope(manifest: dict, active_scope: str | None) -> list[dict]:
    """Return visible hooks in runtime order, without modifying the signed manifest."""
    return sorted((h for h in manifest.get("hooks", []) if domain_scope_allows(h["domain_scope"], active_scope)),
                  key=lambda h: (h["priority"], h["name"]))


def is_scope_refinement(parent_scope: str, child_scope: str) -> bool:
    """Inheritance cannot widen a restricted parent back to global."""
    return (all(isinstance(s, str) and DOMAIN_SCOPE.fullmatch(s) for s in (parent_scope, child_scope))
            and (parent_scope == "global" or child_scope == parent_scope or child_scope.startswith(parent_scope + "/")))


@lru_cache(maxsize=64)
def _routing_pattern(pattern: str):
    """Compile a bounded Thompson automaton. Only single atoms ever enter re's backtracker."""
    try:
        from re import _compiler, _parser
    except ImportError:  # Python 3.10
        import sre_compile as _compiler
        import sre_parse as _parser

    if any(s in pattern for s in ("(?=", "(?!", "(?<=", "(?<!")) or re.search(r"\\[1-9]", pattern):
        raise ValueError("Unsupported routing regex")
    try:
        tree = _parser.parse(pattern)
    except (re.error, OverflowError) as exc:
        raise ValueError("Invalid routing regex") from exc
    states = [None]  # state 0 accepts
    budget = 2048

    def compile_sequence(nodes, end, flags):
        nonlocal budget
        for op, arg in reversed(list(nodes)):
            budget -= 1
            if budget < 0:
                raise ValueError("Oversized routing regex")
            if op == _parser.SUBPATTERN:
                _, add, remove, sub = arg
                end = compile_sequence(sub, end, (flags | add) & ~remove)
            elif op == _parser.BRANCH:
                branches = [compile_sequence(b, end, flags) for b in arg[1]]
                states.append((None, branches))
                end = len(states) - 1
            elif op in (_parser.MAX_REPEAT, _parser.MIN_REPEAT):
                low, high, sub = arg
                if low > budget or (high != _parser.MAXREPEAT and high > budget):
                    raise ValueError("Oversized routing regex")
                if high == _parser.MAXREPEAT:
                    branches = [end]
                    states.append((None, branches))
                    end = len(states) - 1
                    branches.append(compile_sequence(sub, end, flags))
                else:
                    for _ in range(high - low):
                        start = compile_sequence(sub, end, flags)
                        states.append((None, [start, end]))
                        end = len(states) - 1
                for _ in range(low):
                    end = compile_sequence(sub, end, flags)
            elif op in (_parser.AT, _parser.LITERAL, _parser.NOT_LITERAL, _parser.ANY, _parser.IN):
                if op == _parser.AT and arg == _parser.AT_END and not flags & re.MULTILINE:
                    arg = _parser.AT_END_STRING
                atom = _parser.SubPattern(tree.state, [(op, arg)])
                states.append((_compiler.compile(atom, flags).match, end))
                end = len(states) - 1
            else:
                raise ValueError("Unsupported routing regex")

        return end

    start = compile_sequence(tree, 0, tree.state.flags)

    def matches(text):
        pending = []
        for pos in range(len(text) + 1):
            pending.append(start)
            seen, following = set(), []
            while pending:
                idx = pending.pop()
                if idx == 0:
                    return True
                if idx in seen:
                    continue
                seen.add(idx)
                match, out = states[idx]
                if match is None:
                    pending.extend(out)
                elif hit := match(text, pos):
                    (pending if hit.end() == pos else following).append(out)
            pending = following
        return False

    return matches


def _valid_text(value: Any, limit: int | None = None) -> bool:
    return (isinstance(value, str) and bool(value.strip()) and "\0" not in value
            and (limit is None or len(value) <= limit))


def _validate_probe(probe: dict) -> dict:
    if not isinstance(probe, dict) or probe.keys() - {"path", "kind", "substring", "json_key", "expected", "weight"}:
        raise ValueError("Invalid routing probe")
    path, kind, weight = probe.get("path"), probe.get("kind"), probe.get("weight", 1.0)
    if (not _valid_text(path, 128) or "\\" in path or len(path.split("/")) > 4
            or any(s in ("", ".", "..") for s in path.split("/"))
            or type(weight) not in (float, int) or not 0.1 <= weight <= 10):
        raise ValueError("Invalid routing probe path or weight")
    substring, key, expected = probe.get("substring"), probe.get("json_key"), probe.get("expected")
    if not ((kind in ("file_exists", "dir_exists") and substring is key is expected is None)
            or (kind == "file_contains" and _valid_text(substring, 128) and key is expected is None)
            or (kind == "json_key_equals" and substring is None and _valid_text(key, 64)
                and type(expected) in (bool, int, float, str))):
        raise ValueError("Invalid routing probe parameters")
    return {**probe, "weight": weight}


def _validate_routing_manifest(raw: dict) -> dict:
    defaults = {"inherit_from_parent": True, "priority": 100, "min_score": 1.0, "prompt_signals": {},
                "workspace_probes": [], "disabled_inherited_tools": [], "disabled_inherited_hooks": [],
                "disabled_inherited_experiences": []}
    if (not isinstance(raw, dict) or raw.get("schema_version") != ROUTING_SCHEMA_VERSION
            or raw.keys() - defaults.keys() - {"schema_version"}):
        raise ValueError("Invalid routing_manifest schema")
    assert_no_secrets(raw)
    if _HOOK_SECRET.search(_json(raw).decode()):
        raise ValueError("Secret detected in routing_manifest.json")
    result = {**defaults, **raw}
    priority, score = result["priority"], result["min_score"]
    if (type(result["inherit_from_parent"]) is not bool or type(priority) is not int or not 0 <= priority <= 1000
            or type(score) not in (int, float) or not (score == 0 or 0.1 <= score <= 100)):
        raise ValueError("Invalid routing priority or min_score")
    for asset in ("tools", "hooks", "experiences"):
        names = result["disabled_inherited_" + asset]
        if not isinstance(names, list) or len(names) > 32 or not all(_valid_text(n) for n in names):
            raise ValueError("Invalid routing tombstones")
    limits = {"domain_scope_hints": 8, "any_keywords": 32, "all_keywords": 16,
              "exclude_keywords": 16, "regex_patterns": 8}
    signals = result["prompt_signals"]
    if not isinstance(signals, dict) or signals.keys() - limits.keys():
        raise ValueError("Invalid prompt signals")
    result["prompt_signals"] = {k: signals.get(k, []) for k in limits}
    for field, values in result["prompt_signals"].items():
        if (not isinstance(values, list) or len(values) > limits[field]
                or not all(_valid_text(s, 128) for s in values)):
            raise ValueError(f"Invalid routing {field}")
    for scope in signals.get("domain_scope_hints", []):
        _validate_scope(scope)
    for pattern in signals.get("regex_patterns", []):
        _routing_pattern(pattern)
    probes = result["workspace_probes"]
    if not isinstance(probes, list) or len(probes) > 16:
        raise ValueError("Invalid workspace_probes")
    result["workspace_probes"] = [_validate_probe(p) for p in probes]
    return result


def _read_routing_manifest(data: bytes) -> dict:
    def unique_fields(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("Duplicate routing_manifest field")
        return fields

    text = data.decode("utf-8")
    if _HOOK_SECRET.search(text):
        raise ValueError("Secret detected in routing_manifest.json")
    return _validate_routing_manifest(json.loads(text, object_pairs_hook=unique_fields))


def _validate_parent(parent: str | None) -> None:
    if parent is not None and (not isinstance(parent, str) or not re.fullmatch("[0-9a-f]{64}", parent)):
        raise ValueError("Invalid parent_sha256")


def _fingerprint(entries: list[dict]) -> str:
    # The Rust loader hashes canonical JSON of the ordered file descriptors only.
    return _digest(canonical_json(entries).encode())


def _check_admission(scores: dict) -> None:
    _check_scorecard(scores)
    if not all(isinstance(scores.get(key), dict) and scores[key].get("passed") is True
               for key in ("dev", "hard_holdout")):
        raise ValueError("Dev and Hard-Holdout admission must both pass")


def _cards(records: Iterable[ExperienceRecord | dict]) -> list[ExperienceRecord]:
    cards = [ExperienceSanitizer.validate_and_clean(r) for r in records]
    if not cards or len({c.exp_id for c in cards}) != len(cards):
        raise ValueError("Expected a nonempty bank with unique experience IDs")
    return cards


def export_openharness_bundle(
    output_path: Path | str, records: Iterable[ExperienceRecord | dict], *, version: str,
    dev_scorecard: dict, hard_holdout_scorecard: dict, experience: dict | None = None,
    langfuse_host: str = "http://127.0.0.1:3000", domain: str = "coding",
    domain_scope: str = "coding", parent_sha256: str | None = None, preset: str = "open-evolve",
    bundle_id: str | None = None, gate_summary: dict | None = None, archive: bool = False,
    tools_manifest: dict | None = None, hooks_manifest: dict | None = None,
    routing_manifest: dict | None = None, runtime_policy: dict | None = None,
) -> Path:
    """Publish a new directory or ZIP (.zip or archive=True for a .openharness file)."""
    _validate_scope(domain_scope)
    _validate_parent(parent_sha256)
    scores = {"dev": dev_scorecard, "hard_holdout": hard_holdout_scorecard}
    _check_admission(scores)
    cards = _cards(records)
    _check_scorecard(gate_summary)
    summary = {
        "passed": True, "metrics": {}, **(gate_summary or {}),
        "scorecards": scores, "source_trace_ids": sorted({t for card in cards for t in card.source_trace_ids}),
        "experience_count": len(cards), "langfuse_host": validate_host(langfuse_host),
    }
    return _write_bundle(output_path, cards, version=version, domain=domain, domain_scope=domain_scope,
                         parent_sha256=parent_sha256, preset=preset, experience=experience, summary=summary,
                         tools_manifest=tools_manifest, hooks_manifest=hooks_manifest, bundle_id=bundle_id, archive=archive,
                         routing_manifest=routing_manifest, runtime_policy=runtime_policy)


def export_exam_snapshot(output_path: Path, records: list[dict], *, domain_scope: str, version: str,
                         parent_sha256: str | None, tools_manifest: dict | None, exam_kind: str,
                         hooks_manifest: dict | None = None, routing_manifest: dict | None = None,
                         runtime_policy: dict | None = None, bundle_id: str | None = None,
                         preset: str = "open-evolve") -> Path:
    """Local candidates use the native v2 shape. They carry no Dev or Hard-Holdout admission claim."""
    _validate_scope(domain_scope)
    _validate_parent(parent_sha256)
    return _write_bundle(output_path, _cards(records) if records else [], version=version,
                         domain="chronos_dsl", domain_scope=domain_scope, parent_sha256=parent_sha256,
                         preset=preset, experience={"min_similarity_threshold": 0.0, "top_k": 8},
                         summary={"exam_kind": exam_kind, "sandbox_candidate": True}, tools_manifest=tools_manifest,
                         hooks_manifest=hooks_manifest, routing_manifest=routing_manifest,
                         runtime_policy=runtime_policy, bundle_id=bundle_id)


def _bundle_files(cards: list[ExperienceRecord], *, version: str, domain: str,
                  domain_scope: str, parent_sha256: str | None, preset: str, experience: dict | None,
                  summary: dict, tools_manifest: dict | None, hooks_manifest: dict | None,
                  bundle_id: str | None = None, routing_manifest: dict | None = None,
                  runtime_policy: dict | None = None) -> dict[str, bytes]:
    settings = experience_settings({**(experience or {}), "active_domain_scope": domain_scope})
    files = {
        POLICY: _policy(preset, settings, runtime_policy),
        EXPERIENCES: b"".join(_json(c.to_dict()) for c in cards),
    }
    if tools_manifest is not None:
        files[TOOLS_MANIFEST] = _json(_validate_tools_manifest(tools_manifest))
    if hooks_manifest is not None:
        files[HOOKS_MANIFEST] = _json(_validate_hooks_manifest(hooks_manifest))
    if routing_manifest is not None:
        files[ROUTING_MANIFEST] = _json(_validate_routing_manifest(routing_manifest))
    entries = [
        {"path": name, "role": role, "sha256": _digest(files[name]), "bytes": len(files[name])}
        for name, role in _ROLES.items() if name in files
    ]
    if "scorecards" in summary:
        summary["zero_secret_scan"] = {"passed": True, "hits": 0, "files": [*files, MANIFEST]}
    manifest = {
        "schema_version": BUNDLE_SCHEMA_VERSION, "bundle_id": bundle_id or f"{domain}-{version}",
        "version": version, "domain": domain, "domain_scope": domain_scope, "preset": preset,
        "parent_sha256": parent_sha256, "issuer": "agent-eval", "created_at_ms": time.time_ns() // 1_000_000,
        "gate_summary": summary, "files": entries, "bundle_sha256": _fingerprint(entries),
    }
    files[MANIFEST] = _json(manifest)
    return files


def _write_bundle(output_path: Path | str, cards: list[ExperienceRecord], *, archive: bool = False, **kwargs) -> Path:
    archive = archive or Path(output_path).suffix == ".zip"
    return _publish_files(output_path, _bundle_files(cards, **kwargs), archive=archive)


def _publish_files(output_path: Path | str, files: dict[str, bytes], *, archive: bool = False) -> Path:
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / dest.name
        if archive:
            # Preserve M1 ZIP headers as well as the payloads when neither extension is used.
            m2 = ROUTING_MANIFEST in files or b"\n[runtime]\n" in files[POLICY]
            with zipfile.ZipFile(staged, "w", compression=zipfile.ZIP_DEFLATED) as stream:
                for name, data in files.items():
                    stream.writestr(name, data)
                    if name == HOOKS_MANIFEST or (m2 and name in _ASSET_MANIFESTS):
                        stream.getinfo(name).external_attr = (stat.S_IFREG | 0o644) << 16
        else:
            for name, data in files.items():
                target = staged / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                target.chmod(0o644)
        verify_openharness_bundle(staged)
        os.replace(staged, dest)
    return dest


def _read_bundle(path: Path) -> dict[str, bytes]:
    """Read bounded, regular members only. Never extract an archive to the filesystem."""
    if path.is_symlink():
        raise ValueError("Bundle must not be a symlink")
    if path.is_dir():
        members = list(path.rglob("*"))
        if any(p.is_symlink() or not (p.is_file() or p.is_dir()) for p in members):
            raise ValueError("Invalid bundle directory")
        paths = [p for p in members if p.is_file()]
        if any(p.stat().st_mode & 0o111 for p in paths):
            raise ValueError("Executable bundle files are forbidden")
        for member in paths:
            if member.name in _ASSET_MANIFESTS and member.stat().st_mode & 0o7002:
                raise ValueError(f"{member.name} must not be world-writable or have special mode bits")
        if sum(p.stat().st_size for p in paths) > _MAX_BYTES:
            raise ValueError("Oversized bundle directory")
        return {p.relative_to(path).as_posix(): p.read_bytes() for p in paths}
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if (len(set(archive.namelist())) != len(members)
                or sum(info.file_size for info in members) > _MAX_BYTES
                or any(stat.S_ISLNK(info.external_attr >> 16)
                       or (info.filename in _ASSET_MANIFESTS and (info.external_attr >> 16) & 0o7002)
                       or (not info.is_dir() and (info.external_attr >> 16) & 0o111) for info in members)):
            raise ValueError("Unexpected archive members")
        return {info.filename: archive.read(info) for info in members if not info.is_dir()}


def _verify(files: dict[str, bytes]) -> dict:
    if MANIFEST not in files:
        raise ValueError("Missing manifest")
    if any(name.lower().endswith((".py", ".sh")) or blob.startswith(b"#!") or b"\0" in blob
           for name, blob in files.items()):
        raise ValueError("Executable or binary bundle files are forbidden")
    manifest = json.loads(files[MANIFEST])
    if not isinstance(manifest, dict):
        raise ValueError("Invalid manifest")
    schema = manifest.get("schema_version")
    if isinstance(schema, bool) or schema not in (BUNDLE_SCHEMA_VERSION, LEGACY_SCHEMA_VERSION, 1):
        raise ValueError("Unknown manifest schema")
    if schema == BUNDLE_SCHEMA_VERSION and manifest.keys() - _MANIFEST_FIELDS:
        raise ValueError("Unknown v2 manifest field")
    # Early Python-only archives used integer 1 and a mapping of file hashes.
    legacy_map = schema != BUNDLE_SCHEMA_VERSION and isinstance(manifest.get("files"), dict)
    entries = manifest.get("files")
    if legacy_map:
        entries = [{"path": name, **desc} for name, desc in entries.items()]
    if not isinstance(entries, list) or not entries:
        raise ValueError("Missing manifest files")
    seen = {MANIFEST}
    for item in entries:
        name = item.get("path") if isinstance(item, dict) else None
        if (not isinstance(name, str) or name in seen or name not in files or "\\" in name
                or any(part in ("", ".", "..") for part in name.split("/"))):
            raise ValueError("Invalid manifest path")
        seen.add(name)
        if schema != BUNDLE_SCHEMA_VERSION and (name == HOOKS_MANIFEST or item.get("role") == "hooks_manifest"):
            raise ValueError("Hooks require a v2 bundle")
        if schema != BUNDLE_SCHEMA_VERSION and (name == ROUTING_MANIFEST or item.get("role") == "routing_manifest"):
            raise ValueError("Routing requires a v2 bundle")
        if not legacy_map and (not isinstance(item.get("role"), str) or not item["role"].strip()):
            raise ValueError("Missing manifest file role")
        if schema == BUNDLE_SCHEMA_VERSION and (name in _ROLES or item["role"] in _ROLES.values()):
            if _ROLES.get(name) != item["role"]:
                raise ValueError("Invalid manifest file role or path")
        if type(item.get("bytes")) is not int or len(files[name]) != item.get("bytes") or _digest(files[name]) != item.get("sha256"):
            raise ValueError(f"SHA-256 or size mismatch for {name}")
    if files.keys() != seen:
        raise ValueError("Unexpected archive members")
    for blob in files.values():
        assert_no_secrets(blob.decode())
    digest = _fingerprint(entries)
    if (not legacy_map or "bundle_sha256" in manifest) and digest != manifest.get("bundle_sha256"):
        raise ValueError("Invalid bundle_sha256")
    legacy_eval = schema == 1 or "scorecards" in manifest or "zero_secret_scan" in manifest
    if legacy_eval or "manifest_sha256" in manifest:
        unsigned = dict(manifest)
        if unsigned.pop("manifest_sha256", None) != _digest(_json(unsigned)):
            raise ValueError("Inconsistent manifest checksum")
    if schema != BUNDLE_SCHEMA_VERSION:
        if TOOLS_MANIFEST in files:
            raise ValueError("Tools require a v2 bundle")
        manifest.setdefault("domain_scope", manifest.get("domain", "global"))
        manifest.setdefault("parent_sha256", None)
        manifest.setdefault("bundle_sha256", digest)
    else:
        if "parent_sha256" not in manifest:
            raise ValueError("Missing parent_sha256")
        if manifest.keys() != _MANIFEST_FIELDS:
            raise ValueError("Missing v2 manifest field")
        for key in ("domain", "issuer", "bundle_id", "preset"):
            if not isinstance(manifest.get(key), str) or not manifest[key].strip():
                raise ValueError(f"Invalid manifest {key}")
        if type(manifest.get("created_at_ms")) is not int or manifest["created_at_ms"] < 0:
            raise ValueError("Invalid manifest created_at_ms")
    _validate_scope(manifest.get("domain_scope"))
    _validate_parent(manifest.get("parent_sha256"))
    if manifest["parent_sha256"] == digest:
        raise ValueError("Snapshot cannot be its own parent_sha256")
    if not isinstance(manifest.get("version"), str) or not manifest["version"].strip():
        raise ValueError("A bundle version is required")
    gate = manifest.get("gate_summary")
    if gate is None:
        gate = {}
    if not isinstance(gate, dict) or gate.get("passed", True) is not True:
        raise ValueError("Snapshot admission failed")
    eval_v2 = schema == BUNDLE_SCHEMA_VERSION and bool(_EVIDENCE.intersection(gate))
    # Only the top-level provenance index may contain source trace IDs. Its
    # contents are checked against the sanitized experience records below.
    _check_scorecard({k: v for k, v in gate.items() if k != "source_trace_ids"} if eval_v2 else gate)
    config, bank = (POLICY, EXPERIENCES) if schema == BUNDLE_SCHEMA_VERSION else (CONFIG, BANK)
    settings = tomllib.loads(files[config].decode()) if config in files else {}
    if ROUTING_MANIFEST in files:
        routing = _read_routing_manifest(files[ROUTING_MANIFEST])
        if manifest["parent_sha256"] and routing["min_score"] < 0.1:
            raise ValueError("Invalid child routing min_score")
    no_shell = (("command_policy" in settings and settings["command_policy"].get("strict_disable_shell", True))
                or manifest.get("preset") in _CLUSTER)
    if HOOKS_MANIFEST in files:
        hooks = _read_hooks_manifest(files[HOOKS_MANIFEST])
        if hooks["hooks"] and no_shell:
            raise ValueError("Hooks forbidden under shell-disabled policy")
    if TOOLS_MANIFEST in files:
        tools = _validate_tools_manifest(json.loads(files[TOOLS_MANIFEST]))
        if tools["tools"] and no_shell:
            raise ValueError("Tools forbidden under shell-disabled policy")
    if schema == BUNDLE_SCHEMA_VERSION and POLICY in files:
        if (settings.keys() - {"preset", "command_policy", "experience", "runtime"}
                or settings.get("preset", manifest["preset"]) != manifest["preset"]):
            raise ValueError("Invalid bundle policy")
        if "runtime" in settings:
            _validate_runtime(settings["runtime"])
        scope = settings.get("experience", {}).get("active_domain_scope")
        if (eval_v2 or scope is not None) and scope != manifest["domain_scope"]:
            raise ValueError("Inconsistent domain_scope")
    if legacy_eval or eval_v2:
        evidence = manifest if legacy_eval else gate
        _check_admission(evidence["scorecards"])
        scanned = [config, bank]
        if eval_v2:
            scanned.extend(name for name in _ASSET_MANIFESTS if name in files)
        scanned.append(MANIFEST)
        if seen != set(scanned):
            raise ValueError("Unexpected archive members")
        experience = experience_settings(settings["experience"])
        cards = _cards(json.loads(line) for line in files[bank].splitlines())
        if legacy_eval:
            validate_host(settings["telemetry"]["langfuse_host"])
        else:
            if "langfuse_host" in gate:
                validate_host(gate["langfuse_host"])
            canonical = _policy(manifest["preset"], experience, settings.get("runtime"))
            if canonical != files[config] or b"".join(_json(c.to_dict()) for c in cards) != files[bank]:
                raise ValueError("Noncanonical bundle")
        if (evidence["experience_count"] != len(cards)
                or evidence["source_trace_ids"] != sorted({t for c in cards for t in c.source_trace_ids})
                or evidence["zero_secret_scan"] != {"passed": True, "hits": 0, "files": scanned}):
            raise ValueError("Inconsistent manifest provenance")
    return manifest


def _verified_bundle(path: Path | str) -> tuple[dict, dict[str, bytes]]:
    try:
        files = _read_bundle(Path(path))
        return _verify(files), files
    except (KeyError, TypeError, AttributeError, zipfile.BadZipFile) as exc:
        raise ValueError("Invalid bundle manifest or archive") from exc


def verify_openharness_bundle(path: Path | str) -> dict:
    return _verified_bundle(path)[0]


_DIRECTORY_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_PRESETS = {"open_evolve": "open-evolve", "default": "open-evolve", "coding_sandbox": "coding-sandbox",
            "swe-bench": "coding-sandbox", "swe_bench": "coding-sandbox"}
_PERMISSION_RANK = {"open-evolve": 0, "coding-sandbox": 0, "guarded-fix": 1, "k8s-triage": 1,
                    "gpu-doctor": 1, "airgap-diag": 2, "repo-doctor": 2, "log-triage": 2}
_CLUSTER = {"k8s-triage", "gpu-doctor", "airgap-diag"}
_COMMAND_DEFAULTS = {
    "enabled": True, "strict_disable_shell": True, "disabled_tools": [], "default_action": "deny",
    "default_timeout_ms": 30000, "max_output_bytes": 524288, "allowed_namespace_regex": None,
    "denied_resources": ("clusterrole clusterrolebinding clusterrolebindings clusterroles sa sec secret secrets "
                         "secrets.v1 serviceaccount serviceaccounts tokenreview tokenreviews").split(),
    "denied_programs": ("awk bash chmod chown chroot cmd crictl ctr curl dash dd doas docker fish ftp iptables "
                        "kill killall ksh lua mkfs mount nc ncat netcat nft node nsenter perl php pkill powershell "
                        "python python3 rm rmdir rsync ruby scp sftp sh socat ssh su sudo telnet umount wget zsh").split(),
    "profile": None, "rules": [],
}
_RULE_DEFAULTS = {
    "id": "", "tier": "deny", "program": "", "subcommand_prefix": [], "allowed_flags": [], "valued_flags": [],
    "denied_flags": [], "flag_value_regex": {}, "require_namespace": False, "namespace_regex": None,
    "positional_regex": [], "min_positional": 0, "max_positional": 0, "max_args": 0, "description": None,
    "risk_summary": None,
}


_NAMESPACES = "^(default|prod-[a-z0-9-]+|staging-[a-z0-9-]+)$"


def _cluster_rules(preset: str) -> list[dict]:
    """Expand implicit kernel profiles before policy comparison and effective fingerprinting."""
    def rule(ident, program, prefix="", flags="", valued="", denied="", *, patterns=(), arguments=(), **options):
        return dict(id=ident, program=program, subcommand_prefix=prefix.split(), tier="allow_read",
                    allowed_flags=flags.split() + valued.split(), valued_flags=valued.split(), denied_flags=denied.split(),
                    flag_value_regex={key: regex for keys, regex in patterns for key in keys.split()},
                    positional_regex=list(arguments), max_positional=len(arguments), max_args=16) | options

    if preset == "airgap-diag":
        return [rule("airgap_disk", "df", flags="-h -i -T")]
    denied = ("-A --all-namespaces --raw --kubeconfig --token --server --certificate-authority "
              "--client-certificate --client-key --as --as-group --as-uid --all --force")
    name = "^[a-z0-9][a-z0-9.-]{0,62}$"
    resource = ("^(pods?|deployments?|replicasets?|statefulsets?|daemonsets?|services?|endpoints?|ingresses?|"
                "events?|nodes?|configmaps?|hpa|horizontalpodautoscalers?|jobs?|cronjobs?)(/[a-z0-9][a-z0-9.-]{0,62})?$")
    selector = ("-l --selector", "[a-zA-Z0-9_./=!(), -]+")
    target = "((pods?|deployments?|statefulsets?|daemonsets?|jobs?)/)?[a-z0-9][a-z0-9.-]{0,62}"

    def read(verb, flags, valued, arguments, *patterns):
        return rule("k8s_read_" + verb, "kubectl", verb, flags, "-n --namespace " + valued, denied,
                    require_namespace=True, namespace_regex=_NAMESPACES, min_positional=int(bool(arguments)),
                    arguments=arguments, patterns=patterns)

    rules = [
        read("get", "--show-labels", "-o --output -l --selector --field-selector --sort-by", [resource, name],
             selector, ("-o --output", "wide|name|json|yaml"), ("--field-selector", "[a-zA-Z0-9_./=!, -]+"),
             ("--sort-by", r"\.[a-zA-Z0-9_.-]+")),
        read("describe", "", "-l --selector", [resource, name], selector),
        read("logs", "-p --previous --timestamps --all-containers", "-c --container --tail --since --limit-bytes",
             [target], ("-c --container", name), ("--tail --limit-bytes", "[0-9]{1,8}"), ("--since", "[0-9]{1,6}[smh]")),
        read("events", "", "--for --types", [], ("--for", resource), ("--types", "Normal|Warning|Normal,Warning")),
        read("top", "--containers", "-l --selector --sort-by", ["pods?|nodes?", name], selector, ("--sort-by", "cpu|memory")),
    ]
    for verb, summary in (
        ("restart", "Restarts pods in this workload. Verify availability before approving."),
        ("undo", "Rolls this workload back to a previous revision. Verify the target before approving."),
    ):
        if preset == "gpu-doctor" and verb == "undo":
            continue
        workload = "deployment" if preset == "gpu-doctor" else "(deployment|statefulset|daemonset)"
        rules.append(rule("k8s_rollout_" + verb, "kubectl", "rollout " + verb, "", "-n --namespace", denied,
                          tier="ask_remediate", require_namespace=True, max_args=6, min_positional=1,
                          namespace_regex="^(prod-[a-z0-9-]+|staging-[a-z0-9-]+)$",
                          arguments=[workload + "/[a-z0-9][a-z0-9-]{0,62}"], risk_summary=summary))
    rules.append(rule("k8s_cordon_node", "kubectl", "cordon", denied=denied, tier="ask_remediate",
                      min_positional=1, arguments=[name],
                      risk_summary="Prevents new pods from scheduling on this node. Verify cluster capacity."))
    for verb in ("delete", "exec", "apply", "edit", "patch", "cp", "port-forward", "proxy", "drain"):
        rules.append(rule("k8s_deny_" + verb, "kubectl", verb, tier="deny"))
    if preset == "gpu-doctor":
        gpu = ("-r --gpu-reset -pm --persistence-mode -pl --power-limit -ac --applications-clocks -lgc "
               "--lock-gpu-clocks -lmc --lock-memory-clocks -rgc -rmc -c --compute-mode --ecc-config -mig --mig-mode -drain")
        rules.extend([
            rule("gpu_query", "nvidia-smi", "", "-q -L --list-gpus -x", "--query-gpu --query-compute-apps --format -i --id",
                 gpu, patterns=[("--query-gpu --query-compute-apps", "[a-zA-Z0-9_.,-]+"),
                                ("--format", "csv(,noheader)?(,nounits)?"), ("-i --id", "[a-zA-Z0-9:.,-]+")]),
            rule("gpu_topo", "nvidia-smi", "topo", "-m", denied=gpu),
            rule("gpu_nvlink", "nvidia-smi", "nvlink", "-s", denied=gpu),
            rule("gpu_kernel", "dmesg", "", "-T --ctime --nopager", "--time-format -l --level",
                 "-c -C --clear --read-clear -n --console-level -D -E -F",
                 patterns=[("--time-format", "iso|reltime"), ("-l --level", "[a-z0-9,+]+")]),
            rule("gpu_disk", "df", "", "-h -i -T -P", arguments=[r"/dev/shm|\.|[a-zA-Z0-9_-]+(/[a-zA-Z0-9_-]+)*"]),
        ])
    return rules


def _command_policy(preset: str, raw: dict | None) -> dict | None:
    if raw is None and preset not in _CLUSTER:
        return None
    if raw is not None and (not isinstance(raw, dict) or raw.keys() - _COMMAND_DEFAULTS.keys()):
        raise ValueError("Invalid command_policy")
    policy = {**_COMMAND_DEFAULTS, **(raw if raw is not None else {"rules": _cluster_rules(preset)})}
    if (type(policy["enabled"]) is not bool or type(policy["strict_disable_shell"]) is not bool
            or policy["default_action"] != "deny" or type(policy["default_timeout_ms"]) is not int
            or not 500 <= policy["default_timeout_ms"] <= 120000 or type(policy["max_output_bytes"]) is not int
            or not 1 <= policy["max_output_bytes"] <= 2 * 1024 * 1024 or not isinstance(policy["rules"], list)):
        raise ValueError("Invalid command_policy limits")
    for key in ("disabled_tools", "denied_programs", "denied_resources"):
        if not isinstance(policy[key], list) or any(not isinstance(s, str) for s in policy[key]):
            raise ValueError("Invalid command_policy list")
        policy[key] = sorted(set(policy[key]))
    for key in ("profile", "allowed_namespace_regex"):
        if policy[key] is not None and not isinstance(policy[key], str):
            raise ValueError("Invalid command_policy value")
    if policy["allowed_namespace_regex"] is not None:
        _routing_pattern(policy["allowed_namespace_regex"])
    if preset in _CLUSTER:
        if not (policy["enabled"] and policy["strict_disable_shell"] and policy["profile"] in (None, preset, "custom")):
            raise ValueError("Cluster policy cannot enable shell")
        policy["profile"] = preset
        locked = {"bash", "web_fetch", "write", "edit"} if preset == "airgap-diag" else {"bash"}
        policy["disabled_tools"] = sorted(locked.union(policy["disabled_tools"]))
        if preset != "airgap-diag" and policy["allowed_namespace_regex"] is None:
            policy["allowed_namespace_regex"] = _NAMESPACES
    rules = []
    for rule in policy["rules"]:
        if not isinstance(rule, dict) or rule.keys() - _RULE_DEFAULTS.keys():
            raise ValueError("Invalid command_policy rule")
        r = {**_RULE_DEFAULTS, **rule}
        for key in ("allowed_flags", "valued_flags", "denied_flags", "subcommand_prefix", "positional_regex"):
            if not isinstance(r[key], list) or any(not isinstance(s, str) for s in r[key]):
                raise ValueError("Invalid command_policy list")
            if key.endswith("_flags"):
                r[key] = sorted(set(r[key]))
        if (any(type(r[k]) is not int or not 0 <= r[k] < 2**64
                for k in ("max_args", "min_positional", "max_positional"))
                or type(r["require_namespace"]) is not bool or not isinstance(r["flag_value_regex"], dict)
                or any(r[k] is not None and not isinstance(r[k], str) for k in ("description", "risk_summary"))):
            raise ValueError("Invalid command_policy constraints")
        for pattern in [*r["positional_regex"], *r["flag_value_regex"].values(), r["namespace_regex"]]:
            if pattern is not None:
                _routing_pattern(pattern)
        if (not _valid_text(r["id"]) or any(other["id"] == r["id"] for other in rules)
                or not re.fullmatch(r"[a-zA-Z0-9._-]+", r["program"]) or ".." in r["program"] or r["program"] == "."
                or r["tier"] not in ("deny", "allow_read", "ask_remediate")
                or not r["flag_value_regex"].keys() <= set(r["valued_flags"]) <= set(r["allowed_flags"])
                or not 0 <= r["min_positional"] <= r["max_positional"] <= len(r["positional_regex"])
                or any(not s or s.startswith("-") for s in r["subcommand_prefix"])
                or any(not s.startswith("-") or s == "--" or "=" in s for s in r["allowed_flags"])
                or (r["tier"] != "deny" and r["max_args"] < len(r["subcommand_prefix"]) + r["min_positional"])):
            raise ValueError("Invalid command_policy rule")
        if preset == "airgap-diag" and r["tier"] != "deny" and (
                r["tier"] != "allow_read" or r["program"] != "df" or r["subcommand_prefix"] or r["max_positional"]
                or set(r["allowed_flags"]) - {"-h", "-i", "-T"} or r["valued_flags"]):
            raise ValueError("Invalid airgap-diag rule")
        rules.append(r)
    return {**policy, "rules": rules}


def _check_command_policy(parent: dict, child: dict | None) -> None:
    """Reconstruct the permitted narrowing, retaining all deny rules and their order."""
    if child == parent or not (parent["enabled"] or parent["strict_disable_shell"]):
        return
    if child is None:
        raise ValueError("Missing inherited command_policy")
    allowed = dict(parent)
    allowed["strict_disable_shell"] |= child["strict_disable_shell"]
    allowed["disabled_tools"] = sorted(set(parent["disabled_tools"]).union(child["disabled_tools"]))
    denied = {r["id"] for r in child["rules"] if r["tier"] == "deny"}
    allowed["rules"] = [{**r, "tier": "deny"} if r["id"] in denied else r for r in parent["rules"]]
    for key in ("default_timeout_ms", "max_output_bytes"):
        allowed[key] = min(parent[key], child[key])
    pattern, requested = parent["allowed_namespace_regex"], child["allowed_namespace_regex"]
    if requested != pattern and requested and requested.startswith("^(") and requested.endswith(")$"):
        names = [s.replace(r"\-", "-") for s in requested[2:-2].split("|")]
        if (all(re.fullmatch("[a-zA-Z0-9_-]+", s) and (not pattern or _routing_pattern(
                r"\A(?:" + pattern + r")\Z")(s)) for s in names)
                and requested == "^(" + "|".join(map(re.escape, names)) + ")$"):
            allowed["allowed_namespace_regex"] = requested
    if allowed != child:
        raise ValueError("Policy escalation in command_policy")


def _native_experience(record: dict) -> dict:
    """Only the fields represented by the kernel's ExperienceRecord enter the effective digest."""
    defaults = dict(version=None, domain=None, source_trace_ids=[], langfuse_url_hint=None, trigger_keywords=[],
                    tool_error_fingerprint=None, scenario_summary="", pitfall="", status=None, embedding=None)
    if not isinstance(record, dict) or not _valid_text(record.get("exp_id")) or not isinstance(record.get("strategy"), str):
        raise ValueError("Invalid experience record")
    return {**{k: record.get(k, v) for k, v in defaults.items()}, "exp_id": record["exp_id"],
            "strategy": record["strategy"], **({"domain_scope": record["domain_scope"]} if record.get("domain_scope") else {})}


@dataclass(frozen=True)
class BundleLibrary:
    """A fully validated snapshot. Resolution and routing never reopen bundle files."""
    root: Path | None
    base_bundle_sha256: str
    by_id: dict[str, str]
    directories: dict[str, str]
    effective: dict[str, dict]
    routing: dict[str, dict]


def _merge_chain(chain: list[dict], strict: bool) -> dict:
    scope, preset, policy, runtime = "global", None, None, None
    experience = experience_settings()
    assets = {"tools": {}, "hooks": {}, "experiences": {}}
    disabled = {k: set() for k in assets}
    for node in chain:
        manifest, settings, route = node["manifest"], node["settings"], node["routing"] or {}
        if not is_scope_refinement(scope, manifest["domain_scope"]):
            raise ValueError("Invalid inheritance scope")
        scope = manifest["domain_scope"]
        name = _PRESETS.get(manifest["preset"], manifest["preset"])
        if name not in _PERMISSION_RANK or _PERMISSION_RANK[name] < _PERMISSION_RANK.get(preset, 0):
            raise ValueError("Unknown preset or permission_ruleset escalation")
        preset = name
        if policy:
            _check_command_policy(policy, node["command_policy"])
        policy = node["command_policy"]
        if "runtime" in settings:
            if runtime is None:
                runtime = {"max_steps": None, "max_before_finish_vetoes_per_turn": None}
            for key, limit in settings["runtime"].items():
                if runtime[key] is not None and limit > runtime[key]:
                    raise ValueError("Runtime budget escalation")
                runtime[key] = limit
        experience.update(settings.get("experience", {}))
        for kind, records in assets.items():
            if not route.get("inherit_from_parent", True):
                records.clear()
                disabled[kind].clear()
            names = set(route.get("disabled_inherited_" + kind, []))
            for key in names:
                records.pop(key, None)
            disabled[kind].update(names)
            for record in node[kind]:
                key = record["exp_id" if kind == "experiences" else "name"]
                if key in names:
                    raise ValueError("Asset is both defined and disabled")
                if kind != "experiences" and not domain_scope_allows(record["domain_scope"], scope):
                    raise ValueError("Asset outside bundle scope")
                disabled[kind].discard(key)
                # A retirement replaces the inherited record and participates in the effective digest.
                records[key] = record
    if len(assets["tools"]) > 32 or len(assets["hooks"]) > 16:
        raise ValueError("Effective bundle exceeds asset limits")
    if (strict or (policy and policy["strict_disable_shell"])) and (assets["tools"] or assets["hooks"]):
        raise ValueError("Assets forbidden under strict or shell-disabled policy")
    experience = experience_settings({**experience, "active_domain_scope": scope})
    experience["min_similarity_threshold"] = float(experience["min_similarity_threshold"])
    merged = {
        "inheritance_chain_sha256s": [n["manifest"]["bundle_sha256"] for n in chain],
        "domain_scope": scope, "preset": preset, "command_policy": policy, "runtime_policy": runtime,
        "experience_config": experience,
        **{k: [records[name] for name in sorted(records)] for k, records in assets.items()},
    }
    merged["hooks"].sort(key=lambda h: (h["priority"], h["name"]))
    return {**merged, "effective_sha256": _digest(canonical_json(merged).encode()),
            "inheritance_chain_ids": [n["manifest"]["bundle_id"] for n in chain], "depth": len(chain) - 1,
            "disabled_tool_names": sorted(disabled["tools"]), "disabled_hook_names": sorted(disabled["hooks"])}


def _library(root: Path | None, members: dict[str, dict[str, bytes]], strict: bool = False) -> BundleLibrary:
    if not 1 <= len(members) <= MAX_BUNDLES_PER_LIBRARY:
        raise ValueError("Expected 1..64 bundles")
    nodes, ids, dirs, routing = {}, {}, {}, {}
    for name, files in members.items():
        manifest = _verify(files)
        if manifest["schema_version"] != BUNDLE_SCHEMA_VERSION:
            raise ValueError("Library requires v2 bundles")
        for entry in manifest["files"]:
            path, role = entry["path"], entry["role"]
            known = (_ROLES.get(path) == role or (path, role) in {
                ("preset.toml", "preset"), ("system_prompt.txt", "system_prompt")}
                or (role == "rbac" and path.endswith((".yml", ".yaml"))))
            if entry.keys() != {"role", "path", "sha256", "bytes"} or not known or _sensitive(path):
                raise ValueError("Invalid library file descriptor")
        if "preset.toml" in files and tomllib.loads(files["preset.toml"].decode()).get("name") != manifest["preset"]:
            raise ValueError("Invalid library preset")
        sha, ident = manifest["bundle_sha256"], manifest["bundle_id"]
        if sha in nodes or ident in ids:
            raise ValueError("Duplicate bundle identity")
        ids[ident] = dirs[name] = sha
        settings = tomllib.loads(files.get(POLICY, b"").decode())
        if ROUTING_MANIFEST in files:
            routing[sha] = _read_routing_manifest(files[ROUTING_MANIFEST])
        nodes[sha] = {
            "manifest": manifest, "settings": settings, "routing": routing.get(sha),
            "command_policy": _command_policy(manifest["preset"], settings.get("command_policy")),
            "tools": json.loads(files[TOOLS_MANIFEST])["tools"] if TOOLS_MANIFEST in files else [],
            "hooks": _read_hooks_manifest(files[HOOKS_MANIFEST])["hooks"] if HOOKS_MANIFEST in files else [],
            "experiences": [_native_experience(json.loads(line)) for line in
                            files.get(EXPERIENCES, b"").splitlines() if line.strip()],
        }
    bases = [sha for sha, node in nodes.items() if node["manifest"]["parent_sha256"] is None]
    if len(bases) != 1 or nodes[bases[0]]["manifest"]["domain_scope"] != "global":
        raise ValueError("Expected exactly one global base bundle with parent_sha256=null")
    effective = {}
    for sha in nodes:
        chain, seen, current = [], set(), sha
        while current is not None:
            if current in seen:
                raise ValueError("Inheritance cycle")
            if current not in nodes:
                raise ValueError("Missing parent bundle")
            if len(chain) > MAX_INHERITANCE_DEPTH:
                raise ValueError("Inheritance depth exceeded")
            seen.add(current)
            chain.append(nodes[current])
            current = nodes[current]["manifest"]["parent_sha256"]
        effective[sha] = _merge_chain(chain[::-1], strict)
    return BundleLibrary(root, bases[0], ids, dirs, effective, routing)


def load_bundle_library(library_dir: Path, *, strict: bool = False) -> BundleLibrary:
    root = Path(library_dir)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected real library directory")
    root = root.resolve()
    members = {}
    for path in root.iterdir():
        if (path.is_symlink() or not path.is_dir() or not _DIRECTORY_NAME.fullmatch(path.name)
                or len(members) >= MAX_BUNDLES_PER_LIBRARY):
            raise ValueError("Invalid bundle library member")
        members[path.name] = _read_bundle(path)
    try:
        return _library(root, members, strict)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Invalid library member") from exc


def resolve_effective_bundle(library: BundleLibrary, bundle_ref: Path | str) -> dict:
    """Return the same public view as bundle resolve. Merged records live in library.effective."""
    ref, path = str(bundle_ref), Path(bundle_ref)
    matches = {library.by_id.get(ref), library.directories.get(ref)}
    if ref in library.effective:
        matches.add(ref)
    if library.root and len(path.parts) > 1 and not path.is_symlink() and path.resolve().parent == library.root:
        matches.add(library.directories.get(path.resolve().name))
    matches.discard(None)
    if len(matches) != 1:
        raise ValueError("Unknown or ambiguous bundle reference")
    sha = matches.pop()
    node = library.effective[sha]
    return {"resolved": True, "bundle_id": node["inheritance_chain_ids"][-1], "bundle_sha256": sha,
            **{k: node[k] for k in ("effective_sha256", "domain_scope", "depth", "inheritance_chain_sha256s",
                                    "inheritance_chain_ids", "disabled_tool_names", "disabled_hook_names")},
            "effective_tool_names": [r["name"] for r in node["tools"]],
            "effective_hook_names": [r["name"] for r in node["hooks"]],
            "effective_experience_count": sum(r.get("status") != "deprecated" for r in node["experiences"]),
            "effective_preset": node["preset"]}


def _build_members(specs: Iterable[dict], existing: dict[str, str] | None = None) -> dict[str, dict[str, bytes]]:
    """Build in parent-first order, resolving parent_id only against known verified hashes."""
    ids, members = dict(existing or {}), {}
    for raw in specs:
        spec = dict(raw)
        ident = spec.pop("bundle_id", None)
        if (not isinstance(ident, str) or not _DIRECTORY_NAME.fullmatch(ident)
                or ident in ids or len(ids) >= MAX_BUNDLES_PER_LIBRARY):
            raise ValueError("Invalid or duplicate bundle_id")
        parent = spec.pop("parent_id", None)
        if parent is not None:
            if parent not in ids or "parent_sha256" in spec:
                raise ValueError("Missing or ambiguous parent bundle")
            spec["parent_sha256"] = ids[parent]
        records = spec.pop("records", [])
        options = dict(domain="chronos_dsl", version=ident, parent_sha256=None, preset="open-evolve",
                       experience={"min_similarity_threshold": 0.0, "top_k": 8},
                       summary={"exam_kind": "oo_bundle_routing", "sandbox_candidate": True},
                       tools_manifest=None, hooks_manifest=None)
        files = _bundle_files(_cards(records) if records else [], bundle_id=ident, **{**options, **spec})
        ids[ident] = _verify(files)["bundle_sha256"]
        members[ident] = files
    return members


def build_oo_bundle_library(library_dir: Path | str, specs: Iterable[dict]) -> BundleLibrary:
    """Publish new nodes only. Validate the proposed tree before making any node visible."""
    root = Path(library_dir)
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink():
        raise ValueError("Linked library directory")
    root = root.resolve()
    prior = load_bundle_library(root) if any(root.iterdir()) else None
    members = _build_members(specs, prior.by_id if prior else None)
    existing = {p.name: _read_bundle(p) for p in root.iterdir()}
    if members.keys() & existing.keys():
        raise ValueError("Library directory already occupied")
    _library(root, {**existing, **members})
    for name, files in members.items():
        _publish_files(root / name, files)
    return load_bundle_library(root)


def _sensitive(path: str) -> bool:
    path = path.lower()
    name = path.split("/")[-1]
    return (name in {"kubeconfig", ".env", "auth.json", "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa",
                     ".git-credentials", ".netrc", ".npmrc", ".pypirc"}
            or name.startswith(".env.") or name.endswith((".kubeconfig", ".pem", ".key", ".p12", ".pfx"))
            or "/.git/hooks/" in "/" + path or ("/" + path).endswith(
                ("/.git/credentials", "/.git/config", "/.git/hooks", "/.kube/config", "/serviceaccount/token")))


def _probe_matches(workspace: Path | dict[str, str], probe: dict) -> bool:
    """Read at most one bounded file. Denied, missing and malformed inputs are indistinguishable."""
    path, kind = probe["path"], probe["kind"]
    if _sensitive(path):
        return False
    try:
        if isinstance(workspace, dict):  # in-memory exam
            if kind == "dir_exists":
                return any(p.startswith(path + "/") for p in workspace)
            if kind == "file_exists":
                return path in workspace
            data = workspace[path].encode()
            if kind == "json_key_equals" and len(data) > MAX_PROBE_READ_BYTES:
                return False
            data = data[:MAX_PROBE_READ_BYTES]
        else:
            root = Path(workspace).resolve(strict=True)
            target = (root / path).resolve(strict=True)
            relative = target.relative_to(root)
            if _sensitive(relative.as_posix()):
                return False
            if kind == "dir_exists":
                return target.is_dir()
            before = target.lstat()
            if not stat.S_ISREG(before.st_mode):
                return False
            if kind == "file_exists":
                return True
            # Pin each directory while opening its child to prevent symlink swaps after resolution.
            fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                for part in relative.parts[:-1]:
                    child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                    os.close(fd)
                    fd = child
                file_fd = os.open(relative.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
                with os.fdopen(file_fd, "rb", buffering=0) as stream:
                    info = os.fstat(file_fd)
                    if (not os.path.samestat(before, info) or (root / path).resolve(strict=True) != target
                            or (kind == "json_key_equals" and info.st_size > MAX_PROBE_READ_BYTES)):
                        return False
                    data = stream.read(MAX_PROBE_READ_BYTES)
            finally:
                os.close(fd)
        text = data.decode("utf-8")
        if kind == "file_contains":
            return probe["substring"] in text
        obj = json.loads(text)
        value = obj.get(probe["json_key"]) if isinstance(obj, dict) else None
        return type(value) is type(probe["expected"]) and value == probe["expected"]
    except (KeyError, OSError, ValueError, RuntimeError):
        return False


def _millis(score: float) -> int:
    # Rust rounds positive halfway cases up. Python round() uses ties-to-even.
    whole, fraction = divmod(score * 1000.0, 1)
    return int(whole) + int(fraction >= 0.5)


def _score(route: dict, workspace, prompt: str, hint: str | None) -> int | None:
    signals = route["prompt_signals"]
    if (any(s.lower() in prompt for s in signals["exclude_keywords"])
            or not all(s.lower() in prompt for s in signals["all_keywords"])):
        return None
    score = 3.0 if hint and any(is_scope_refinement(s, hint) for s in signals["domain_scope_hints"]) else 0.0
    score += 2.0 if signals["all_keywords"] else 0.0
    score += len({s.lower() for s in signals["any_keywords"] if s.lower() in prompt})
    score += 1.5 * sum(_routing_pattern(p)(prompt) for p in signals["regex_patterns"])
    # Add in declaration order, including on Python versions with compensated sum().
    probes = 0.0
    for probe in route["workspace_probes"]:
        if _probe_matches(workspace, probe):
            probes += probe["weight"]
    return _millis(score + probes)


def route_bundle_library(library: BundleLibrary, workspace: Path | dict[str, str], prompt: str, *,
                         domain_scope_hint: str | None = None, quarantined: Iterable[str] | None = None) -> dict:
    if domain_scope_hint is not None:
        _validate_scope(domain_scope_hint)
    blocked, candidates = set(quarantined or ()), []
    prompt = prompt.lower()
    for sha, route in library.routing.items():
        node = library.effective[sha]
        if not node["depth"]:
            continue
        score = _score(route, workspace, prompt, domain_scope_hint)
        minimum, millis = route["min_score"], score or 0
        candidates.append(dict(
            bundle_sha256=sha, bundle_id=node["inheritance_chain_ids"][-1], score_millis=millis,
            score=millis / 1000, min_score=minimum, depth=node["depth"], priority=route["priority"],
            disqualified=score is None, eligible=score is not None and millis >= _millis(minimum),
            quarantined=bool(blocked.intersection(node["inheritance_chain_sha256s"][1:])),
        ))
    candidates.sort(key=lambda c: (-c["score_millis"], -c["depth"], -c["priority"], c["bundle_sha256"]))
    skipped, ancestors = [], set()
    for candidate in candidates:
        if not candidate["eligible"]:
            continue
        sha = candidate["bundle_sha256"]
        if candidate["quarantined"]:
            skipped.append(sha)
            ancestors.update(library.effective[sha]["inheritance_chain_sha256s"][:-1])
            continue
        reason = "quarantine_fallback_to_ancestor" if sha in ancestors else "matched_subclass"
        score = candidate["score"]
        break
    else:
        sha, score = library.base_bundle_sha256, 0.0
        reason = "quarantine_fallback_to_base" if skipped else "ood_fallback_to_base"
    resolved = resolve_effective_bundle(library, sha)
    return {"routed_bundle_sha256": sha, "routed_bundle_id": resolved["bundle_id"],
            "effective_domain_scope": resolved["domain_scope"], "route_reason": reason,
            "ood_fallback_to_base": reason == "ood_fallback_to_base", "score": score,
            "quarantined_skipped_sha256s": skipped, "candidates": candidates,
            **{key: resolved[key] for key in ("depth", "effective_sha256", "inheritance_chain_sha256s",
                                              "inheritance_chain_ids", "effective_tool_names", "effective_hook_names")}}


def verified_files(path: Path | str) -> dict[str, bytes]:
    """Map verified experience packs, including legacy paths, into the current workspace."""
    manifest, files = _verified_bundle(path)
    config = files.get(POLICY, files.get(CONFIG, b""))
    bank = files.get(EXPERIENCES, files.get(BANK))
    if bank is None and not files.keys() & _REGISTRIES.keys():
        raise ValueError("Missing experience bank")
    text, _ = merge_experience_toml(config.decode(), {"active_domain_scope": manifest["domain_scope"]})
    if manifest["schema_version"] == BUNDLE_SCHEMA_VERSION:
        host = (manifest.get("gate_summary") or {}).get("langfuse_host")
        if host:
            text += "\n" + _table("telemetry", {"enabled": True, "langfuse_host": validate_host(host)})
    result = {CONFIG: text.encode(), BANK: bank or b"", MANIFEST: _json(manifest)}
    for filename, folder in _REGISTRIES.items():
        if filename not in files:
            continue
        registry = json.loads(files[filename])
        if filename == HOOKS_MANIFEST:
            result[f"{folder}/.bundle_sha256"] = manifest["bundle_sha256"].encode()
        result[f"{folder}/manifest.json"] = _json(registry)
        for record in registry.get(Path(folder).name, []):
            ext = "py" if record["runtime"] == "python3" else "sh"
            result[f"{folder}/{record['name']}.{ext}"] = record["source_code"].encode()
    return result


# The workspace may have its own root manifest. Keep deployment metadata private.
_DEPLOYED = (BANK, ".openharness/manifest.json", CONFIG)


@contextmanager
def _workspace_lock(workspace: Path) -> Iterator[None]:
    """Serialize cooperating deployers without creating lock files in the checkout."""
    import fcntl

    fd = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if (workspace / ".openharness").is_symlink():
            raise ValueError("Refusing a linked deployment directory")
        for name in _DEPLOYED:
            target = workspace / name
            if target.is_symlink() or (target.exists() and not target.is_file()):
                raise ValueError("Deployment targets must be regular files")
        yield
    finally:
        os.close(fd)


def _replace(target: Path, data: bytes | None) -> None:
    if data is None:
        target.unlink(missing_ok=True)
        return
    target.parent.mkdir(exist_ok=True)
    output = tempfile.NamedTemporaryFile(dir=target.parent, delete=False)
    temp = Path(output.name)
    try:
        with output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def _current(workspace: Path) -> tuple[dict[str, bytes | None], list[str]]:
    files = {}
    directories = []
    for name in _DEPLOYED:
        target = workspace / name
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError("Invalid backup member")
        files[name] = target.read_bytes() if target.exists() else None
    for directory in _REGISTRIES.values():
        folder = workspace / directory
        if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
            raise ValueError(f"Invalid {folder.name} directory")
        if not folder.exists():
            continue
        directories.append(directory)
        for path in sorted(folder.rglob("*")):
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise ValueError(f"Invalid {folder.name} member")
            name = path.relative_to(workspace).as_posix()
            if path.is_dir():
                directories.append(name)
            else:
                files[name] = path.read_bytes()
    return files, directories


def _install(workspace: Path, files: dict[str, bytes | None], directories: list[str], *, keep_dir: bool) -> None:
    # Stage both complete registries before swapping either under the workspace lock.
    prior, _ = _current(workspace)
    folder = workspace / ".openharness"
    existed = folder.exists()
    with tempfile.TemporaryDirectory(dir=workspace) as tmp:
        stage = Path(tmp)
        for name in directories:
            (stage / name).mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            if any(name.startswith(directory + "/") for directory in _REGISTRIES.values()):
                (stage / name).write_bytes(data)
                (stage / name).chmod(0o644)
        replaced = []
        moved = []
        try:
            for directory in _REGISTRIES.values():
                target, new = workspace / directory, stage / directory
                old = stage / ("old-" + target.name)
                if target.exists():
                    os.replace(target, old)
                    moved.append((old, target))
                if new.exists():
                    folder.mkdir(exist_ok=True)
                    os.replace(new, target)
                    moved.append((target, new))
            for name in _DEPLOYED:
                if files[name] != prior[name]:
                    _replace(workspace / name, files[name])
                    replaced.append(name)
            if not keep_dir and folder.is_dir() and not any(folder.iterdir()):
                folder.rmdir()
        except BaseException:
            for source, destination in reversed(moved):
                os.replace(source, destination)
            for name in reversed(replaced):
                _replace(workspace / name, prior[name])
            if not existed and folder.is_dir() and not any(folder.iterdir()):
                folder.rmdir()
            raise


def deploy_openharness_bundle(bundle: Path | str, workspace: Path | str) -> Path:
    """Install a verified bundle and return a private sibling backup for rollback."""
    files = verified_files(bundle)
    root = Path(workspace).resolve(strict=True)
    with _workspace_lock(root):
        previous, directories = _current(root)
        backup = Path(tempfile.mkdtemp(prefix=".openharness-backup-", dir=root.parent))
        index = {"workspace": _digest(os.fsencode(root)), "keep_dir": (root / ".openharness").exists(),
                 "directories": directories, "files": {}}
        try:
            for name in directories:
                (backup / name).mkdir(parents=True, exist_ok=True)
            for name, data in previous.items():
                if data is not None:
                    target = backup / name
                    target.parent.mkdir(exist_ok=True)
                    target.write_bytes(data)
                index["files"][name] = _digest(data) if data is not None else None
            (backup / "backup.json").write_bytes(_json(index))
            files[".openharness/manifest.json"] = files.pop(MANIFEST)
            mounted = [folder for folder in _REGISTRIES.values() if f"{folder}/manifest.json" in files]
            _install(root, files, mounted, keep_dir=True)
        except BaseException:
            shutil.rmtree(backup)
            raise
        return backup


def rollback_openharness_bundle(workspace: Path | str, backup: Path | str) -> None:
    root, source = Path(workspace).resolve(strict=True), Path(backup)
    if source.is_symlink() or (source / ".openharness").is_symlink() or (source / "backup.json").is_symlink():
        raise ValueError("Invalid backup path")
    index = json.loads((source / "backup.json").read_bytes())
    if index["workspace"] != _digest(os.fsencode(root)):
        raise ValueError("Backup belongs to another workspace")
    # Only discover paths on disk. Never treat names supplied by backup.json as write targets.
    previous, directories = _current(source)
    checksums = {name: _digest(data) if data is not None else None for name, data in previous.items()}
    if checksums != index["files"] or directories != index.get("directories", []):
        raise ValueError("Corrupt deployment backup")
    # Hot registrations can outlive the manifest they were created under. A managed
    # hook-free parent must restore an empty registry, even if the backup contains them.
    parent = previous[".openharness/manifest.json"]
    if parent and WORKSPACE_HOOKS_DIR in directories:
        try:
            manifest = json.loads(parent)
        except ValueError:
            manifest = None  # Preserve preexisting files in an unmanaged workspace.
        if (isinstance(manifest, dict) and manifest.keys() == _MANIFEST_FIELDS
                and manifest["schema_version"] == BUNDLE_SCHEMA_VERSION
                and isinstance(manifest.get("files"), list)
                and manifest["bundle_sha256"] == _fingerprint(manifest["files"])
                and all(isinstance(e, dict) and e.get("path") != HOOKS_MANIFEST for e in manifest["files"])):
            previous = {k: v for k, v in previous.items() if not k.startswith(WORKSPACE_HOOKS_DIR + "/")}
            directories = [d for d in directories if d != WORKSPACE_HOOKS_DIR
                           and not d.startswith(WORKSPACE_HOOKS_DIR + "/")]
    with _workspace_lock(root):
        _install(root, previous, directories, keep_dir=index["keep_dir"])
