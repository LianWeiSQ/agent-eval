"""Export, audit and deploy OpenHarness experience and synthesized tool bundles."""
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
_ROLES = {POLICY: "policy", EXPERIENCES: "experiences", TOOLS_MANIFEST: "tools_manifest"}
_TOOL_FIELDS = {
    "name", "description", "runtime", "domain_scope", "args_schema", "self_test_cmd",
    "source_code", "source_sha256", "created_at_ms", "verified_self_test",
}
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


def _policy(preset: str, settings: dict) -> bytes:
    return (f"preset = {json.dumps(preset)}\n\n" + _table("experience", settings)).encode()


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
                or name in names or tool["runtime"] not in ("python3", "sh")
                or not isinstance(schema, dict) or schema.get("type") != "object"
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
    tools_manifest: dict | None = None,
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
                         tools_manifest=tools_manifest, bundle_id=bundle_id, archive=archive)


def export_exam_snapshot(output_path: Path, records: list[dict], *, domain_scope: str, version: str,
                         parent_sha256: str | None, tools_manifest: dict | None, exam_kind: str) -> Path:
    """Local candidates use the native v2 shape. They carry no Dev or Hard-Holdout admission claim."""
    _validate_scope(domain_scope)
    _validate_parent(parent_sha256)
    return _write_bundle(output_path, _cards(records) if records else [], version=version,
                         domain="chronos_dsl", domain_scope=domain_scope, parent_sha256=parent_sha256,
                         preset="open-evolve", experience={"min_similarity_threshold": 0.0, "top_k": 8},
                         summary={"exam_kind": exam_kind, "sandbox_candidate": True}, tools_manifest=tools_manifest)


def _write_bundle(output_path: Path | str, cards: list[ExperienceRecord], *, version: str, domain: str,
                  domain_scope: str, parent_sha256: str | None, preset: str, experience: dict | None,
                  summary: dict, tools_manifest: dict | None, bundle_id: str | None = None, archive: bool = False) -> Path:
    settings = experience_settings({**(experience or {}), "active_domain_scope": domain_scope})
    files = {
        POLICY: _policy(preset, settings),
        EXPERIENCES: b"".join(_json(c.to_dict()) for c in cards),
    }
    if tools_manifest is not None:
        files[TOOLS_MANIFEST] = _json(_validate_tools_manifest(tools_manifest))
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
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / dest.name
        if archive or dest.suffix == ".zip":
            with zipfile.ZipFile(staged, "w", compression=zipfile.ZIP_DEFLATED) as stream:
                for name, data in files.items():
                    stream.writestr(name, data)
        else:
            for name, data in files.items():
                target = staged / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                if name == TOOLS_MANIFEST:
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
        if sum(p.stat().st_size for p in paths) > _MAX_BYTES:
            raise ValueError("Oversized bundle directory")
        return {p.relative_to(path).as_posix(): p.read_bytes() for p in paths}
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if (len(set(archive.namelist())) != len(members)
                or sum(info.file_size for info in members) > _MAX_BYTES
                or any(stat.S_ISLNK(info.external_attr >> 16)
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
    if TOOLS_MANIFEST in files:
        tools = _validate_tools_manifest(json.loads(files[TOOLS_MANIFEST]))
        if tools["tools"] and settings.get("command_policy", {}).get("strict_disable_shell"):
            raise ValueError("Tools forbidden under shell-disabled policy")
    if schema == BUNDLE_SCHEMA_VERSION and POLICY in files:
        if settings.keys() - {"preset", "command_policy", "experience"} or settings.get("preset") != manifest["preset"]:
            raise ValueError("Invalid bundle policy")
        scope = settings.get("experience", {}).get("active_domain_scope")
        if (eval_v2 or scope is not None) and scope != manifest["domain_scope"]:
            raise ValueError("Inconsistent domain_scope")
    if legacy_eval or eval_v2:
        evidence = manifest if legacy_eval else gate
        _check_admission(evidence["scorecards"])
        scanned = [config, bank]
        if eval_v2 and TOOLS_MANIFEST in files:
            scanned.append(TOOLS_MANIFEST)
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
            canonical = _policy(manifest["preset"], experience)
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


def verified_files(path: Path | str) -> dict[str, bytes]:
    """Map verified experience packs, including legacy paths, into the current workspace."""
    manifest, files = _verified_bundle(path)
    config = files.get(POLICY, files.get(CONFIG, b""))
    bank = files.get(EXPERIENCES, files.get(BANK))
    if bank is None and TOOLS_MANIFEST not in files:
        raise ValueError("Missing experience bank")
    text, _ = merge_experience_toml(config.decode(), {"active_domain_scope": manifest["domain_scope"]})
    if manifest["schema_version"] == BUNDLE_SCHEMA_VERSION:
        host = (manifest.get("gate_summary") or {}).get("langfuse_host")
        if host:
            text += "\n" + _table("telemetry", {"enabled": True, "langfuse_host": validate_host(host)})
    result = {CONFIG: text.encode(), BANK: bank or b"", MANIFEST: _json(manifest)}
    if TOOLS_MANIFEST in files:
        tools = json.loads(files[TOOLS_MANIFEST])
        result[f"{WORKSPACE_TOOLS_DIR}/manifest.json"] = _json(tools)
        for tool in tools["tools"]:
            ext = "py" if tool["runtime"] == "python3" else "sh"
            result[f"{WORKSPACE_TOOLS_DIR}/{tool['name']}.{ext}"] = tool["source_code"].encode()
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
    tools = workspace / WORKSPACE_TOOLS_DIR
    if tools.is_symlink() or (tools.exists() and not tools.is_dir()):
        raise ValueError("Invalid tools directory")
    if tools.exists():
        directories.append(WORKSPACE_TOOLS_DIR)
        for path in sorted(tools.rglob("*")):
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise ValueError("Invalid tools member")
            name = path.relative_to(workspace).as_posix()
            if path.is_dir():
                directories.append(name)
            else:
                files[name] = path.read_bytes()
    return files, directories


def _install(workspace: Path, files: dict[str, bytes | None], directories: list[str], *, keep_dir: bool) -> None:
    # Stage a complete registry so no reader can see a mix of old and new scripts.
    prior, _ = _current(workspace)
    folder = workspace / ".openharness"
    tools = workspace / WORKSPACE_TOOLS_DIR
    existed = folder.exists()
    with tempfile.TemporaryDirectory(dir=workspace) as tmp:
        stage = Path(tmp)
        old, new = stage / "old", stage / WORKSPACE_TOOLS_DIR
        for name in directories:
            (stage / name).mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            if name.startswith(WORKSPACE_TOOLS_DIR + "/"):
                (stage / name).write_bytes(data)
                (stage / name).chmod(0o644)
        replaced = []
        installed = False
        try:
            if tools.exists():
                os.replace(tools, old)
            if new.exists():
                folder.mkdir(exist_ok=True)
                os.replace(new, tools)
                installed = True
            for name in _DEPLOYED:
                if files[name] != prior[name]:
                    _replace(workspace / name, files[name])
                    replaced.append(name)
            if not keep_dir and folder.is_dir() and not any(folder.iterdir()):
                folder.rmdir()
        except BaseException:
            if installed:
                os.replace(tools, new)
            if old.exists():
                os.replace(old, tools)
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
            mounted = [WORKSPACE_TOOLS_DIR] if f"{WORKSPACE_TOOLS_DIR}/manifest.json" in files else []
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
    with _workspace_lock(root):
        _install(root, previous, directories, keep_dir=index["keep_dir"])
