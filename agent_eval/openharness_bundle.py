"""Export, audit and deploy the three files of an OpenHarness experience bundle."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
import tomllib
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

from .experience_miner import ExperienceRecord, ExperienceSanitizer, assert_no_secrets, validate_host

CONFIG = ".openharness.toml"
BANK = ".openharness/experiences.jsonl"
MANIFEST = "manifest.json"
_FILES = (CONFIG, BANK, MANIFEST)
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
    if settings.keys() - EXPERIENCE_DEFAULTS.keys() - {"enabled"}:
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


def _payload(
    records: Iterable[ExperienceRecord | dict], version: str, experience: dict | None,
    dev_scorecard: dict, hard_holdout_scorecard: dict, langfuse_host: str,
) -> dict[str, bytes]:
    if not isinstance(version, str) or not version.strip():
        raise ValueError("A bundle version is required")
    scores = {"dev": dev_scorecard, "hard_holdout": hard_holdout_scorecard}
    _check_scorecard(scores)
    if not all(isinstance(gate, dict) and gate.get("passed") is True for gate in scores.values()):
        raise ValueError("Dev and Hard-Holdout admission must both pass")
    cards = [ExperienceSanitizer.validate_and_clean(r) for r in records]
    if not cards or len({c.exp_id for c in cards}) != len(cards):
        raise ValueError("Expected a nonempty bank with unique experience IDs")
    settings = experience_settings(experience)
    telemetry = {"enabled": True, "langfuse_host": validate_host(langfuse_host)}
    files = {
        CONFIG: (_table("telemetry", telemetry) + "\n" + _table("experience", settings)).encode(),
        BANK: b"".join(_json(c.to_dict()) for c in cards),
    }
    manifest = {
        "schema_version": 1, "version": version, "scorecards": scores,
        "source_trace_ids": sorted({trace for card in cards for trace in card.source_trace_ids}),
        "experience_count": len(cards),
        "files": {name: {"sha256": _digest(data), "bytes": len(data)} for name, data in files.items()},
        "zero_secret_scan": {"passed": True, "hits": 0, "files": list(_FILES)},
    }
    # The self-check covers the canonical manifest with its own checksum omitted.
    manifest["manifest_sha256"] = _digest(_json(manifest))
    files[MANIFEST] = _json(manifest)
    for blob in files.values():
        if len(blob) > _MAX_BYTES:
            raise ValueError("Oversized OpenHarness bundle member")
        assert_no_secrets(blob.decode())
    return files


def export_openharness_bundle(
    output_path: Path | str, records: Iterable[ExperienceRecord | dict], *, version: str,
    dev_scorecard: dict, hard_holdout_scorecard: dict, experience: dict | None = None,
    langfuse_host: str = "http://127.0.0.1:3000",
) -> Path:
    """Publish a new versioned directory or a .zip with no host credentials."""
    files = _payload(records, version, experience, dev_scorecard, hard_holdout_scorecard, langfuse_host)
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / dest.name
        if dest.suffix == ".zip":
            with zipfile.ZipFile(staged, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for name, data in files.items():
                    archive.writestr(name, data)
        else:
            for name, data in files.items():
                target = staged / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
        verify_openharness_bundle(staged)
        os.replace(staged, dest)
    return dest


def _read_bundle(path: Path) -> dict[str, bytes]:
    if path.is_symlink():
        raise ValueError("Bundle must not be a symlink")
    if path.is_dir():
        members = list(path.rglob("*"))
        if (any(p.is_symlink() for p in members)
                or {p.relative_to(path).as_posix() for p in members} != {*_FILES, ".openharness"}
                or any(not (path / name).is_file() or (path / name).stat().st_size > _MAX_BYTES for name in _FILES)):
            raise ValueError("Invalid bundle directory")
        return {name: (path / name).read_bytes() for name in _FILES}
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if (sorted(archive.namelist()) != sorted(_FILES)
                or any(info.file_size > _MAX_BYTES or stat.S_ISLNK(info.external_attr >> 16) for info in members)):
            raise ValueError("Unexpected archive members")
        return {name: archive.read(name) for name in _FILES}


def verified_files(path: Path | str) -> dict[str, bytes]:
    """Read once, then re-derive every digest, gate, provenance list and scan result."""
    files = _read_bundle(Path(path))
    manifest = json.loads(files[MANIFEST])
    for name in (CONFIG, BANK):
        if manifest["files"][name]["sha256"] != _digest(files[name]):
            raise ValueError(f"SHA-256 mismatch for {name}")
    config = tomllib.loads(files[CONFIG].decode())
    expected = _payload(
        [json.loads(line) for line in files[BANK].splitlines()],
        manifest["version"], config["experience"], manifest["scorecards"]["dev"],
        manifest["scorecards"]["hard_holdout"], config["telemetry"]["langfuse_host"],
    )
    if expected != files:
        raise ValueError("Noncanonical bundle or inconsistent manifest")
    return files


def verify_openharness_bundle(path: Path | str) -> dict:
    return json.loads(verified_files(path)[MANIFEST])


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


def _current(workspace: Path) -> dict[str, bytes | None]:
    return {name: (workspace / name).read_bytes() if (workspace / name).exists() else None for name in _DEPLOYED}


def _install(workspace: Path, files: dict[str, bytes | None], *, keep_dir: bool) -> None:
    # Atomic file replacements, configuration last. Restore all prior bytes on any failed swap.
    prior = _current(workspace)
    folder = workspace / ".openharness"
    existed = folder.exists()
    replaced = []
    try:
        for name in _DEPLOYED:
            if files[name] != prior[name]:
                _replace(workspace / name, files[name])
                replaced.append(name)
        if not keep_dir and folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
    except BaseException:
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
        previous = _current(root)
        backup = Path(tempfile.mkdtemp(prefix=".openharness-backup-", dir=root.parent))
        index = {"workspace": _digest(os.fsencode(root)), "keep_dir": (root / ".openharness").exists(), "files": {}}
        try:
            for name, data in previous.items():
                if data is not None:
                    target = backup / name
                    target.parent.mkdir(exist_ok=True)
                    target.write_bytes(data)
                index["files"][name] = _digest(data) if data is not None else None
            (backup / "backup.json").write_bytes(_json(index))
        except BaseException:
            shutil.rmtree(backup)
            raise
        _install(root, {name: files[MANIFEST if name.endswith(MANIFEST) else name] for name in _DEPLOYED}, keep_dir=True)
        return backup


def rollback_openharness_bundle(workspace: Path | str, backup: Path | str) -> None:
    root, source = Path(workspace).resolve(strict=True), Path(backup)
    if source.is_symlink() or (source / ".openharness").is_symlink():
        raise ValueError("Invalid backup path")
    index = json.loads((source / "backup.json").read_bytes())
    if index["workspace"] != _digest(os.fsencode(root)):
        raise ValueError("Backup belongs to another workspace")
    previous = {}
    for name in _DEPLOYED:
        target = source / name
        if target.is_symlink():
            raise ValueError("Invalid backup member")
        data = target.read_bytes() if target.is_file() else None
        if (_digest(data) if data is not None else None) != index["files"][name]:
            raise ValueError(f"Corrupt backup for {name}")
        previous[name] = data
    with _workspace_lock(root):
        _install(root, previous, keep_dir=index["keep_dir"])
