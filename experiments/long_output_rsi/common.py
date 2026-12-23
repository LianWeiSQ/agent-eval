"""Trusted configuration and evidence utilities."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "fixtures"
BASE = {"edge": 20, "recover": False}
BUDGET = {
    "model": "gpt-5.6-sol",
    "temperature": 0,
    "max_tokens": 384,
    "max_steps": 5,
    "max_calls": 7,
    "timeout_s": 45,
    "retries": 2,
    "parallel": 3,
    "deadline_s": 150,
    "max_context_bytes": 14000,
}
ROUNDS = ("baseline", "v1", "v2")


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".new")
    temp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    temp.replace(path)


def snapshot():
    files = [*ROOT.glob("*.py"), *(p for p in FIXTURES.rglob("*") if p.is_file())]
    if any(path.is_symlink() for path in FIXTURES.rglob("*")):
        raise ValueError("links not allowed")
    return {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in sorted(files)}


def tasks(split):
    assert split in ("dev", "holdout")
    return sorted((FIXTURES / split).glob("*/task.json"))
