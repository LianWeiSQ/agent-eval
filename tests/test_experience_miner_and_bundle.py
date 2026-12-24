"""Dev seals, sanitization, package integrity and end-to-end G2 orchestration."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tomllib
import zipfile
from pathlib import Path
from unittest.mock import Mock

import pytest

from agent_eval import cli, engine_adapters
from agent_eval import openharness_bundle as bundle
from agent_eval import openharness_driver as driver
from agent_eval.eval_engine import AgentEvalPlatform
from agent_eval.experience_miner import (
    ExperienceMiner,
    ExperienceSanitizer,
    HoldoutLeakageError,
    SanitizerRejection,
    SanitizerRejectionReason,
)
from agent_eval.process_rubric import load_rubrics_bundle
from scripts.smoke_openharness_m1 import make_task, mock_openai


def trial(trace="trace-a", task="case-a", **values):
    return {
        "split": "dev", "task_id": task, "trace_id": trace, "resolved": False, "total_tokens": 900,
        "diagnostic_tags": ["unverified_final_patch"], "process_score": 30, **values,
    }


@pytest.fixture
def card():
    return ExperienceMiner(langfuse_host="http://127.0.0.1:3000").mine([trial()], created_at_ms=42)[0]


def test_seal_checks_all_frozen_ids_before_distillation():
    callback = Mock()
    miner = ExperienceMiner(holdout_ids=["external"], llm_distill_fn=callback)
    manifest = Path(engine_adapters.__file__).with_name("hard_holdout_manifest.json")
    blocked = set(json.loads(manifest.read_text())["instance_ids"])
    blocked.update(k for k, v in load_rubrics_bundle()["tasks"].items() if v["split"] == "holdout")
    assert len(blocked) == 24
    for task_id in blocked | {"external"}:
        with pytest.raises(HoldoutLeakageError):
            miner.mine([trial(), trial(task=f" {task_id.upper()} ")])
        with pytest.raises(HoldoutLeakageError):
            miner.mine([trial(trajectory={"task_id": task_id})])
    for split in ("holdout", "hard_holdout", "regression", None, ""):
        with pytest.raises(HoldoutLeakageError):
            miner.mine([trial(split=split)])
        with pytest.raises(HoldoutLeakageError):
            miner.mine([trial(trajectory={"metadata": {"split": split}})])
    callback.assert_not_called()


def test_mislabelled_storage_row_never_opens_trajectory():
    storage = Mock()
    storage.all.return_value = [{"id": "trial-x", "split": "dev", "task_id": "case", "task_split": "holdout"}]
    with pytest.raises(HoldoutLeakageError):
        ExperienceMiner().mine_from_storage(storage)
    storage.get_trial_detail.assert_not_called()


def test_pair_failed_or_costly_dev_attempts_and_single_error():
    miner = ExperienceMiner()
    bad = trial(diagnostic_tags=["ImportError"], process_score=45)
    costly = trial("trace-costly", "case-b", diagnostic_tags=["redundant_tool_loop"], resolved=True, process_score=92)
    clean = trial("trace-clean", "case-b", diagnostic_tags=[], resolved=True, process_score=92, total_tokens=250)
    fixed = trial("trace-fixed", "case-c", diagnostic_tags=["PYTHONPATH"], resolved=True, process_score=95)
    solo = trial("trace-solo", "case-d", diagnostic_tags=["blind_edit_without_repro"], resolved=True)
    inputs = [bad, costly, clean, fixed, solo]
    records = miner.mine(inputs, created_at_ms=10)
    assert records == miner.mine(reversed(inputs), created_at_ms=10)
    by_tag = {r.tool_error_fingerprint: r for r in records}
    assert by_tag["import_error"].source_trace_ids == ["trace-a", "trace-fixed"]
    assert by_tag["redundant_tool_loop"].source_trace_ids == ["trace-costly", "trace-clean"]
    assert by_tag["blind_edit_without_repro"].source_trace_ids == ["trace-solo"]
    assert all(len(r.strategy) <= 200 and r.status == "active" and r.version == 1 for r in records)


def test_real_rubric_and_model_callback_receive_only_generic_signals():
    row = trial(trajectory={"steps": [
        {"kind": "tool_call", "tool_name": "edit", "arguments": {"file_path": "private/path/example.py"}},
        {"kind": "tool_call", "tool_name": "bash", "output": "ImportError: private_value\n" + "z" * 20000},
    ]}, model_patch="private patch")
    del row["diagnostic_tags"]

    def distill(signals):
        assert "private" not in json.dumps(signals)
        return {"strategy": "Confirm the environment using a focused test."}

    records = ExperienceMiner(llm_distill_fn=distill).mine([row])
    assert {"blind_edit_without_repro", "import_error", "large_output"} <= {r.tool_error_fingerprint for r in records}
    assert all(r.strategy.startswith("Confirm") for r in records)
    with pytest.raises(SanitizerRejection):
        ExperienceMiner(llm_distill_fn=lambda _: {"strategy": "Hardcode django-11099"}).mine([row])


@pytest.mark.parametrize("field,value,reason", [
    ("strategy", "See astropy/modeling/separable.py", "source_path"),
    ("scenario_summary", "处理 django-11099", "issue_id"),
    ("pitfall", "See issue #1234", "issue_id"),
    ("strategy", "Use " + "bd3ef42a" * 5, "commit_sha"),
    ("strategy", "change\n+" + "return a + b " * 5, "patch_literal"),
    ("scenario_summary", "Run " + "x" * 44, "patch_literal"),
    ("strategy", "查" * 201, "strategy_over_200_chars"),
    ("strategy", "s" + "k-proj-" + "synthetic" * 3, "secret"),
    ("pitfall", "gh" + "p_" + "synthetic" * 4, "secret"),
    ("scenario_summary", "gh" + "o_" + "synthetic" * 4, "secret"),
    ("strategy", "AK" + "IA" + "X" * 16, "secret"),
    ("strategy", "-----BEGIN " + "PRIVATE KEY-----", "secret"),
])
def test_sanitizer_explains_rejection_without_echoing_sensitive_text(card, field, value, reason):
    with pytest.raises(SanitizerRejection) as exc:
        ExperienceSanitizer.validate_and_clean({**card.to_dict(), field: value})
    assert exc.value.reason.value == reason
    assert value not in str(exc.value)


def test_sanitizer_blocks_specific_project_names_and_requires_provenance(card):
    for name in ("astropy", "django", "sympy", "sklearn", "scikit-learn", "matplotlib", "pylint", "pytest-dev",
                 "requests", "flask", "xarray", "sphinx", "seaborn", "pydata", "Djan\u200bgo"):
        with pytest.raises(SanitizerRejection) as exc:
            ExperienceSanitizer.validate_and_clean({**card.to_dict(), "trigger_keywords": [name]})
        assert exc.value.reason == SanitizerRejectionReason.REPOSITORY
    with pytest.raises(SanitizerRejection):
        ExperienceSanitizer.validate_and_clean({**card.to_dict(), "source_trace_ids": []})
    cleaned = ExperienceSanitizer.validate_and_clean({**card.to_dict(), "strategy": "查" * 200})
    assert len(cleaned.strategy) == 200
    assert cleaned.langfuse_url_hint == "http://127.0.0.1:3000/trace/trace-a"


def export(path, card, **kwargs):
    args = {
        "version": "rsi-1", "dev_scorecard": {"passed": True, "pass_at_1": 0.75},
        "hard_holdout_scorecard": {"passed": True, "p2p_failed_tests": 0},
    }
    return bundle.export_openharness_bundle(path, [card], **{**args, **kwargs})


@pytest.mark.parametrize("name", ["v1", "v1.zip"])
def test_export_manifest_checks_every_member_and_rejects_tampering(tmp_path, card, name):
    path = export(tmp_path / name, card)
    manifest = bundle.verify_openharness_bundle(path)
    assert manifest["source_trace_ids"] == card.source_trace_ids
    assert manifest["scorecards"]["dev"]["pass_at_1"] == 0.75
    assert manifest["zero_secret_scan"]["hits"] == 0
    if path.is_dir():
        files = {p.relative_to(path).as_posix(): p.read_bytes() for p in path.rglob("*") if p.is_file()}
    else:
        with zipfile.ZipFile(path) as archive:
            files = {key: archive.read(key) for key in archive.namelist()}
    assert set(files) == {".openharness.toml", ".openharness/experiences.jsonl", "manifest.json"}
    assert json.loads(files[bundle.BANK]) == card.to_dict()
    config = tomllib.loads(files[bundle.CONFIG].decode())
    assert config["experience"] == {"enabled": True, **bundle.EXPERIENCE_DEFAULTS}
    assert config["telemetry"]["enabled"]
    for key in (bundle.CONFIG, bundle.BANK):
        assert manifest["files"][key]["sha256"] == hashlib.sha256(files[key]).hexdigest()
    if path.is_dir():
        (path / bundle.BANK).write_bytes(b"tampered\n")
        with pytest.raises(ValueError, match="SHA-256"):
            bundle.verify_openharness_bundle(path)
    else:
        with zipfile.ZipFile(path, "a") as archive:
            archive.writestr("../extra", "invalid")
        with pytest.raises(ValueError, match="archive"):
            bundle.verify_openharness_bundle(path)


def test_admission_and_rescan_prevent_unsafe_publication(tmp_path, card):
    path = tmp_path / "denied.zip"
    for key in ("dev_scorecard", "hard_holdout_scorecard"):
        with pytest.raises(ValueError, match="admission"):
            export(path, card, **{key: {"passed": False}})
    with pytest.raises(SanitizerRejection):
        export(path, card, dev_scorecard={"passed": True, "password": "placeholder"})
    with pytest.raises(ValueError, match="aggregate"):
        export(path, card, hard_holdout_scorecard={"passed": True, "rows": [{"trajectory": {}}]})
    with pytest.raises(SanitizerRejection):
        export(path, {**card.to_dict(), "strategy": "Patch foo/bar/baz.py"})
    assert not path.exists()
    pack = export(tmp_path / "bundle", card)
    manifest = pack / bundle.MANIFEST
    manifest.write_bytes(manifest.read_bytes().replace(b"trace-a", b"trace-b"))
    with pytest.raises(ValueError, match="manifest"):
        bundle.verify_openharness_bundle(pack)


def test_install_failure_reverts_every_byte_and_rollback_respects_absent_files(tmp_path, card, monkeypatch):
    path = export(tmp_path / "bank.zip", card)
    root = tmp_path / "repository"
    (root / ".openharness").mkdir(parents=True)
    (root / bundle.CONFIG).write_bytes(b"original\r\n")
    (root / bundle.BANK).write_bytes(b"\xff\x00\n")
    (root / bundle.MANIFEST).write_bytes(b"unrelated")

    def contents():
        return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    before = contents()
    real_replace = os.replace

    def fail_last(src, dst):
        if dst == root / bundle.CONFIG:
            raise OSError("injected")
        real_replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_last)
        with pytest.raises(OSError, match="injected"):
            bundle.deploy_openharness_bundle(path, root)
    assert contents() == before
    backup = bundle.deploy_openharness_bundle(path, root)
    assert json.loads((root / bundle.BANK).read_text()) == card.to_dict()
    bundle.rollback_openharness_bundle(root, backup)
    assert contents() == before
    empty = tmp_path / "empty"
    empty.mkdir()
    backup = bundle.deploy_openharness_bundle(path, empty)
    bundle.rollback_openharness_bundle(empty, backup)
    assert not list(empty.iterdir())


def test_corrupt_backup_and_linked_deployment_are_rejected(tmp_path, card):
    path = export(tmp_path / "v1", card)
    root = tmp_path / "workspace"
    root.mkdir()
    (root / bundle.CONFIG).write_bytes(b"original")
    backup = bundle.deploy_openharness_bundle(path, root)
    (backup / bundle.CONFIG).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Corrupt"):
        bundle.rollback_openharness_bundle(root, backup)
    assert (root / bundle.CONFIG).read_bytes() == (path / bundle.CONFIG).read_bytes()
    other = tmp_path / "other"
    other.mkdir()
    (other / ".openharness").symlink_to(root / ".openharness", target_is_directory=True)
    with pytest.raises(ValueError, match="linked"):
        bundle.deploy_openharness_bundle(path, other)


OVERRIDES = {
    "min_similarity_threshold": 0.1, "top_k": 3, "max_chars_per_item": 90,
    "placement": "system_head", "include_guardrail": False,
}


def test_raw_pack_overrides_preserve_toml_and_cleanup(tmp_path, card):
    root = tmp_path / "repository"
    make_task(root)
    path = tmp_path / "experiences.jsonl"
    path.write_text(json.dumps(card.to_dict()) + "\n")
    with driver.trial_files(root, path):
        settings = driver.configure_experience(root, "G2", {"experience": OVERRIDES})
        assert tomllib.loads((root / bundle.CONFIG).read_text())["experience"] == {"enabled": True, **OVERRIDES}
        assert settings["include_guardrail"] is False
        assert (root / bundle.BANK).read_bytes() == path.read_bytes()
    assert subprocess.check_output(["git", "status", "--porcelain"], cwd=root) == b""
    for profile in ("G0", "G1"):
        assert driver.configure_experience(root, profile, OVERRIDES) == {"enabled": False}
    with driver.trial_files(root, None):
        settings = driver.configure_experience(root, "G2", {
            "retrieval_policy": {"threshold": 0.4, "top_k": 0, "enabled": False},
        })
        assert settings["min_similarity_threshold"] == 0.4 and settings["top_k"] == 0 and not settings["enabled"]
    original = 'context_budget = 4321\n[experience]\ntop_k = 2\n[telemetry]\nenabled = false\n'
    text, merged = bundle.merge_experience_toml(original, {"placement": "system_head"})
    data = tomllib.loads(text)
    assert data["context_budget"] == 4321 and data["telemetry"]["enabled"] is False
    assert merged["top_k"] == 2 and data["experience"]["placement"] == "system_head"


def test_cli_scheduler_generates_distinct_trial_correlations(tmp_path, monkeypatch, capsys):
    platform = AgentEvalPlatform(tmp_path / "data", auto_seed=False)
    platform.import_custom_git_bug(make_task(tmp_path / "source"))
    monkeypatch.setattr(cli, "AgentEvalPlatform", lambda *a, **kw: platform)
    captured = []

    def execute(*, snapshot, **kwargs):
        captured.append(snapshot)
        return {"trajectory": {"usage": {}}, "model_patch": ""}

    adapter = engine_adapters.get_engine_adapter("openharness")
    monkeypatch.setattr(adapter, "execute_git_task", execute)
    code = cli.main([
        "eval-run", "--suite-id", "custom-git", "--engine", "openharness", "--model", "openai/demo",
        "--repetitions", "2", "--profile", "G2", "--min-similarity-threshold", "0.1",
        "--top-k", "3", "--max-chars-per-item", "90", "--placement", "system_head", "--no-include-guardrail",
    ])
    assert code == 0 and len(captured) == 2
    result = platform.get_run_detail(json.loads(capsys.readouterr().out)["id"])
    assert {s["trace_id"] for s in captured} == {t["id"] for t in result["trials"]}
    assert all(s["trial_id"] == s["trace_id"] for s in captured)
    snapshot = platform.storage.get_snapshot(captured[0]["id"])
    assert "trial_id" not in snapshot and "trace_id" not in snapshot
    assert snapshot["target_id"] == "target-openharness"
    assert snapshot["extra_config"] == {"profile": "G2", **OVERRIDES}


def test_native_zip_recall_toml_turn_and_verifier(tmp_path, card, monkeypatch):
    try:
        binary = driver.find_binary()
    except driver.AdapterUnavailableError:
        pytest.skip("Set OPENHARNESS_BIN to a native experience-enabled binary")
    if "--exp-top-k" not in subprocess.check_output([binary, "serve", "--help"], text=True):
        pytest.skip("OpenHarness predates the experience bank")
    pack = export(tmp_path / "experience.zip", card)
    observed = {}
    request = driver._Sidecar.json
    extract = engine_adapters.extract_git_diff_head

    def capture(self, path, body=None, **kwargs):
        data = request(self, path, body, **kwargs)
        if path == "/healthz":
            root = Path(data["workspace"])
            observed["startup"] = tomllib.loads((root / bundle.CONFIG).read_text())["experience"]
        if path.endswith("/turns"):
            observed["turn"] = body["experience"]
        return data

    def inspect(workdir):
        assert not list(workdir.glob(".openharness*"))
        observed["status"] = subprocess.check_output(["git", "status", "--porcelain"], cwd=workdir, text=True)
        return extract(workdir)

    monkeypatch.setattr(driver._Sidecar, "json", capture)
    monkeypatch.setattr(engine_adapters, "extract_git_diff_head", inspect)
    platform = AgentEvalPlatform(tmp_path / "data", auto_seed=False)
    try:
        platform.import_custom_git_bug(make_task(tmp_path / "original"))
        with mock_openai() as (url, requests):
            run = platform.launch_eval_run({
                "engine_type": "openharness", "model_ids": ["openai/demo"], "suite_id": "custom-git",
                "config": {"profile": "G2", "experience_pack_path": pack, **OVERRIDES,
                           "wire_api": "chat_completions", "base_url": url, "langfuse": False},
            })
            result = platform.wait_for_eval_run(run["id"])
        detail = platform.storage.get_trial_detail(result["trials"][0]["id"])
        assert detail["resolved"], detail["meta"]["errors"]
        assert detail["f2p_pass"] == detail["p2p_pass"] == 1
        assert ".openharness" not in observed["status"] and ".openharness" not in detail["model_patch"]
        assert observed["turn"] == observed["startup"] == {"enabled": True, **OVERRIDES}
        metadata = detail["trajectory"]["metadata"]
        assert metadata["trace_id"] == metadata["trial_id"] == detail["id"]
        assert metadata["openharness_kernel"]["recalled_experiences"][0]["exp_id"] == card.exp_id
        message = requests[0]["messages"][0]
        assert message["role"] == "system" and card.exp_id in message["content"]
        assert card.strategy[:60] in message["content"] and card.strategy not in message["content"]
        assert "optional historical reference" not in message["content"]
    finally:
        platform.close()
