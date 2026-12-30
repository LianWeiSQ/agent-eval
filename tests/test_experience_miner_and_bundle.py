"""Dev seals, sanitization, package integrity and end-to-end G2 orchestration."""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import subprocess
import threading
import time
import zipfile
from pathlib import Path
from unittest.mock import Mock

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib

import pytest

from agent_eval import cli, engine_adapters
from agent_eval import openharness_bundle as bundle
from agent_eval.adapters import openharness as driver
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


def export(path, *cards, **kwargs):
    args = {
        "version": "rsi-1", "dev_scorecard": {"passed": True, "pass_at_1": 0.75},
        "hard_holdout_scorecard": {"passed": True, "p2p_failed_tests": 0},
    }
    return bundle.export_openharness_bundle(path, cards, **{**args, **kwargs})


@pytest.mark.parametrize("name", ["generation.openharness", "generation.zip"])
def test_export_manifest_checks_every_member_and_rejects_tampering(tmp_path, card, name):
    path = export(tmp_path / name, card)
    manifest = bundle.verify_openharness_bundle(path)
    assert manifest["schema_version"] == bundle.BUNDLE_SCHEMA_VERSION == "openharness.bundle.v2"
    assert set(manifest) == {
        "schema_version", "bundle_id", "version", "domain", "domain_scope", "parent_sha256",
        "preset", "issuer", "created_at_ms", "gate_summary", "files", "bundle_sha256",
    }
    gate = manifest["gate_summary"]
    assert gate["langfuse_host"] == "http://127.0.0.1:3000"
    assert gate["source_trace_ids"] == card.source_trace_ids
    assert gate["scorecards"]["dev"]["pass_at_1"] == 0.75
    assert gate["experience_count"] == 1 and gate["zero_secret_scan"]["hits"] == 0
    if path.is_dir():
        files = {p.relative_to(path).as_posix(): p.read_bytes() for p in path.rglob("*") if p.is_file()}
    else:
        with zipfile.ZipFile(path) as archive:
            files = {key: archive.read(key) for key in archive.namelist()}
    assert set(files) == {"policy.toml", "experiences.jsonl", "manifest.json"}
    assert json.loads(files["manifest.json"]) == manifest
    assert json.loads(files["experiences.jsonl"]) == card.to_dict()
    config = tomllib.loads(files["policy.toml"].decode())
    assert set(config) == {"preset", "experience"} and config["preset"] == manifest["preset"]
    assert config["experience"] == {"enabled": True, "active_domain_scope": "coding", **bundle.EXPERIENCE_DEFAULTS}
    assert manifest["files"] == [
        {"path": key, "role": role, "bytes": len(files[key]), "sha256": hashlib.sha256(files[key]).hexdigest()}
        for key, role in (("policy.toml", "policy"), ("experiences.jsonl", "experiences"))
    ]
    if path.is_dir():
        (path / "experiences.jsonl").write_bytes(b"tampered\n")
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
    deployed = (root / bundle.CONFIG).read_bytes()
    (backup / bundle.CONFIG).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Corrupt"):
        bundle.rollback_openharness_bundle(root, backup)
    assert (root / bundle.CONFIG).read_bytes() == deployed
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
        pytest.skip("The binary predates the experience bank")
    pack = export(tmp_path / "experience.zip", card)
    observed = {}
    request = driver._Sidecar.json
    extract = driver.extract_git_diff_head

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
    monkeypatch.setattr(driver, "extract_git_diff_head", inspect)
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
        assert observed["turn"] == observed["startup"] == {"enabled": True, "active_domain_scope": "coding", **OVERRIDES}
        metadata = detail["trajectory"]["metadata"]
        assert metadata["trace_id"] == metadata["trial_id"] == detail["id"]
        assert metadata["openharness_kernel"]["recalled_experiences"][0]["exp_id"] == card.exp_id
        message = requests[0]["messages"][0]
        assert message["role"] == "system" and card.exp_id in message["content"]
        assert card.strategy[:60] in message["content"] and card.strategy not in message["content"]
        assert "optional historical reference" not in message["content"]
    finally:
        platform.close()


@pytest.mark.parametrize("command", ["doctor", "serve"])
def test_native_openharness_accepts_exported_bundle(tmp_path, card, command):
    binary = os.environ.get("OPENHARNESS_BIN")
    if not binary:
        pytest.skip("Set OPENHARNESS_BIN to test native .openharness bundle verification")
    ws = tmp_path.resolve() / "workspace"
    ws.mkdir()
    parent = "a4" * 32
    python_card = {**card.to_dict(), "domain_scope": "coding/python"}
    decoy = {**card.to_dict(), "domain_scope": "ops/k8s", "exp_id": "exp-k8s-01"}
    pack = export(tmp_path / "generation.openharness", python_card, decoy, parent_sha256=parent,
                  domain_scope="coding/python", experience={"top_k": 2, "min_similarity_threshold": 0.1})
    manifest = bundle.verify_openharness_bundle(pack)
    args = [binary, command, "--workspace", str(ws), "--bundle", str(pack)]
    env = {"HOME": str(tmp_path), "OPENHARNESS_SERVER_TOKEN": secrets.token_hex(32)}
    if command == "doctor":
        proc = subprocess.run([*args, "--format", "json"], env=env, capture_output=True, text=True, timeout=10)
        assert proc.returncode == 0, proc.stderr
        report = json.loads(proc.stdout)
        assert report["ok"] is True and report["bundle"]["verified"] is True
        assert report["bundle"]["bundle_sha256"] == manifest["bundle_sha256"]
        assert report["bundle"]["parent_sha256"] == parent
        assert report["bundle"]["domain_scope"] == "coding/python"
        return

    log = tmp_path / "serve.log"
    args.extend(["--host", "127.0.0.1", "--port", "0", "--session-root", str(tmp_path / "sessions")])
    with log.open("wb") as stream:
        server = subprocess.Popen(args, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        client = driver._Sidecar(env["OPENHARNESS_SERVER_TOKEN"], time.monotonic() + 10, threading.Event())
        client.ready(server, log, ws)
        # No workspace bank exists. Only a loaded bundle can supply this recall.
        with mock_openai() as (url, requests):
            client.json("/v1/sessions", {
                "session_id": "probe", "max_steps": 1, "provider": "openai",
                "model": "mock", "base_url": url, "wire_api": "chat_completions",
            })
            turn = client.json("/v1/sessions/probe/turns", {"async": True, "prompt": " ".join(card.trigger_keywords)})
            result = client.follow("/v1/turns/" + turn["turn_id"])
            assert [r["exp_id"] for r in result["recalled_experiences"]] == [card.exp_id]
            prompt = json.dumps(requests[0]["messages"])
            assert card.exp_id in prompt and decoy["exp_id"] not in prompt
    finally:
        driver._reap(server)


@pytest.mark.parametrize("archive", [True, False])
def test_openharness_v2_lineage_and_workspace_round_trip(tmp_path, card, archive):
    parent = "a4" * 32
    path = export(tmp_path / "generation.openharness", card, archive=archive,
                  parent_sha256=parent, domain_scope="coding/python",
                  langfuse_host="http://127.0.0.1:3200",
                  gate_summary={"exam_kind": "learning_slope", "passed": True, "metrics": {"learning_slope": .14}})
    assert path.is_file() == archive
    manifest = bundle.verify_openharness_bundle(path)
    assert manifest["schema_version"] == "openharness.bundle.v2"
    assert manifest["parent_sha256"] == parent and manifest["domain_scope"] == "coding/python"
    assert manifest["gate_summary"]["metrics"] == {"learning_slope": .14}
    canonical = json.dumps(manifest["files"], sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(canonical).hexdigest() == manifest["bundle_sha256"]
    assert manifest["issuer"] == "agent-eval" and manifest["preset"] == "open-evolve"
    workspace = tmp_path / "workspace"
    make_task(workspace)
    with driver.trial_files(workspace, path):
        assert json.loads((workspace / ".openharness/manifest.json").read_bytes()) == manifest
        assert driver.configure_experience(workspace, "G2", {})["active_domain_scope"] == "coding/python"
    assert not list(workspace.glob(".openharness*"))
    backup = bundle.deploy_openharness_bundle(path, workspace)
    config = tomllib.loads((workspace / ".openharness.toml").read_text())
    assert config["preset"] == manifest["preset"]
    assert config["experience"]["active_domain_scope"] == "coding/python"
    assert config["telemetry"] == {"enabled": True, "langfuse_host": "http://127.0.0.1:3200"}
    assert json.loads((workspace / ".openharness/manifest.json").read_bytes()) == manifest
    assert json.loads((workspace / ".openharness/experiences.jsonl").read_bytes())["domain_scope"] == "coding"
    bundle.rollback_openharness_bundle(workspace, backup)
    assert not list(workspace.glob(".openharness*"))


@pytest.mark.parametrize("key,value", [
    ("parent_sha256", "A" * 64), ("parent_sha256", "abc"), ("parent_sha256", "z" * 64),
    ("parent_sha256", 4), ("domain_scope", None), ("domain_scope", ""),
    ("domain_scope", " "), ("domain_scope", "/root"), ("domain_scope", "a" * 65),
])
def test_scope_and_parent_rejected_on_export_and_verify(tmp_path, card, key, value):
    with pytest.raises(ValueError, match=key):
        export(tmp_path / "invalid.openharness", card, **{key: value})
    path = export(tmp_path / "valid.openharness", card)
    manifest = bundle.verify_openharness_bundle(path)
    assert manifest["parent_sha256"] is None
    manifest[key] = value
    (path / "manifest.json").write_bytes(bundle._json(manifest))
    with pytest.raises(ValueError, match=key):
        bundle.verify_openharness_bundle(path)


def test_cross_repo_v2_checks_lineage_without_eval_specific_fields(tmp_path, card):
    files = {"policy.toml": b'preset = "open-evolve"\n', "experiences.jsonl": json.dumps(card.to_dict()).encode()}
    entries = []
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
        entries.append({"path": name, "role": Path(name).stem, "bytes": len(data),
                        "sha256": hashlib.sha256(data).hexdigest()})
    digest = hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    manifest = {
        "schema_version": "openharness.bundle.v2", "bundle_id": "coding-gen1", "version": "0.3.0",
        "issuer": "agent-eval", "created_at_ms": 42, "domain": "coding", "domain_scope": "coding/python",
        "preset": "open-evolve", "files": entries, "bundle_sha256": digest,
        "gate_summary": {"exam_kind": "learning_slope", "passed": True, "metrics": {"learning_slope": .14}},
    }
    path = tmp_path / "manifest.json"
    for invalid in (manifest, dict(manifest, parent_sha256=digest)):
        path.write_text(json.dumps(invalid))
        with pytest.raises(ValueError, match="parent_sha256"):
            bundle.verify_openharness_bundle(tmp_path)
    manifest["parent_sha256"] = None
    path.write_text(json.dumps(manifest))
    assert bundle.verify_openharness_bundle(tmp_path) == manifest


def test_cross_repo_v1_falls_back_to_domain_and_checks_every_byte(tmp_path, card):
    data = card.to_dict()
    del data["domain_scope"]
    assert ExperienceSanitizer.validate_and_clean(data).domain_scope == data["domain"]
    bank = json.dumps(data).encode()
    entries = [{"path": "experiences.jsonl", "role": "experiences", "bytes": len(bank),
                "sha256": hashlib.sha256(bank).hexdigest()}]
    raw = {"schema_version": "openharness.bundle.v1", "version": "0.2.0", "domain": "coding",
           "files": entries, "bundle_sha256": hashlib.sha256(
               json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()).hexdigest()}
    (tmp_path / "manifest.json").write_text(json.dumps(raw))
    (tmp_path / "experiences.jsonl").write_bytes(bank)
    manifest = bundle.verify_openharness_bundle(tmp_path)
    assert manifest["domain_scope"] == "coding" and manifest["parent_sha256"] is None
    assert bundle.verified_files(tmp_path)[bundle.BANK] == bank
    (tmp_path / "experiences.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="SHA-256"):
        bundle.verify_openharness_bundle(tmp_path)


def test_old_python_manifest_and_legacy_bank_paths(tmp_path, card):
    config, bank = ".openharness.toml", ".openharness/experiences.jsonl"
    legacy = card.to_dict()
    del legacy["domain_scope"]
    files = {bank: bundle._json(legacy), config: (
        '[telemetry]\nenabled = true\nlangfuse_host = "http://127.0.0.1:3000"\n[experience]\nenabled = true\n'
    ).encode()}
    manifest = {
        "schema_version": 1, "version": "v1", "experience_count": 1, "source_trace_ids": card.source_trace_ids,
        "scorecards": {"dev": {"passed": True}, "hard_holdout": {"passed": True}},
        "files": {n: {"bytes": len(v), "sha256": hashlib.sha256(v).hexdigest()} for n, v in files.items()},
        "zero_secret_scan": {"passed": True, "hits": 0, "files": [config, bank, "manifest.json"]},
    }
    manifest["manifest_sha256"] = hashlib.sha256(bundle._json(manifest)).hexdigest()
    archive = tmp_path / "legacy.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("manifest.json", bundle._json(manifest))
        for name, data in files.items():
            stream.writestr(name, data)
    assert bundle.verify_openharness_bundle(archive)["parent_sha256"] is None
    assert bundle.verified_files(archive)[bundle.BANK] == files[bank]


def _tools(name="alpha_calc", runtime="python3"):
    source = "print(42)\n" if runtime == "python3" else "echo 42\n"
    return {"schema_version": "openharness.tools_manifest.v1", "tools": [{
        "name": name, "runtime": runtime, "domain_scope": "coding/python", "description": "Calculate a value.",
        "args_schema": {"type": "object"}, "verified_self_test": True, "created_at_ms": 42,
        "self_test_cmd": f'{runtime} "$OPENHARNESS_CUSTOM_TOOL_SCRIPT"',
        "source_code": source, "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
    }]}


@pytest.mark.parametrize("archive", [False, True])
def test_tools_bundle_round_trip_and_physical_rollback(tmp_path, card, archive):
    registry = _tools()
    registry["tools"] += _tools("beta_calc", "sh")["tools"]
    pack = export(tmp_path / "tools", card, tools_manifest=registry, archive=archive)
    manifest = bundle.verify_openharness_bundle(pack)
    assert len(manifest) == 12 and manifest["files"][-1]["role"] == "tools_manifest"
    assert manifest["gate_summary"]["zero_secret_scan"]["files"] == [
        "policy.toml", "experiences.jsonl", "tools_manifest.json", "manifest.json",
    ]
    files = bundle.verified_files(pack)
    assert json.loads(files[".openharness/tools/manifest.json"]) == registry
    root = tmp_path / "ws"
    root.mkdir()
    empty = bundle.deploy_openharness_bundle(pack, root)
    folder = root / ".openharness/tools"
    for name in ("manifest.json", "alpha_calc.py", "beta_calc.sh"):
        assert (folder / name).read_bytes() == files[f".openharness/tools/{name}"]
        assert (folder / name).stat().st_mode & 0o777 == 0o644
    child = export(tmp_path / "child", card, tools_manifest=_tools("poison"), parent_sha256=manifest["bundle_sha256"])
    backup = bundle.deploy_openharness_bundle(child, root)
    assert ".openharness/tools/alpha_calc.py" in json.loads((backup / "backup.json").read_text())["files"]
    assert (folder / "poison.py").exists() and not (folder / "alpha_calc.py").exists()
    (folder / "late.sh").write_bytes(b"exit 2")
    bundle.rollback_openharness_bundle(root, backup)
    assert {p.name for p in folder.iterdir()} == {"manifest.json", "alpha_calc.py", "beta_calc.sh"}
    assert json.loads((folder / "manifest.json").read_bytes()) == registry
    bundle.rollback_openharness_bundle(root, empty)
    assert not list(root.iterdir())


@pytest.mark.parametrize("patch", [
    {"runtime": "bash"}, {"name": "../bad"}, {"name": "a"}, {"domain_scope": "/bad"}, {"created_at_ms": True},
    {"created_at_ms": -1}, {"description": "  "}, {"description": "x" * 241}, {"self_test_cmd": ""},
    {"verified_self_test": 1}, {"source_sha256": "a" * 64}, {"args_schema": {"type": "array"}},
    {"args_schema": {"type": "object", "password": "placeholder"}}, {"unknown": 1},
    {"source_code": "x" * 32769}, {"source_code": "\0"}, {"source_code": " "},
    {"source_code": "api_key = 'placeholder'"}, {"description": "Bearer placeholder"},
])
def test_reject_invalid_tools_on_export(tmp_path, card, patch):
    registry = _tools()
    record = registry["tools"][0]
    record.update(patch)
    if "source_code" in patch:
        record["source_sha256"] = hashlib.sha256(record["source_code"].encode()).hexdigest()
    with pytest.raises(ValueError):
        export(tmp_path / "bad", card, tools_manifest=registry)
    assert not (tmp_path / "bad").exists()


def test_tools_limits_executable_members_and_tampered_sources(tmp_path, card):
    registry = _tools()
    registry["tools"] = [_tools(f"calc{i}")["tools"][0] for i in range(32)]
    for invalid in ({**registry, "extra": 1}, {**registry, "schema_version": "other"},
                    {**registry, "tools": registry["tools"] + _tools()["tools"]},
                    {**registry, "tools": _tools()["tools"] * 2}):
        with pytest.raises(ValueError):
            export(tmp_path / "invalid", card, tools_manifest=invalid)
    pack = export(tmp_path / "valid", card, tools_manifest=registry)
    for filename in ("raw.py", "raw.sh"):
        member = pack / filename
        member.write_bytes(b"exit")
        with pytest.raises(ValueError, match="Executable"):
            bundle.verify_openharness_bundle(pack)
        member.unlink()
    tools = pack / bundle.TOOLS_MANIFEST
    tools.chmod(0o755)
    with pytest.raises(ValueError, match="Executable"):
        bundle.verify_openharness_bundle(pack)
    tools.chmod(0o644)
    registry["tools"][0]["source_code"] = "print(41)"
    tools.write_bytes(bundle._json(registry))
    with pytest.raises(ValueError, match="SHA-256"):
        bundle.verify_openharness_bundle(pack)
    # Recomputing file and bundle hashes cannot authorize a stale source digest.
    manifest = json.loads((pack / "manifest.json").read_bytes())
    manifest["files"][-1].update(bytes=tools.stat().st_size, sha256=hashlib.sha256(tools.read_bytes()).hexdigest())
    manifest["bundle_sha256"] = bundle._fingerprint(manifest["files"])
    (pack / "manifest.json").write_bytes(bundle._json(manifest))
    with pytest.raises(ValueError, match="source_sha256"):
        bundle.verify_openharness_bundle(pack)


def test_failed_registry_swap_and_corrupt_backup_are_transactional(tmp_path, card, monkeypatch):
    tools = tmp_path / "workspace/.openharness/tools"
    root = tools.parent.parent
    tools.mkdir(parents=True)
    old = tools / "previous.py"
    old.write_bytes(b"original")
    pack = export(tmp_path / "new", card, tools_manifest=_tools())
    replace = os.replace

    def fail_config(src, dst):
        if dst == root / bundle.CONFIG:
            raise OSError("config write failed")
        replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_config)
        with pytest.raises(OSError):
            bundle.deploy_openharness_bundle(pack, root)
    assert old.read_bytes() == b"original" and not (tools / "alpha_calc.py").exists()
    backup = bundle.deploy_openharness_bundle(pack, root)
    (backup / bundle.WORKSPACE_TOOLS_DIR / old.name).write_bytes(b"edited")
    with pytest.raises(ValueError, match="Corrupt"):
        bundle.rollback_openharness_bundle(root, backup)
    assert (tools / "alpha_calc.py").read_bytes() == b"print(42)\n"
    (tools / "linked").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="tools"):
        bundle.deploy_openharness_bundle(pack, root)


def test_no_tools_preserves_original_bytes(tmp_path, card, monkeypatch):
    monkeypatch.setattr(bundle.time, "time_ns", lambda: 42_000_000)
    before = export(tmp_path / "before", card)
    after = export(tmp_path / "after", card, tools_manifest=None)
    assert {p.name: p.read_bytes() for p in before.iterdir()} == {p.name: p.read_bytes() for p in after.iterdir()}


def test_native_doctor_verifies_tools_manifest(tmp_path, card):
    binary = os.getenv("OPENHARNESS_BIN")
    if not binary:
        pytest.skip("Set OPENHARNESS_BIN for native tool verification")
    pack = export(tmp_path / "native", card, tools_manifest=_tools(), domain_scope="coding/python")
    root = tmp_path / "workspace"
    root.mkdir()
    proc = subprocess.run([binary, "doctor", "--workspace", str(root), "--bundle", str(pack), "--format", "json"],
                          env={"HOME": str(tmp_path)}, capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result["ok"] and result["bundle"]["verified"]
    assert result["bundle"]["bundle_sha256"] == bundle.verify_openharness_bundle(pack)["bundle_sha256"]
