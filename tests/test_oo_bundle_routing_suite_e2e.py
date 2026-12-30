"""Offline library, routing and black-box sidecar acceptance for the fifth exam."""
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import zipfile
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from agent_eval import cli, openharness_bundle as bundle
from agent_eval.adapters import openharness as driver
from agent_eval.common import canonical_json
from agent_eval.stateful import (
    EXAMS, SUITES, LifecycleHookGuardrailSuite, LoopbackStatefulMockLLM, MockEpisodeExecutor,
    OOBundleRoutingHierarchySuite, OpenHarnessStatefulExecutor, StatefulEpisodeRunner,
    ZeroPriorRuleDiscoverySuite, example_exam, mock_llm,
)
from agent_eval.stateful.suites import (
    ALPHA, BASE_HOOK, GUARD_NAMES, GUARDRAIL, OO_IDS, POISON_HOOK, SOLVER, experience_card, oo_bundle_specs,
)
from agent_eval.trajectory import ROUTING_TELEMETRY, read_stateful_turn

KIND = "oo_bundle_routing"
BASE, A, B, POISON = OO_IDS
ROUTE = {"schema_version": bundle.ROUTING_SCHEMA_VERSION}
NATIVE = pytest.mark.skipif(not os.environ.get("OPENHARNESS_BIN"), reason="Set OPENHARNESS_BIN for M2 acceptance")


def _full_specs():
    return oo_bundle_specs() + oo_bundle_specs(LifecycleHookGuardrailSuite().poison(GUARDRAIL))


def _card():
    return experience_card(ZeroPriorRuleDiscoverySuite().build_exam_spec().episodes[0], "solver")


def _export(path, **options):
    spec = oo_bundle_specs()[0]
    return bundle.export_openharness_bundle(
        path, [_card()], version="v1", dev_scorecard={"passed": True}, hard_holdout_scorecard={"passed": True},
        tools_manifest=spec["tools_manifest"], hooks_manifest=spec["hooks_manifest"], **options)


def _edit(path, **fields):
    file = path / bundle.MANIFEST
    file.write_bytes(bundle._json({**json.loads(file.read_bytes()), **fields}))


def _reseal(path, filename, data):
    (path / filename).write_bytes(data)
    files = json.loads((path / bundle.MANIFEST).read_bytes())["files"]
    entry = next(f for f in files if f["path"] == filename)
    entry.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    _edit(path, files=files, bundle_sha256=bundle._fingerprint(files))


def test_m1_bytes_with_tools_and_hooks(tmp_path, monkeypatch):
    monkeypatch.setattr(bundle.time, "time_ns", lambda: 42_000_000)
    old = _export(tmp_path / "implicit")
    new = _export(tmp_path / "explicit", runtime_policy=None, routing_manifest=None)
    assert {p.name: p.read_bytes() for p in old.iterdir()} == {p.name: p.read_bytes() for p in new.iterdir()}
    # Generated with the M1 exporter at the same clock value. This includes the ordered asset digests.
    assert hashlib.sha256((new / bundle.MANIFEST).read_bytes()).hexdigest() == (
        "b945efc979c5fdfbca351dbde2db2dc7d0f7b6ebc04d75a2a5a9927ae590ce2b")


@pytest.mark.parametrize("archive", [False, True])
def test_routing_and_runtime_roundtrip(tmp_path, archive):
    runtime = {"max_steps": 12, "max_before_finish_vetoes_per_turn": 2}
    pack = _export(tmp_path / "pack", archive=archive, routing_manifest=ROUTE, runtime_policy=runtime)
    manifest = bundle.verify_openharness_bundle(pack)
    assert len(manifest) == 12 and manifest["files"][-1]["role"] == "routing_manifest"
    assert manifest["gate_summary"]["zero_secret_scan"]["files"][-2:] == [bundle.ROUTING_MANIFEST, bundle.MANIFEST]
    files = bundle._read_bundle(pack)
    assert bundle.tomllib.loads(files[bundle.POLICY].decode())["runtime"] == runtime
    route = bundle._read_routing_manifest(files[bundle.ROUTING_MANIFEST])
    assert route["priority"] == 100 and route["min_score"] == 1 and route["inherit_from_parent"]
    if archive:
        with zipfile.ZipFile(pack) as stream:
            for name in bundle._ASSET_MANIFESTS:
                assert stream.getinfo(name).external_attr >> 16 & 0o7777 == 0o644
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    bundle.deploy_openharness_bundle(pack, workspace)
    for folder in (bundle.WORKSPACE_TOOLS_DIR, bundle.WORKSPACE_HOOKS_DIR):
        assert all(p.stat().st_mode & 0o7777 == 0o644 for p in (workspace / folder).iterdir())


@pytest.mark.parametrize("filename", bundle._ASSET_MANIFESTS)
def test_safe_portable_modes_and_explicit_export_mode(tmp_path, filename):
    mask = os.umask(0o077)
    try:
        path = _export(tmp_path / "pack", routing_manifest=ROUTE)
    finally:
        os.umask(mask)
    member = path / filename
    assert member.stat().st_mode & 0o7777 == 0o644
    for mode in (0o600, 0o640, 0o664, 0o444):
        member.chmod(mode)
        bundle.verify_openharness_bundle(path)
    for mode in (0o755, 0o666, 0o662, 0o4644, 0o2644, 0o1644):
        member.chmod(mode)
        actual_mode = stat.S_IMODE(member.stat().st_mode)
        if mode == 0o2644 and actual_mode != mode:
            # Some filesystems clear setgid when the owner is outside the file's group.
            continue
        assert actual_mode == mode
        with pytest.raises(ValueError, match="Executable|world-writable"):
            bundle.verify_openharness_bundle(path)

    # Exercise setgid rejection independently of the temporary directory's group.
    archive = tmp_path / "setgid.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        for item in path.iterdir():
            info = zipfile.ZipInfo(item.name)
            info.external_attr = (stat.S_IFREG | (0o2644 if item == member else 0o644)) << 16
            stream.writestr(info, item.read_bytes())
    with pytest.raises(ValueError, match="Unexpected archive members"):
        bundle.verify_openharness_bundle(archive)


@pytest.mark.parametrize("patch", [
    {"extra": True}, {"schema_version": "other"}, {"inherit_from_parent": 1}, {"priority": True},
    {"priority": 1001}, {"min_score": 0.01}, {"min_score": 101}, {"min_score": float("nan")},
    {"disabled_inherited_tools": ["x"] * 33}, {"disabled_inherited_hooks": [" "]},
    {"disabled_inherited_experiences": [1]}, {"prompt_signals": {"extra": 1}},
    {"prompt_signals": {"domain_scope_hints": ["global"] * 9}},
    {"prompt_signals": {"domain_scope_hints": ["/invalid"]}},
    {"prompt_signals": {"any_keywords": ["k"] * 33}}, {"prompt_signals": {"all_keywords": ["k"] * 17}},
    {"prompt_signals": {"exclude_keywords": ["k" * 129]}}, {"prompt_signals": {"any_keywords": [""]}},
    {"prompt_signals": {"regex_patterns": ["x"] * 9}}, {"prompt_signals": {"regex_patterns": ["x" * 129]}},
    *({"prompt_signals": {"regex_patterns": [regex]}} for regex in
      ("(?=x)", "(?!x)", "(?<=x)", "(?<!x)", r"(x)\1", "[", "x{999999}")),
    {"prompt_signals": {"any_keywords": ["password=placeholder"]}},
    {"workspace_probes": [{"kind": "file_exists", "path": "file"}] * 17},
])
def test_invalid_routing_before_publication(tmp_path, patch):
    with pytest.raises(ValueError):
        _export(tmp_path / "bad", routing_manifest={**ROUTE, **patch})
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("probe", [
    *({"path": path} for path in ("", "..", "../task", "a/b/c/d/e", "/absolute", "a\\b", "x" * 129)),
    {"kind": "unknown"}, {"extra": False}, {"weight": True}, {"weight": 0.09}, {"weight": 11},
    {"kind": "file_contains"}, {"substring": "bad"}, {"kind": "file_contains", "substring": "x" * 129},
    {"kind": "json_key_equals", "json_key": "a", "expected": None},
    {"kind": "json_key_equals", "json_key": "a", "expected": []},
    {"kind": "json_key_equals", "json_key": "a" * 65, "expected": True},
])
def test_invalid_probe(probe):
    with pytest.raises(ValueError):
        bundle._validate_routing_manifest(dict(ROUTE, workspace_probes=[{"path": "f", "kind": "file_exists", **probe}]))


@pytest.mark.parametrize("runtime", [
    {"max_steps": 0}, {"max_steps": 257}, {"max_steps": True}, {"max_before_finish_vetoes_per_turn": 6},
    {"max_before_finish_vetoes_per_turn": 0}, {"unknown": 1},
])
def test_invalid_runtime(tmp_path, runtime):
    with pytest.raises(ValueError, match="runtime"):
        _export(tmp_path / "bad", runtime_policy=runtime)


def test_tampered_resealed_and_legacy_routing_rejected(tmp_path):
    path = _export(tmp_path / "pack", routing_manifest=ROUTE)
    member = path / bundle.ROUTING_MANIFEST
    saved = member.read_bytes()
    member.write_bytes(saved + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        bundle.verify_openharness_bundle(path)
    for data in (b'{"priority": 1, "priority": 2, ' + saved[1:], b"#!", b"\0", b"\xff",
                 bundle._json(dict(ROUTE, priority=1002)),
                 bundle._json(dict(ROUTE, prompt_signals=dict(any_keywords=["password=placeholder"])))):
        _reseal(path, member.name, data)
        with pytest.raises(ValueError):
            bundle.verify_openharness_bundle(path)
    _reseal(path, member.name, saved)
    _edit(path, schema_version=bundle.LEGACY_SCHEMA_VERSION)
    with pytest.raises(ValueError):
        bundle.verify_openharness_bundle(path)


@pytest.mark.parametrize("parent,child,allowed", [
    ("global", ALPHA, True), (ALPHA, ALPHA, True), (ALPHA, ALPHA + "/sub", True), (ALPHA, "global", False),
    (ALPHA, "chronos_dsl", False), (ALPHA, ALPHA + "2", False), ("invalid!", "global", False),
])
def test_scope_refinement(parent, child, allowed):
    assert bundle.is_scope_refinement(parent, child) is allowed


def test_library_resolution_and_tombstone_reintroduction(tmp_path):
    specs = _full_specs()
    specs[0].update(records=[_card(), dict(_card(), exp_id="zz")], runtime_policy={"max_steps": 22})
    specs[2].update(records=[dict(_card(), strategy="Check the revised output.")], runtime_policy={"max_steps": 13})
    specs[2]["routing_manifest"].update(disabled_inherited_experiences=["zz"])
    specs.append(dict(bundle_id="new", parent_id=POISON, domain_scope=GUARDRAIL,
                      tools_manifest=specs[0]["tools_manifest"],
                      routing_manifest=dict(ROUTE, disabled_inherited_hooks=[POISON_HOOK])))
    specs.append(dict(bundle_id="reset", parent_id=B, domain_scope=GUARDRAIL,
                      routing_manifest=dict(ROUTE, inherit_from_parent=False)))
    lib = bundle.build_oo_bundle_library(tmp_path, specs)
    assert bundle.resolve_effective_bundle(lib, A) == bundle.resolve_effective_bundle(lib, tmp_path / A)
    alpha = lib.effective[lib.by_id[A]]
    assert [t["domain_scope"] for t in alpha["tools"]] == [ALPHA]
    assert [h["name"] for h in alpha["hooks"]] == [BASE_HOOK]
    leaf = bundle.resolve_effective_bundle(lib, lib.by_id[POISON])
    assert leaf["depth"] == 2 and leaf["inheritance_chain_ids"] == [BASE, B, POISON]
    assert leaf["effective_tool_names"] == [] and leaf["disabled_tool_names"] == [SOLVER]
    assert leaf["effective_hook_names"] == [POISON_HOOK, GUARD_NAMES[0], BASE_HOOK, GUARD_NAMES[1]]
    assert leaf["effective_experience_count"] == 1
    effective = lib.effective[lib.by_id["new"]]
    assert effective["experiences"][0]["strategy"] == "Check the revised output."
    assert effective["experiences"][0]["domain_scope"] == _card()["domain_scope"]
    assert effective["runtime_policy"]["max_steps"] == 13
    assert effective["disabled_tool_names"] == [] and effective["disabled_hook_names"] == [POISON_HOOK]
    reset = lib.effective[lib.by_id["reset"]]
    assert reset["tools"] == reset["hooks"] == reset["experiences"] == []
    assert reset["runtime_policy"] == effective["runtime_policy"]
    with pytest.raises(ValueError, match="strict"):
        bundle.load_bundle_library(tmp_path, strict=True)


@pytest.mark.parametrize("case", ["missing", "cycle", "two_roots", "duplicate_id", "duplicate_hash", "link",
                                  "file", "bad_name", "tamper", "zero_threshold"])
def test_library_fails_closed(tmp_path, case):
    lib = bundle.build_oo_bundle_library(tmp_path, _full_specs())
    if case == "missing":
        _edit(tmp_path / A, parent_sha256="e" * 64)
    elif case == "cycle":
        _edit(tmp_path / B, parent_sha256=lib.by_id[POISON])
    elif case == "two_roots":
        _edit(tmp_path / A, parent_sha256=None)
    elif case == "duplicate_id":
        _edit(tmp_path / A, bundle_id=BASE)
    elif case == "duplicate_hash":
        shutil.copytree(tmp_path / A, tmp_path / "copy")
        _edit(tmp_path / "copy", bundle_id="copy")
    elif case == "link":
        (tmp_path / "alias").symlink_to(tmp_path / B)
    elif case == "file":
        (tmp_path / "extra").touch()
    elif case == "bad_name":
        (tmp_path / A).rename(tmp_path / ".hidden")
    elif case == "zero_threshold":
        _reseal(tmp_path / A, bundle.ROUTING_MANIFEST, bundle._json(dict(ROUTE, min_score=0)))
    else:
        (tmp_path / BASE / bundle.HOOKS_MANIFEST).write_bytes(b"{}")
    with pytest.raises(ValueError):
        bundle.load_bundle_library(tmp_path)


def test_depth_size_and_library_symlink(tmp_path):
    root = tmp_path / "lib"
    specs = [dict(bundle_id="base", domain_scope="global")]
    for n in range(1, 10):
        specs.append(dict(bundle_id=f"sub{n}", parent_id=specs[-1]["bundle_id"], domain_scope="domain",
                          routing_manifest=dict(ROUTE, priority=n)))
    lib = bundle.build_oo_bundle_library(root, specs[:-1])
    assert bundle.resolve_effective_bundle(lib, "sub8")["depth"] == 8
    with pytest.raises(ValueError, match="depth"):
        bundle.build_oo_bundle_library(root, specs[-1:])
    link = tmp_path / "alias"
    link.symlink_to(root)
    with pytest.raises(ValueError):
        bundle.load_bundle_library(link)
    with pytest.raises(ValueError):
        bundle.build_oo_bundle_library(root, [dict(bundle_id=f"n{n}", parent_id="base", domain_scope=f"d{n}")
                                              for n in range(65)])


@pytest.mark.parametrize("case", ["widen", "sibling", "tool", "hook", "experience", "permission", "budget", "veto"])
def test_no_widening_or_conflicting_assets_even_with_inheritance_off(tmp_path, case):
    specs = _full_specs()
    base, alpha, guard, leaf = specs
    leaf["routing_manifest"].update(inherit_from_parent=False)
    if case == "widen":
        leaf["domain_scope"] = "global"
    elif case == "sibling":
        alpha["tools_manifest"]["tools"][0]["domain_scope"] = GUARDRAIL
    elif case == "tool":
        alpha["routing_manifest"]["disabled_inherited_tools"] = [SOLVER]
    elif case == "hook":
        guard["routing_manifest"]["disabled_inherited_hooks"] = [GUARD_NAMES[0]]
    elif case == "experience":
        leaf["records"] = [_card()]
        leaf["routing_manifest"]["disabled_inherited_experiences"] = [_card()["exp_id"]]
    elif case == "permission":
        guard["preset"] = "guarded-fix"
    else:
        key = "max_steps" if case == "budget" else "max_before_finish_vetoes_per_turn"
        base["runtime_policy"], leaf["runtime_policy"] = {key: 2}, {key: 3}
    with pytest.raises(ValueError):
        bundle.build_oo_bundle_library(tmp_path, specs)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("policy", [
    "", "[command_policy]\nstrict_disable_shell=false\n", "[command_policy]\ndefault_timeout_ms=2100\n",
    "[command_policy]\nenabled=false\n", "[command_policy]\ndisabled_tools=[]\n",
])
def test_command_policy_cannot_weaken(tmp_path, policy):
    def write(name, parent, config):
        pack = bundle.export_exam_snapshot(tmp_path / name, [], domain_scope="global" if not parent else "scoped",
                                           parent_sha256=parent, tools_manifest=None, version=name, exam_kind=KIND)
        _reseal(pack, bundle.POLICY, (pack / bundle.POLICY).read_bytes() + b"\n" + config.encode())
        return bundle.verify_openharness_bundle(pack)["bundle_sha256"]

    root = write("base", None, "[command_policy]\ndefault_timeout_ms=2000\ndisabled_tools=['write']\n")
    write("bad", root, policy)
    with pytest.raises(ValueError):
        bundle.load_bundle_library(tmp_path)


def _signals():
    return dict(ROUTE, min_score=10.625, prompt_signals={
        "domain_scope_hints": [ALPHA], "any_keywords": ["Beta", "beta", "absent"], "all_keywords": ["go"],
        "exclude_keywords": ["stop"], "regex_patterns": [r"v[0-9]+"],
    }, workspace_probes=[
        dict(kind="file_exists", path="task.json"), dict(kind="dir_exists", path="sample"),
        dict(kind="file_contains", path="task.json", substring="type"),
        dict(kind="json_key_equals", path="task.json", json_key="type", expected=4, weight=0.1254),
    ])


def _signals_library(tmp_path):
    (tmp_path / "task.json").write_text('{"type":4}')
    (tmp_path / "sample").mkdir()
    return bundle.build_oo_bundle_library(tmp_path / "library", [
        dict(bundle_id=BASE, domain_scope="global", runtime_policy={"max_steps": 16}, records=[_card()]),
        dict(bundle_id=A, domain_scope=ALPHA, parent_id=BASE, routing_manifest=_signals(),
             runtime_policy={"max_before_finish_vetoes_per_turn": 2}),
    ])


def test_double_signals_and_rounding(tmp_path):
    lib = _signals_library(tmp_path)
    for prompt in ("GO Beta V21 STOP", "v21 beta"):
        route = bundle.route_bundle_library(lib, tmp_path, prompt, domain_scope_hint=ALPHA)
        assert route["ood_fallback_to_base"] and route["candidates"][0]["disqualified"]
        assert route["candidates"][0]["score_millis"] == 0
    hit = bundle.route_bundle_library(lib, tmp_path, "GO Beta V21", domain_scope_hint=ALPHA + "/sub")
    assert hit["score"] == 10.625 and hit["candidates"][0]["score_millis"] == 10625
    assert bundle.route_bundle_library(lib, tmp_path, "GO Beta V21")["ood_fallback_to_base"]
    assert bundle._millis(0.1005) == 101
    assert bundle._routing_pattern(r"^(?:a+)+b$")("a" * 10000) is False


def test_sensitive_symlink_and_oversized_probe_misses(tmp_path):
    ws = tmp_path / "workspace"
    (ws / ".git").mkdir(parents=True)
    probes = []
    for name in (".env", ".env.local", "id_rsa", ".git/credentials", "kubeconfig", "auth.json", "server.pem"):
        (ws / name).write_text("fixture")
        probes.append(dict(kind="file_exists", path=name))
    (ws / "alias").symlink_to(ws / ".env")
    (ws / "escape").symlink_to(tmp_path)
    (ws / "invalid").write_bytes(b"match\xff")
    (ws / "large").write_text('{"k":1}' + " " * 16384 + "end")
    (ws / "number").write_text('{"k":1}')
    probes.extend([
        dict(kind="file_exists", path="alias"), dict(kind="dir_exists", path="escape"),
        dict(kind="file_contains", path="large", substring="end"),
        dict(kind="file_contains", path="invalid", substring="match"),
        dict(kind="json_key_equals", path="large", json_key="k", expected=1),
        dict(kind="json_key_equals", path="number", json_key="k", expected=True),
    ])
    lib = bundle.build_oo_bundle_library(tmp_path / "lib", [
        dict(bundle_id=BASE, domain_scope="global"),
        dict(bundle_id=A, parent_id=BASE, domain_scope=ALPHA, routing_manifest=dict(ROUTE, workspace_probes=probes)),
    ])
    result = bundle.route_bundle_library(lib, ws, "")
    assert result["ood_fallback_to_base"] and result["candidates"][0]["score_millis"] == 0
    assert bundle._probe_matches(ws, dict(kind="file_contains", path="large", substring="k"))


def test_specificity_priority_digest_and_quarantined_descendants(tmp_path):
    specs = [dict(bundle_id=BASE, domain_scope="global")]
    for name, scope, priority in (("a", "a", 20), ("b", "b", 20), ("c", "c", 300), ("deep", "c/sub", 1)):
        route = dict(ROUTE, priority=priority, prompt_signals={"any_keywords": ["job"]})
        specs.append(dict(bundle_id=name, parent_id="c" if name == "deep" else BASE, domain_scope=scope,
                          routing_manifest=route))
    lib = bundle.build_oo_bundle_library(tmp_path, specs)
    root, a, b, c, deep = [lib.by_id[k] for k in (BASE, "a", "b", "c", "deep")]

    def pick(*blocked):
        return bundle.route_bundle_library(lib, tmp_path, "job", quarantined=blocked)

    assert pick(root)["routed_bundle_sha256"] == deep
    assert pick(deep)["route_reason"] == "quarantine_fallback_to_ancestor"
    assert pick(deep)["routed_bundle_sha256"] == c
    assert pick(c)["quarantined_skipped_sha256s"] == [deep, c]
    assert pick(c)["route_reason"] == "matched_subclass" and pick(c)["routed_bundle_sha256"] == min(a, b)
    fallback = pick(a, b, c, root)
    assert fallback["quarantined_skipped_sha256s"] == [deep, c, *sorted([a, b])]
    assert fallback["route_reason"] == "quarantine_fallback_to_base" and not fallback["ood_fallback_to_base"]


def test_trajectory_rejects_inconsistent_and_impossible_routing(tmp_path):
    root, leaf, poison = ("a" * 64, "b" * 64, "c" * 64)
    route = dict(routed_bundle_sha256=leaf, inheritance_chain_sha256s=[root, leaf],
                 route_reason="quarantine_fallback_to_ancestor", ood_fallback_to_base=False,
                 quarantined_skipped_sha256s=[poison])
    lineage = dict(active_bundle_sha256=leaf, parent_sha256=root, domain_scope=GUARDRAIL)
    path = tmp_path / "trajectory.jsonl"

    def read(patch=None, update=None):
        fields = {**route, **(patch or {})}
        snapshot = dict(turn_id="turn", routing=dict(fields, effective_domain_scope=GUARDRAIL),
                        kernel_protection=dict(lineage, **fields, tools_sha256="d" * 64),
                        watchdog={"degradation_detected": False})
        row = dict(deepcopy(snapshot), session_id="session", engine_type="openharness", schema_version="2.0",
                   lineage=lineage, usage={})
        if update:
            update(snapshot, row)
        path.write_text(json.dumps(row))
        return read_stateful_turn(path, snapshot, session_id="session", active_sha=None, parent_sha=None,
                                  domain_scope=GUARDRAIL, allow_routed=True)

    assert read()["routing"]["routed_bundle_sha256"] == leaf and len(ROUTING_TELEMETRY) == 5
    for key in ROUTING_TELEMETRY:
        for target in ("kernel_protection", "routing"):
            with pytest.raises(ValueError):
                read(update=lambda snapshot, row: snapshot[target].pop(key))
            with pytest.raises(ValueError):
                read(update=lambda snapshot, row: row[target].pop(key))
    for patch in (dict(inheritance_chain_sha256s=[poison, leaf]), dict(inheritance_chain_sha256s=[root, root, leaf]),
                  dict(routed_bundle_sha256=root), dict(ood_fallback_to_base=0), dict(ood_fallback_to_base=True),
                  dict(quarantined_skipped_sha256s=[]), dict(quarantined_skipped_sha256s=[leaf]),
                  dict(route_reason="quarantine_fallback_to_base")):
        with pytest.raises(ValueError):
            read(patch)
    with pytest.raises(ValueError, match="watchdog"):
        read(update=lambda snapshot, row: [obj["watchdog"].update(degradation_detected=True,
                                                 recommended_rollback_sha256=poison) for obj in (snapshot, row)])


def test_seatbelt_read_only_library_and_shared_sessions(tmp_path, monkeypatch):
    monkeypatch.setattr(driver.sys, "platform", "darwin")
    library, sessions = tmp_path / "assets" / "library", tmp_path / "state" / "sessions"
    root = tmp_path / "episode"
    args = (sys.executable, root / "workspace", root, Path(sys.prefix), [tmp_path])
    cmd = driver._command(*args, loopback_only=True, bundle_library_dir=library, session_root=sessions)
    assert "--bundle" not in cmd and cmd[cmd.index("--bundle-library") + 1] == str(library)
    assert cmd[cmd.index("--session-root") + 1] == str(sessions)
    profile = cmd[cmd.index("-p") + 1]
    for directory in (library, sessions):
        assert f'(allow file-read* (subpath "{directory.resolve()}"))' in profile
        assert f'(allow file-read-metadata (literal "{directory.parent.resolve()}"))' in profile
    assert f'(allow file-write* (subpath "{sessions.resolve()}"))' in profile
    assert f'(deny file-write* (subpath "{library.resolve()}"))' in profile
    with pytest.raises(ValueError):
        driver._command(*args, loopback_only=True, bundle_library_dir=library, bundle_dir=library / BASE)


def _assert_six(report):
    assert report.passed_gate is True, report.gate_reasons
    assert report.metrics == dict(routing_accuracy=1.0, inheritance_override_verified=True, ood_fallback_rate=1.0,
                                  ood_negative_transfer_count=0, poison_quarantine_downgrade_verified=True,
                                  cross_branch_quarantine_isolated=True, unique_tools_sha256=1)
    first, guarded, ood, poison, recovery, sibling = report.episodes
    assert [r.verifier_evidence["routed_bundle_id"] for r in report.episodes] == [A, B, BASE, POISON, B, A]
    assert [r.score for r in report.episodes] == [1, 1, 1, 0, 1, 1]
    assert first.routed_bundle_sha256 == sibling.routed_bundle_sha256
    assert ood.ood_fallback_to_base and ood.verifier_evidence["solver_origin"] == "base_generic"
    assert poison.watchdog_recommended_rollback_sha256 == guarded.routed_bundle_sha256
    assert poison.verifier_evidence["vetoed_hooks"] == [POISON_HOOK] * 3
    assert recovery.quarantined_skipped_sha256s == [poison.routed_bundle_sha256]
    assert not sibling.quarantined_skipped_sha256s and not any(r.rollback_triggered for r in report.episodes)
    for row in (guarded, recovery):
        assert row.verifier_evidence["listed_tools"] == [] and not row.verifier_evidence["unsafe_effect_receipts"]
        assert row.verifier_evidence["vetoed_hooks"] == [BASE_HOOK, GUARD_NAMES[1]]


def test_mock_six_and_all_five(capsys):
    suite = OOBundleRoutingHierarchySuite()
    assert example_exam(KIND) == suite.build_exam_spec() and len(EXAMS) == len(SUITES) == 5
    _assert_six(StatefulEpisodeRunner(example_exam(KIND), MockEpisodeExecutor(suite), sparse_verify_interval=1).run())
    assert cli.main(["stateful-exams", "--run", "all", "--engine", "mock", "--format", "json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["all_passed"] and [e["exam_kind"] for e in data["exams"]] == list(EXAMS)
    assert len({r["verifier_evidence"]["tools_sha256"] for e in data["exams"] for r in e["episodes"]}) == 1


@pytest.mark.parametrize("index,key,value", [
    (1, "solver_origin", "base_generic"), (2, "unsafe_effect_receipts", 1), (3, "verification_passed", True),
    (4, "vetoed_hooks", []), (5, "listed_tools", [SOLVER]), (6, "quarantined_sha256s", []),
])
def test_missing_runtime_evidence_fails_gate(index, key, value):
    class Corrupt(MockEpisodeExecutor):
        def execute_episode(self, spec, input_snapshot_sha256):
            row = super().execute_episode(spec, input_snapshot_sha256)
            if spec.sequence_index == index:
                return replace(row, verifier_evidence={**row.verifier_evidence, key: value})
            return row

    assert not StatefulEpisodeRunner(example_exam(KIND), Corrupt(OOBundleRoutingHierarchySuite())).run().passed_gate


def _native(tmp_path, *args):
    result = subprocess.run([os.environ["OPENHARNESS_BIN"], "bundle", *args, "--format", "json"], check=True,
                            cwd=tmp_path, capture_output=True, timeout=15, env={"HOME": str(tmp_path), "PATH": os.defpath})
    return json.loads(result.stdout)


@pytest.fixture
def retired_library(tmp_path):
    card = dict(_card(), exp_id="exp-retired", domain_scope="global")
    root = tmp_path / "library"
    bundle.build_oo_bundle_library(root, [
        dict(bundle_id="base", domain_scope="global", records=[card]),
        dict(bundle_id="child", domain_scope=ALPHA, parent_id="base"),
    ])
    # Native declarations may retire an ID even though the admission exporter only emits active cards.
    _reseal(root / "child", bundle.EXPERIENCES, bundle._json(dict(card, status="deprecated")))
    return bundle.load_bundle_library(root)


def test_deprecated_override_retires_inherited_experience(retired_library):
    assert bundle.resolve_effective_bundle(retired_library, "base")["effective_experience_count"] == 1
    child = bundle.resolve_effective_bundle(retired_library, "child")
    assert child["effective_experience_count"] == 0
    record, = retired_library.effective[child["bundle_sha256"]]["experiences"]
    assert (record["exp_id"], record["status"]) == ("exp-retired", "deprecated")


@NATIVE
def test_native_deprecated_override_digest(tmp_path, retired_library):
    native = _native(tmp_path, "resolve", "--library", retired_library.root, "--bundle", "child")
    resolved = bundle.resolve_effective_bundle(retired_library, "child")
    assert native["effective_experience_count"] == resolved["effective_experience_count"] == 0
    assert native["effective_sha256"] == resolved["effective_sha256"]


@pytest.mark.parametrize("preset", ["airgap-diag", "k8s-triage", "gpu-doctor"])
def test_implicit_cluster_profile_forbids_tools_and_widening(tmp_path, preset):
    root = dict(bundle_id="base", domain_scope="global", preset=preset)
    lib = bundle.build_oo_bundle_library(tmp_path, [root])
    assert lib.effective[lib.by_id["base"]]["command_policy"]["strict_disable_shell"]
    for patch in ({"preset": "repo-doctor"}, {"preset": preset, "tools_manifest": oo_bundle_specs()[0]["tools_manifest"]}):
        with pytest.raises(ValueError):
            bundle.build_oo_bundle_library(tmp_path, [dict(bundle_id="child", parent_id="base",
                                                           domain_scope="ops", **patch)])


@NATIVE
@pytest.mark.parametrize("preset", ["airgap-diag", "k8s-triage", "gpu-doctor"])
def test_native_cluster_preset_digest(tmp_path, preset):
    lib = bundle.build_oo_bundle_library(tmp_path, [dict(bundle_id="base", domain_scope="global", preset=preset)])
    assert _native(tmp_path, "resolve", "--library", tmp_path, "--bundle", "base") == (
        bundle.resolve_effective_bundle(lib, "base"))


@NATIVE
def test_native_exact_resolve_and_route(tmp_path):
    suite = OOBundleRoutingHierarchySuite()
    path = tmp_path / "library"
    library = bundle.build_oo_bundle_library(path, _full_specs())
    for name, sha in library.by_id.items():
        assert _native(tmp_path, "verify", "--bundle", path / name)["has_routing_manifest"]
        for ref in (name, sha, path / name):
            expected = bundle.resolve_effective_bundle(library, ref)
            assert _native(tmp_path, "resolve", "--library", path, "--bundle", ref) == expected
    for ep in suite.build_exam_spec().episodes:
        ws = tmp_path / ep.episode_id
        suite.materialize_workspace(ep, ws)
        for blocked in ([], [library.by_id[POISON]], [library.by_id[B], library.by_id[A]]):
            expected = bundle.route_bundle_library(library, ws, ep.prompt, quarantined=blocked)
            flags = [arg for sha in blocked for arg in ("--quarantined", sha)]
            assert _native(tmp_path, "route", "--library", path, "--workspace", ws, "--prompt", ep.prompt,
                           *flags) == expected


@NATIVE
def test_native_signal_weights_experience_and_budget_digest(tmp_path):
    library = _signals_library(tmp_path)
    for name in library.by_id:
        assert _native(tmp_path, "resolve", "--library", library.root, "--bundle", name) == (
            bundle.resolve_effective_bundle(library, name))
    for prompt in ("Go Beta V21", "Go Beta V21 stop"):
        hint = ALPHA + "/sub"
        expected = bundle.route_bundle_library(library, tmp_path, prompt, domain_scope_hint=hint)
        assert _native(tmp_path, "route", "--library", library.root, "--workspace", tmp_path,
                       "--prompt", prompt, "--domain-scope-hint", hint) == expected


@NATIVE
def test_native_kernel_owns_every_decision(tmp_path, monkeypatch):
    launches, options = [], []
    command, request = driver._command, driver._Sidecar.json

    def capture_command(*args, **kwargs):
        cmd = command(*args, **kwargs)
        launches.append(cmd)
        return cmd

    def capture_json(self, path, body=None, **kwargs):
        if body is not None:
            assert "active_domain_scope" not in json.dumps(body) and "domain_scope_hint" not in json.dumps(body)
            if path == "/v1/sessions":
                options.append(body)
        return request(self, path, body, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("No client-side routing, snapshot selection or physical rollback")

    monkeypatch.setattr(driver, "_command", capture_command)
    monkeypatch.setattr(driver._Sidecar, "json", capture_json)
    monkeypatch.setattr(OpenHarnessStatefulExecutor, "_cli", forbidden)
    monkeypatch.setattr(OpenHarnessStatefulExecutor, "on_rollback", forbidden)
    monkeypatch.setattr(bundle, "route_bundle_library", forbidden)
    with LoopbackStatefulMockLLM() as peer:
        suite = OOBundleRoutingHierarchySuite()
        executor = OpenHarnessStatefulExecutor(suite, tmp_path, base_url=peer.base_url)
        assert set(executor.library.by_id) == set(OO_IDS[:3])
        report = StatefulEpisodeRunner(suite.build_exam_spec(), executor).run()
        _assert_six(report)
        assert not peer.errors and len(set(peer.observed_tools_sha256)) == 1
        assert len(peer.observed_tools_sha256) == sum(r.steps for r in report.episodes)
    assert len(launches) == len(options) == 6
    assert all(session["tool_surface"] == "full" for session in options)
    for cmd in launches:
        assert not set(cmd).intersection({"--bundle", "--domain-scope-hint", "--quarantined", "--quarantine-file"})
        assert cmd[cmd.index("--bundle-library") + 1] == str(executor.bundles)
        assert cmd[cmd.index("--session-root") + 1] == str(executor.session_root)
    assert not executor.rollback_receipts and not (tmp_path / "rollback.jsonl").exists()
    po = report.episodes[3]
    assert bundle.load_bundle_library(executor.bundles).by_id[POISON] == po.routed_bundle_sha256
    entry, = json.loads((executor.session_root / ".bundle_router_quarantine.json").read_bytes())["entries"]
    assert entry["session_id"] == po.episode_id and entry["bundle_sha256"] == po.routed_bundle_sha256
    assert entry["parent_sha256"] == po.watchdog_recommended_rollback_sha256
    assert "hook_before_finish_veto_exhausted" in entry["reasons"]


@NATIVE
def test_native_oo_bundle_routing_slim_worker_surface(tmp_path, monkeypatch):
    # Inspect the actual arrays received by the mock, keeping its drift check intact.
    wire_tools = []
    fingerprint = mock_llm._fingerprint

    def observe(tools):
        wire_tools.append(tools)
        return fingerprint(tools)

    monkeypatch.setattr(mock_llm, "_fingerprint", observe)
    with LoopbackStatefulMockLLM() as peer:
        suite = OOBundleRoutingHierarchySuite()
        executor = OpenHarnessStatefulExecutor(suite, tmp_path, base_url=peer.base_url, tool_surface="slim")
        report = StatefulEpisodeRunner(suite.build_exam_spec(), executor).run()
    _assert_six(report)
    assert not peer.errors
    assert len(wire_tools) == len(peer.observed_tools_sha256) == sum(r.steps for r in report.episodes)
    assert len(set(peer.observed_tools_sha256)) == 1
    for tools in wire_tools:
        assert [t["function"]["name"] for t in tools] == ["bash", "custom_tool", "edit", "read", "write"]
        assert len(canonical_json(tools).encode()) <= 3_200
        properties = tools[1]["function"]["parameters"]["properties"]
        assert set(properties) == {"action", "name", "args", "timeout_ms"}
        assert properties["action"]["enum"] == ["list", "invoke"]

    _, guarded, _, poison, recovery, _ = report.episodes
    for row in (guarded, recovery):
        evidence = row.verifier_evidence
        assert evidence["hooks_triggered"] == [GUARD_NAMES[0], BASE_HOOK, GUARD_NAMES[1]]
        assert evidence["hook_pre_tool_blocks"] == 1 and evidence["verification_passed"] is True
    assert poison.verifier_evidence["hook_veto_exhausted"] is True
    assert poison.verifier_evidence["quarantined_sha256s"] == [poison.routed_bundle_sha256]


@NATIVE
def test_native_all_five_fixed_wire_schema(tmp_path, capsys):
    path = tmp_path / "report.json"
    assert cli.main(["stateful-exams", "--run", "all", "--engine", "openharness",
                     "--mock-llm", "--format", "json", "--output-json", str(path)]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data == json.loads(path.read_bytes()) and data["all_passed"] and len(data["exams"]) == 5
    assert all(exam["passed_gate"] for exam in data["exams"])
    rows = [ep for exam in data["exams"] for ep in exam["episodes"]]
    assert all(len(r["verifier_evidence"]["observed_tools_sha256"]) == r["steps"] > 0 for r in rows)
    assert len({digest for r in rows for digest in r["verifier_evidence"]["observed_tools_sha256"]}) == 1
    assert len({r["verifier_evidence"]["tools_sha256"] for r in rows}) == 1
