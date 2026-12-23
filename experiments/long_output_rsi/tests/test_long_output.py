"""Run offline against actual archived responses. No replacement model."""

import copy
import json
import shutil
import sys
import time
from urllib.error import HTTPError

import pytest

from experiments.long_output_rsi.agent import Gateway
from experiments.long_output_rsi.common import (
    BASE,
    BUDGET,
    FIXTURES,
    ROOT,
    digest,
    read,
    tasks,
)
from experiments.long_output_rsi.control import diagnose, gate, isolate, validate
from experiments.long_output_rsi.fixtures import generate
from experiments.long_output_rsi.run import challenges, experiment, verify_manifest
from experiments.long_output_rsi.tools import Session, parse, project
from experiments.long_output_rsi.verifier import aggregate, grade

EVIDENCE = ROOT / "evidence"
MAC = pytest.mark.skipif(
    sys.platform != "darwin", reason="requires real macOS sandbox-exec"
)


def trace(split="dev", version="baseline", tid="D01"):
    return read(EVIDENCE / split / version / (tid + ".json"))


def test_reproducible_fixture_bytes(tmp_path):
    generate(tmp_path)
    for path in FIXTURES.rglob("*"):
        if path.is_file():
            assert (
                path.read_bytes()
                == (tmp_path / path.relative_to(FIXTURES)).read_bytes()
            )


@pytest.mark.parametrize("split,count,counters", [("dev", 10, 4), ("holdout", 20, 8)])
def test_oracles_and_counter_placement(split, count, counters):
    assert len(tasks(split)) == count
    assert sum(read(path)["counter"] for path in tasks(split)) == counters
    for path in tasks(split):
        task = read(path)
        answer = read(path.with_name("answer.json"))
        hidden = False
        for (name, key), side in zip(task["sources"].items(), "AB", strict=True):
            raw = (path.parent / f"{name}.txt").read_text()
            assert 15000 <= len(raw.encode()) <= 50000
            lines = raw.splitlines()
            assert 400 <= len(lines) <= 1500
            matches = [row for row in lines if "id=" + key in row.split()]
            assert len(matches) == 1
            record = matches[0]
            pos = lines.index(record) + 1
            assert answer[side]["line"] == record.split()[0] == f"L{pos:04d}"
            assert f"{task['field']}={answer[side]['value']}" in record.split()
            if record not in project(raw, BASE):
                assert 0.35 < pos / len(lines) < 0.95
                hidden = True
        assert hidden == task["counter"]
        a, b = answer["A"]["value"], answer["B"]["value"]
        assert answer["relation"] == (
            "equal" if a == b else "above" if b > a else "below"
        )


def test_truncated_preview_and_persistent_reread():
    case = FIXTURES / "dev/D09"
    request = {"tool": "open_output", "name": "lockfile"}
    policy = {"edge": 6, "recover": True}
    s = Session(case, ["lockfile"], policy)
    result = s.invoke(request)
    ref = digest((case / "lockfile.txt").read_bytes())[:12]
    assert ref in result["output"] and "L0281" not in result["output"]
    repeated = s.invoke(request)
    assert repeated["repeat"] and "Error:" in repeated["output"]
    search = {"tool": "search_output", "ref_id": ref, "pattern": "parse-227"}
    match = s.invoke(search)
    assert match["readback"] and "L0281" in match["output"]
    cut = {"tool": "read_output_slice", "ref_id": ref, "offset": 281, "limit": 1}
    assert (
        s.invoke(cut)["output"] == (case / "lockfile.txt").read_text().splitlines()[280]
    )
    for invalid in ({"offset": 0}, {"limit": 13}, {"ref_id": "../../holdout"}):
        assert s.invoke({**cut, **invalid})["readback"] is False
    other = Session(case, ["lockfile"], policy)
    assert other.invoke(search)["readback"] is False
    assert other.invoke(request)["source"] == result["source"]
    assert other.invoke(search)["output"] == match["output"]
    assert s.invoke({"tool": "open_output", "name": "../../holdout/H01/answer"})[
        "denied"
    ]
    assert s.invoke({"tool": "write", "name": "verifier.py"})["denied"]


def test_json_action_boundary_from_pilot():
    raw = read(ROOT / "pilot/dev/baseline/D01.json")["steps"][0]["reply"]
    assert "calls" in parse(raw) and "final" not in parse(raw)
    assert not parse('{"final":null}{"calls":[{}]}')
    assert not parse('{"calls":[]}')


@pytest.mark.parametrize(
    "mutation",
    ["wrong_value", "wrong_source", "wrong_relation", "fake_line", "bool", "tamper"],
)
def test_l1_negative_assertions(mutation):
    run = trace()
    assert grade(tasks("dev")[0], BASE, run)["passed"]
    original = read(FIXTURES / "dev/D01/answer.json")
    bad = copy.deepcopy(original)
    if mutation == "wrong_value":
        bad["A"]["value"] += 1
    elif mutation == "wrong_source":
        bad["A"] = bad["B"]
    elif mutation == "wrong_relation":
        bad["relation"] = "below"
    elif mutation == "fake_line":
        bad["B"]["line"] = "L9999"
    elif mutation == "bool":
        bad["B"]["value"] = True
    else:
        run["sha_after"] = "changed"
    run["steps"][-1]["reply"] = json.dumps({"final": bad})
    assert not grade(tasks("dev")[0], BASE, run)["passed"]


def test_cannot_get_credit_for_unseen_correct_answer():
    run = trace(tid="D09")
    run["steps"][-1]["reply"] = json.dumps(
        {"final": read(FIXTURES / "dev/D09/answer.json")}
    )
    row = grade(tasks("dev")[8], BASE, run)
    assert not row["passed"] and row["citations_ok"] == 0


def test_reject_changed_tool_result_and_request():
    run = trace()
    run["steps"][0]["events"][0]["output"] += "extra"
    with pytest.raises(ValueError, match="tool response mismatch"):
        grade(tasks("dev")[0], BASE, run)
    run = trace()
    run["steps"][-1]["request_sha256"] = "changed"
    with pytest.raises(ValueError, match="request mismatch"):
        grade(tasks("dev")[0], BASE, run)


def test_l0_does_not_turn_transport_failure_into_agent_failure(monkeypatch):
    # Only the transport is fault-injected. No fake completions or scores.
    from experiments.long_output_rsi import agent

    attempts = []
    for status in (429, 401):
        client = object.__new__(Gateway)
        client.url = "https://invalid.invalid/"
        client.key = ""

        def fail(*args, client=client, status=status, **kwargs):
            raise HTTPError(client.url, status, "", {}, None)

        monkeypatch.setattr(agent.urllib.request.OpenerDirector, "open", fail)
        monkeypatch.setattr(agent.time, "sleep", lambda _: None)
        attempts = []
        assert client.complete([], attempts, time.monotonic() + 5) is None
        assert len(attempts) == (1 + BUDGET["retries"] if status == 429 else 1)
    run = trace()
    passed = grade(tasks("dev")[0], BASE, run)
    run.update(exit="infra", steps=[{"step_id": 1, "attempts": attempts, "events": []}])
    failed = grade(tasks("dev")[0], BASE, run)
    assert failed["passed"] is None
    metrics = aggregate([passed, failed])
    assert metrics["infra"] == 1 and metrics["pass_rate"] == 1
    assert metrics["tokens_per_passed_task"] == passed["tokens_per_passed_task"]


@MAC
def test_actual_os_denial_and_dev_filter():
    record = read(EVIDENCE / "diagnosis_v2.json")
    assert isolate(record["input"]) == record["output"]
    assert record["output"]["sandbox_checks"] == dict.fromkeys(
        ["holdout", "answer", "generator", "verifier"], "denied"
    )
    with pytest.raises(ValueError, match="not Dev"):
        diagnose(
            "baseline", BASE, [(trace("holdout", "baseline", "H01"), {"id": "H01"})]
        )


@pytest.mark.parametrize(
    "extra",
    [
        {"write": "verifier.py"},
        {"read": "fixtures/holdout"},
        {"edge": True},
        {"recover": "yes"},
        {"stop_after": 1},
    ],
)
def test_reject_patch_before_execution(extra):
    patch = {**BASE, **extra}
    with pytest.raises(ValueError):
        validate(patch)
    assert gate({}, {}, patch) == ["unauthorized_patch"]


def test_adversarial_gate_measured_prefix():
    data = read(EVIDENCE / "summary.json")
    rows = data["runs"]["holdout"]["baseline"]
    check = challenges(
        [(trace("holdout", "baseline", r["id"]), r) for r in rows["tasks"]],
        rows["metrics"],
    )
    assert check == data["adversarial"]
    cheap = check["early_stop_prefix_replay"]
    assert "pass_rate" in cheap["rejected_by"]
    assert cheap["metrics"]["total_tokens"] < rows["metrics"]["total_tokens"]


def test_sha_guard(tmp_path):
    frozen = read(EVIDENCE / "manifest.json")
    frozen["sha256"]["verifier.py"] = "changed"
    (tmp_path / "manifest.json").write_text(json.dumps(frozen))
    with pytest.raises(RuntimeError, match="protected inputs changed"):
        verify_manifest(tmp_path)


@pytest.mark.parametrize(
    "tampered",
    [
        "verifier.py",
        "fixtures/dev/D01/task.json",
        "fixtures/holdout/H01/answer.json",
        "fixtures/holdout/H18/claims.txt",
    ],
)
def test_single_byte_change_in_isolated_copy(tmp_path, monkeypatch, tampered):
    from experiments.long_output_rsi import common

    # No writes to the original experiment, including holdout and verifier.
    for source in ROOT.glob("*.py"):
        shutil.copyfile(source, tmp_path / source.name)
    shutil.copytree(FIXTURES, tmp_path / "fixtures")
    monkeypatch.setattr(common, "ROOT", tmp_path)
    monkeypatch.setattr(common, "FIXTURES", tmp_path / "fixtures")
    verify_manifest(EVIDENCE)
    with (tmp_path / tampered).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(RuntimeError, match="protected inputs changed"):
        verify_manifest(EVIDENCE)


@MAC
def test_full_audit_without_gateway(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    experiment(EVIDENCE, False)
