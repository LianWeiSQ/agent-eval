"""Exercise the real CLI without providers, credentials, or network access."""

import json
import shutil
import subprocess
import sys
from base64 import b64encode
from hashlib import sha256
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent_eval import cli, gate_runner, gate_trials
from agent_eval.adapters.openharness import _mount_pack, session_options, snapshot_config
from agent_eval.engine_adapters import ENGINE_ADAPTERS
from agent_eval.openharness_bundle import export_exam_snapshot
from agent_eval.storage import EvalStorage
from agent_eval.verdict import TrialRecord, evaluate_verdict


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def args(tmp_path, baseline="mock:fail", candidate="mock:pass", suite="swe-lite-32", agent="mock"):
    return [
        "run", "--agent", agent, "--baseline", baseline, "--candidate", candidate, "--suite", suite,
        "--report", str(tmp_path / "out"), "--data-dir", str(tmp_path / "data"),
    ]


def invoke(argv, stdin=""):
    return subprocess.run(
        [sys.executable, "-m", "agent_eval", *argv], input=stdin,
        text=True, capture_output=True, timeout=15,
    )


class ParsedReport(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.ids = set()
        self.rows = []
        self.tags = []
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        attributes = dict(attrs)
        assert not {"src", "href"} & attributes.keys()
        if "id" in attributes:
            self.ids.add(attributes["id"])
        if "data-result" in attributes:
            self.rows.append((attributes["data-split"], attributes["data-result"]))


def read_reports(tmp_path):
    out = tmp_path / "out"
    data = json.loads((out / "verdict.json").read_text(encoding="utf-8"))
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "http://" not in html and "https://" not in html
    doc = ParsedReport(html)
    assert doc.tags.count("script") == doc.tags.count("style") == 1
    script = html.split("<script>")[1].split("</script>")[0]
    digest = b64encode(sha256(script.encode()).digest()).decode()
    assert f"script-src 'sha256-{digest}'" in html
    assert {"verdict", "tasks", "cost", "attribution", "config", "uncertainty"} <= doc.ids
    assert {"split-filter", "result-filter"} <= doc.ids
    assert doc.tags.count("select") == 2
    assert doc.rows == [(t["split"], t["result"]) for t in data["tasks"]]
    assert data["decision"] in html and f'退出码 {data["exit_code"]}' in html
    assert all(escape(r) in html for r in data["reasons"])
    assert data["uncertainty_method"] in html
    assert f'(suggested_additional_runs)　{data["suggested_additional_runs"]}' in html
    return data, html


@pytest.mark.parametrize("b,c,expected,code", [
    ("fail", "pass", "SHIP", 0), ("pass", "fail", "REJECT", 1), ("pass", "pass", "INCONCLUSIVE", 3),
])
def test_mock_cli(tmp_path, b, c, expected, code):
    p = invoke([*args(tmp_path, f"mock:{b}", f"mock:{c}"), "--yes"])
    assert p.returncode == code, p.stderr
    assert "64 estimated calls, 64000 estimated tokens" in p.stdout
    assert "Proceed?" not in p.stdout and expected in p.stdout
    assert all(str(tmp_path / "out" / f) in p.stdout for f in ("verdict.json", "report.html"))
    assert not (tmp_path / "data").exists()
    data, html = read_reports(tmp_path)
    assert data["decision"] == expected and data["exit_code"] == code
    assert data["metrics"]["task_count"] == 24 and data["metrics"]["dev"]["task_count"] == 8
    assert data["uncertainty_method"] == "paired_task_bootstrap"
    assert len(data["trials"]) == 64
    assert "未提供 harness_config_summary" in html
    assert data["suggested_additional_runs"] == int(code == 3)
    # Raw observations must reproduce every field of the serialized AE-2 verdict.
    rows = [TrialRecord(**{k: v for k, v in t.items() if k in TrialRecord.__dataclass_fields__})
            for t in data["trials"]]
    assert evaluate_verdict(rows).to_dict().items() <= data.items()


@pytest.mark.parametrize("extra", [
    ["--runs", "0"], ["--aa-runs", "-1"], ["--runs", "invalid"], ["--agent", "missing"],
    ["--suite", "missing"], ["--baseline", "missing"], ["--candidate", "missing"], ["--ye"],
])
def test_cli_errors_are_exit_2(tmp_path, extra):
    p = invoke([*args(tmp_path), *extra, "--yes"])
    assert p.returncode == 2 and p.stderr and "Traceback" not in p.stderr
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("stdin", ["n\n", "", "\n", "no\n", "maybe\n"])
def test_cancel_and_eof_are_safe(tmp_path, stdin):
    p = invoke(args(tmp_path), stdin)
    assert p.returncode == 2 and "Cancelled" in p.stderr
    assert p.stdout.index("estimated tokens") < p.stdout.index("Proceed? [y/N]")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("answer", ["y", " YES ", None])
def test_confirm_before_first_trial(tmp_path, monkeypatch, capsys, answer):
    suite = write(tmp_path / "tasks.json", [{"id": "t", "split": "holdout"}])
    events = []
    original = gate_runner.execute_trial

    def prompt(text):
        assert answer and text.startswith("Proceed? [y/N]")
        events.append("confirm")
        return answer

    def execute(*a):
        if "trial" not in events:
            assert "8 estimated calls, 8000 estimated tokens" in capsys.readouterr().out
            assert events == (["confirm"] if answer else [])
        events.append("trial")
        return original(*a)

    monkeypatch.setattr("builtins.input", prompt)
    monkeypatch.setattr(gate_runner, "execute_trial", execute)
    flags = [] if answer else ["--yes"]
    assert cli.main([*args(tmp_path, suite=suite), "--runs", "3", "--aa-runs", "2", *flags]) == 0
    data, _ = read_reports(tmp_path)
    assert data["run"]["schedule"] == {"baseline": 5, "candidate": 3}
    assert data["uncertainty_method"] == "aa_repeat_noise_band"
    assert [(t["arm"], t["run_index"]) for t in data["trials"]] == [
        ("baseline", 0), ("candidate", 0), ("baseline", 1), ("candidate", 1),
        ("baseline", 2), ("candidate", 2), ("baseline", 3), ("baseline", 4),
    ]


def test_aa_noise_costs_and_config_diff(tmp_path):
    suite = write(tmp_path / "tasks.json", {"tasks": [
        {"task_id": "d", "split": "dev"}, {"task_id": "a", "split": "holdout"},
        {"task_id": "b", "split": "holdout"},
    ]})
    baseline = write(tmp_path / "base.bundle", {
        "solved": True, "cost": 2, "tokens": 200, "duration": 2.5,
        "tasks": {"a": [{"solved": False}, {"solved": True}]},
        "harness_config_summary": {"steps": 10, "same": "keep", "old": None},
    })
    candidate = write(tmp_path / "cand.bundle", {
        "solved": True, "cost": 1, "tokens": 150, "duration": 0.5,
        "harness_config_summary": {"steps": 99},
        "trajectory": {"kernel_protection": {"harness_config_summary": {"steps": 20, "same": "keep"}}},
    })
    p = invoke([*args(tmp_path, baseline, candidate, suite), "--aa-runs", "1", "--yes"])
    assert p.returncode == 0, p.stderr
    assert "9 estimated calls, 1650 estimated tokens" in p.stdout
    data, html = read_reports(tmp_path)
    assert data["metrics"]["noise_band"] == 0.5
    assert data["metrics"]["ci_lower"] == -0.25 and data["metrics"]["ci_upper"] == 0.75
    assert "[-25.00%, +75.00%]" in html and "噪声带 +50.00%" in html
    assert data["totals"] == {"baseline": {"tokens": 1200, "cost": 12}, "candidate": {"tokens": 450, "cost": 3}}
    assert data["metrics"]["baseline"]["cost_per_solved"] == 8 / 3
    assert data["metrics"]["cost_change_ratio"] == -0.625
    assert "1,200" in html and "-62.50%" in html and "2.666667" in html
    assert data["config_diff"] == [{"key": "old", "baseline": None}, {"key": "steps", "baseline": 10, "candidate": 20}]
    assert "steps</td><td>10</td><td>20" in html
    task = data["tasks"][1]
    assert task["result"] == "improved" and task["baseline"]["solved"] == 1
    assert task["tokens_delta"] == -50 and task["duration_delta"] == -2
    assert "-50.00" in html and "-2.000" in html


def test_failure_distribution_and_untrusted_text(tmp_path):
    evil = """</td><script>alert('x' + "&")</script><img src=x onerror=alert(1)>"""
    suite = write(tmp_path / "suite.json", [{"id": evil, "split": "holdout"}] + [
        {"id": k, "split": "dev"} for k in ("env", "agent", "unknown")
    ])
    baseline = write(tmp_path / "b", {"solved": True, "harness_config_summary": {"key": None}})
    candidate = write(tmp_path / "c", {
        "solved": False, "harness_config_summary": {evil: {"x": evil}, "api_key": "never-persist"},
        "tasks": {
            evil: {"p2p_failed_tests": ["regression"], "failure_category": "harness", "attribution_confidence": "high"},
            "env": {"env_failure": True}, "agent": {"failure_category": "model"},
            "unknown": {"failure_category": "unknown"},
        },
    })
    assert cli.main([*args(tmp_path, baseline, candidate, suite), "--yes"]) == 1
    data, html = read_reports(tmp_path)
    assert data["metrics"]["new_p2p_failures"] == [{"task_id": evil, "split": "holdout", "tests": ["regression"]}]
    assert any(evil in r for r in data["reasons"])
    assert evil not in html and escape(evil) in html and "<img" not in html
    assert "never-persist" not in html and "never-persist" not in json.dumps(data)
    assert "1 / 0 / 0 → 0 / 1 / 0" in html
    assert data["trials"][1]["attribution_confidence"] == "high"
    assert data["metrics"]["dev"]["excluded_tasks"] == ["dev/env"]
    for k in ("environment", "harness", "model", "unknown"):
        assert data["failure_distribution"][k] == {"count": 1, "ratio": 0.25}
        assert f"{k}</td><td>1</td><td>25.00%" in html


def test_optional_attribution_feeds_environment_flag(tmp_path, monkeypatch):
    suite = write(tmp_path / "tasks", [{"id": "t", "split": "holdout"}])
    trajectory = {"kernel_protection": {"tool_error_classes": {"env.timeout": 1}}}
    candidate = write(tmp_path / "config", {"solved": False, "trajectory": trajectory})
    attribute = Mock(return_value=SimpleNamespace(category="environment", confidence="high"))
    monkeypatch.setitem(sys.modules, "agent_eval.attribution", SimpleNamespace(attribute_trial=attribute))
    assert cli.main([*args(tmp_path, "mock:pass", candidate, suite), "--yes"]) == 3
    data, _ = read_reports(tmp_path)
    assert attribute.call_args.args[1] == trajectory
    assert data["metrics"]["excluded_tasks"] == ["holdout/t"]
    assert data["trials"][1]["env_failure"] and data["trials"][1]["attribution_confidence"] == "high"
    assert data["tasks"][0]["result"] == "excluded"


def test_attribution_fallback_without_ae3(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "agent_eval.attribution", None)
    task = {"id": "case", "split": "holdout"}
    for values, expected in [({}, "model"), ({"env_failure": True}, "environment"), ({"p2p_ungradable": 1}, "unknown")]:
        record, labels, _ = gate_trials.execute_trial(
            "mock", {"solved": False, **values}, task, "candidate", 0, tmp_path,
        )
        assert labels == {"failure_category": expected, "attribution_confidence": "low"}
        assert record.env_failure == (expected == "environment")


def test_registered_adapter_budget_and_fatal_error(tmp_path, monkeypatch, capsys):
    storage = EvalStorage(tmp_path / "data")
    storage.upsert_suite({"id": "local", "name": "local", "suite_kind": "custom_git"})
    storage.upsert_task({"id": "t", "suite_id": "local", "split": "holdout",
                         "problem_statement": "test", "base_commit": "abc"})
    config = write(tmp_path / "agent.json", {"model_id": "local", "budget": {"estimated_tokens": 777}})
    argv = args(tmp_path, config, config, "local", "openharness")
    fake = Mock()
    fake.execute_git_task.side_effect = RuntimeError("mock engine crashed")
    monkeypatch.setitem(ENGINE_ADAPTERS, "openharness", fake)
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    assert cli.main(argv) == 2
    assert "2 estimated calls, 1554 estimated tokens" in capsys.readouterr().out
    assert not fake.mock_calls
    assert cli.main([*argv, "--yes"]) == 2
    assert "mock engine crashed" in capsys.readouterr().err
    fake.execute_git_task.assert_called_once()
    assert not (tmp_path / "out" / "verdict.json").exists()


@pytest.mark.parametrize("missing,code", [(False, 1), (True, 3)])
def test_registered_bundle_and_p2p_verification(tmp_path, monkeypatch, missing, code):
    pack = export_exam_snapshot(
        tmp_path / "test.bundle", [], version="v1", domain_scope="coding", parent_sha256=None,
        tools_manifest=None, exam_kind="test", preset="guarded-fix",
    )
    if missing:
        zipped = Path(shutil.make_archive(str(tmp_path / "archive"), "zip", pack))
        pack = zipped.rename(tmp_path / "archive.bundle")
    workdir = tmp_path / "work"
    workdir.mkdir()
    _mount_pack(workdir, pack)
    assert (workdir / ".openharness/manifest.json").is_file()
    suite = write(tmp_path / "suite", [
        {"id": "t", "split": "holdout", "problem_statement": "fix", "base_commit": "123",
         "gold_patch": "solution", "test_patch": "hidden tests"},
    ])
    fake = Mock()
    fake.execute_git_task.side_effect = [
        {"model_patch": "private patch", "duration_s": 1,
         "trajectory": {"metadata": {"openharness_kernel": {"harness_config_summary": {"steps": i}}},
                        "usage": {"total_tokens": 100, "estimated_cost": 0}}}
        for i in (1, 2)
    ]
    monkeypatch.setitem(ENGINE_ADAPTERS, "openharness", fake)
    grade = {"resolved": True, "f2p_pass": 1, "f2p_total": 1, "p2p_pass": 1, "p2p_total": 1, "p2p_failed": []}
    grading = Mock(side_effect=[
        grade,
        {**grade, "resolved": False, "p2p_pass": 0, "p2p_failed": ["node"],
         "graded": {"node": "missing" if missing else "failed"}},
    ])
    monkeypatch.setattr(gate_trials, "verify_local_git_task", grading)
    assert cli.main([*args(tmp_path, str(pack), str(pack), suite, "openharness"), "--yes"]) == code
    snapshot = fake.execute_git_task.call_args.kwargs["snapshot"]
    config = snapshot_config(snapshot)
    assert config["experience_pack_path"] == str(pack.resolve())
    assert config["strict"] and session_options("G2", config, snapshot)["preset"] == "guarded-fix"
    assert grading.call_args.kwargs["model_patch"] == "private patch"
    assert not {"gold_patch", "test_patch"} & fake.execute_git_task.call_args.kwargs["task"].keys()
    assert grading.call_args.kwargs["task"]["test_patch"] == "hidden tests"
    data, html = read_reports(tmp_path)
    assert "private patch" not in html and "private patch" not in json.dumps(data)
    assert data["config_diff"] == [{"key": "steps", "baseline": 1, "candidate": 2}]
    assert data["metrics"]["cost_unit"] == "tokens"
    assert data["trials"][1]["p2p_ungradable"] == int(missing)
    assert data["trials"][1]["p2p_failed_tests"] == ([] if missing else ["node"])


@pytest.mark.skipif(not shutil.which("node"), reason="Optional JS execution check requires Node")
def test_filters_combine_and_reset(tmp_path):
    suite = write(tmp_path / "tasks", [{"id": "a", "split": "dev"}, {"id": "b", "split": "holdout"}])
    candidate = write(tmp_path / "config", {"solved": True, "tasks": {"a": {"solved": False}}})
    assert cli.main([*args(tmp_path, candidate=candidate, suite=suite), "--yes"]) == 0
    _, html = read_reports(tmp_path)
    script = html.split("<script>")[1].split("</script>")[0]
    datasets = [{"dataset": {"split": s, "result": r}} for s, r in ParsedReport(html).rows]
    js = """
        const elements = {};
        const document = {
          getElementById: id => elements[id] ??= {value: '', addEventListener(event, fn) { this[event] = fn; }},
          querySelectorAll: selector => selector === '#tasks tbody tr' ? DATASETS : []
        };
        SCRIPT
        function change(id, value) {
          elements[id].value = value;
          elements[id].change();
          return rows.map(row => !row.hidden);
        }
        console.log(JSON.stringify([
          change('split-filter', 'dev'), change('result-filter', 'improved'),
          change('split-filter', ''), change('result-filter', '')
        ]));
    """.replace("DATASETS", json.dumps(datasets)).replace("SCRIPT", script)
    output = subprocess.check_output(["node", "-e", js], text=True, timeout=10)
    assert json.loads(output) == [[True, False], [False, False], [False, True], [True, True]]
