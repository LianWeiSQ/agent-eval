"""Publish a CLI verdict to GitHub before applying the caller's CI policy."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from html import escape
from http.client import HTTPException
from pathlib import Path

MARKER = "<!-- agent-eval-gate-verdict -->"
DECISIONS = {0: "SHIP", 1: "REJECT", 2: "ERROR", 3: "INCONCLUSIVE"}


def markdown(text: str) -> str:
    """Keep paths and task IDs on one line, without links, mentions or table breaks."""
    text = escape(" ".join(text.splitlines()), quote=False)
    return text.translate({ord(c): f"&#{ord(c)};" for c in "\\|`@[]*~"})


def number(value: float | None, spec: str = ".2%") -> str:
    return "—" if value is None else format(value, spec)


def summary(code: int, verdict: dict | None, error: str = "") -> str:
    rows = [
        ("退出码", str(code)),
        ("基线 → 候选", f"{markdown(os.environ['AE_BASELINE'])} → {markdown(os.environ['AE_CANDIDATE'])}"),
        ("引擎 / 题集", f"{markdown(os.environ['AE_AGENT'])} / {markdown(os.environ['AE_SUITE'])}"),
    ]
    reasons = [error]
    if verdict is not None:
        m = verdict["metrics"]
        baseline, candidate = m["baseline"], m["candidate"]
        interval = "区间"
        if verdict["uncertainty_method"] == "paired_task_bootstrap":
            interval = f"{m['config']['confidence_level']:.0%} 置信区间"
        failures = "，".join(
            f"{name} {data['count']} ({number(data['ratio'])})"
            for name, data in verdict["failure_distribution"].items()
        )
        rows.extend([
            ("有效盲测题数", f"{m['valid_task_count']} / {m['task_count']}"),
            ("通过率", f"{number(baseline['pass_rate'])} → {number(candidate['pass_rate'])}"),
            ("通过率差值", number(m["delta_pass_rate"], "+.2%")),
            (interval, f"[{number(m['ci_lower'], '+.2%')}, {number(m['ci_upper'], '+.2%')}]"
                       f" ({verdict['uncertainty_method']})"),
            ("噪声带", number(m["noise_band"])),
            (f"每解成本 ({m['cost_unit']})", f"{number(baseline['cost_per_solved'], '.6g')} → "
                                         f"{number(candidate['cost_per_solved'], '.6g')}"),
            ("每解成本变化", number(m["cost_change_ratio"], "+.2%")),
            ("失败归因（全部试验）", failures),
            ("建议追加运行次数", str(verdict["suggested_additional_runs"])),
        ])
        reasons = verdict["reasons"]
    lines = [
        f"## agent-eval · {DECISIONS[code]}", "",
        "| 指标 | 结果 |", "| --- | --- |",
        *(f"| {key} | {value} |" for key, value in rows),
        "", "### 判定理由", "",
        *(f"- {markdown(reason)}" for reason in reasons),
    ]
    return "\n".join(lines) + "\n"


def update_comment(token: str, body: str) -> None:
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
    number = int(event["number"])
    api = os.environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")
    issues = f"/repos/{os.environ['GITHUB_REPOSITORY']}/issues"

    def request(method: str, path: str):
        req = urllib.request.Request(
            api + path, method=method,
            data=None if method == "GET" else json.dumps({"body": MARKER + "\n" + body}).encode(),
            headers={"Accept": "application/vnd.github+json", "Content-Type": "application/json"},
        )
        req.add_unredirected_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(req, timeout=10) as response:
            if method == "GET":
                return json.load(response)

    page = 1
    login = None
    while True:
        comments = request("GET", f"{issues}/{number}/comments?per_page=100&page={page}")
        for comment in comments:
            if not (comment.get("body") or "").startswith(MARKER):
                continue
            # A contributor can copy the marker. Only edit the bot's own
            # comment or the authenticated user's when using a personal token.
            author = comment["user"]["login"]
            if author != "github-actions[bot]":
                if login is None:
                    try:
                        login = request("GET", "/user")["login"]
                    except urllib.error.HTTPError as exc:
                        if exc.code != 403:
                            raise
                        login = ""  # The built-in token is an installation token.
                if author != login:
                    continue
            request("PATCH", f"{issues}/comments/{int(comment['id'])}")
            return
        if len(comments) < 100:
            break
        page += 1
    request("POST", f"{issues}/{number}/comments")


def comment_if_requested(token: str, body: str) -> None:
    if os.environ.get("GITHUB_EVENT_NAME") != "pull_request" or os.environ["AE_COMMENT_ON_PR"] not in {"true", "auto"}:
        return
    if not token:
        print("Skipping PR comment without a token. See the job summary.")
        return
    try:
        update_comment(token, body)
    except urllib.error.HTTPError as exc:
        print(f"::warning::PR comment unavailable (HTTP {exc.code}). "
              "Check pull-requests: write or fork restrictions. See the job summary.")
    except (OSError, HTTPException, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"::warning::PR comment unavailable ({type(exc).__name__}). See the job summary.")


def evaluate(workspace: Path, out: Path) -> tuple[int, dict]:
    args = ["agent-eval", "run", "--yes"]
    for name in ("agent", "baseline", "candidate", "suite", "runs", "aa-runs"):
        key = "AE_" + name.upper().replace("-", "_")
        args.append(f"--{name}={os.environ[key]}")
    # The action checkout and installed package are independent of the caller's data.
    env = os.environ.copy()
    env.setdefault("AGENT_EVAL_DATA_DIR", str(workspace / ".data"))
    for key in ("GITHUB_TOKEN", "GH_TOKEN", "GITHUB_OUTPUT", "GITHUB_ENV", "GITHUB_STEP_SUMMARY", "GITHUB_PATH"):
        env.pop(key, None)
    out.mkdir(parents=True, exist_ok=True)
    # Never interpret last run's verdict as a new result after a CLI failure.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        result = subprocess.run([*args, "--report", tmp], cwd=workspace, env=env,
                                capture_output=True, text=True, errors="replace")
        for line in (result.stdout + result.stderr).splitlines():
            print("[agent-eval]", line.replace(tmp, str(out)))
        code = result.returncode
        if code == 2 or code not in DECISIONS:
            raise ValueError(f"agent-eval run exited with {code}. See the workflow log.")
        verdict = json.loads((Path(tmp) / "verdict.json").read_text(encoding="utf-8"))
        if verdict["exit_code"] != code or verdict["decision"] != DECISIONS[code]:
            raise ValueError("CLI exit code and verdict disagree.")
        for name in ("report.html", "verdict.json"):
            (Path(tmp) / name).replace(out / name)
        return code, verdict


def run() -> None:
    token = os.environ.pop("AE_GITHUB_TOKEN", "")
    workspace = Path(os.environ["GITHUB_WORKSPACE"]).resolve()
    paths = {"report-dir": "", "report-html": "", "verdict-json": ""}
    try:
        out = (workspace / os.environ["AE_REPORT_DIR"]).resolve()
        # Paths go into line-oriented runner files and upload-artifact glob patterns.
        if workspace not in out.parents or any(c in str(out) for c in "\r\n*?[]\\"):
            raise ValueError("Expected a literal report subdirectory inside GITHUB_WORKSPACE.")
        paths["report-dir"] = str(out)
        if os.environ["AE_COMMENT_ON_PR"] not in {"true", "false", "auto"}:
            raise ValueError("Expected comment-on-pr to be auto, true or false.")
        code, verdict = evaluate(workspace, out)
        body = summary(code, verdict)
        paths["report-html"] = str(out / "report.html")
        paths["verdict-json"] = str(out / "verdict.json")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        code = 2
        body = summary(code, None, str(exc))
        # Give the always-run upload step a fresh diagnostic, never stale files.
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=os.environ.get("RUNNER_TEMP"),
                                         prefix="agent-eval-error-", suffix=".md", delete=False) as diagnostic:
            diagnostic.write(body)
            paths["error-summary"] = diagnostic.name
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        for key, value in {"decision": DECISIONS[code], "exit-code": code, **paths}.items():
            print(f"{key}={value}", file=output)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as output:
        output.write(body)
    comment_if_requested(token, body)


def enforce() -> int:
    code = os.environ.get("AE_EXIT_CODE", "")
    strict = os.environ["AE_FAIL_ON_INCONCLUSIVE"]
    if code not in {"0", "1", "2", "3"} or strict not in {"true", "false"}:
        return 2
    return 0 if code == "3" and strict == "false" else int(code)


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        run()
    elif sys.argv[1:] == ["enforce"]:
        sys.exit(enforce())
    else:
        sys.exit(2)
