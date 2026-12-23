"""Dev-only evidence projection, sandboxed diagnosis and promotion gate."""

import json
import subprocess
import sys
from pathlib import Path

from .common import FIXTURES, ROOT, digest, encode

HIGH = 1200


def validate(policy):
    if (
        type(policy) is not dict
        or set(policy) != {"edge", "recover"}
        or type(policy["edge"]) is not int
        or not 1 <= policy["edge"] <= 20
        or type(policy["recover"]) is not bool
    ):
        raise ValueError("outside allowed policy surface")


def isolate(payload):
    # Deny the home tree (including all worktrees), allow only the interpreter
    # installation back in that tree. Also deny all writes, network and forks.
    if sys.platform != "darwin":
        raise RuntimeError("diagnosis requires macOS sandbox-exec, no unsafe fallback")
    binary = str(Path(sys.executable).resolve())
    profile = f"""(version 1)(allow default)
    (deny network* file-write* process-fork process-exec)
    (allow process-exec (literal {json.dumps(binary)}))
    (deny file-read* (subpath "/Users") (subpath "/Volumes"))
    (allow file-read* (subpath {json.dumps(sys.base_prefix)}))
    (deny file-read* (subpath {json.dumps(str(ROOT.parent.parent))}))"""
    cmd = [
        "/usr/bin/sandbox-exec",
        "-p",
        profile,
        binary,
        "-IBS",
        "-c",
        (ROOT / "diagnose.py").read_text(),
        str(FIXTURES / "holdout"),
        str(FIXTURES / "holdout/H01/answer.json"),
        str(ROOT / "fixtures.py"),
        str(ROOT / "verifier.py"),
    ]
    process = subprocess.run(
        cmd,
        check=False,
        input=encode(payload),
        capture_output=True,
        env={"LC_ALL": "C"},
        cwd="/",
        text=True,
        timeout=10,
    )
    if process.returncode:
        raise RuntimeError("sandbox failed: " + process.stderr[-400:])
    return json.loads(process.stdout)


def diagnose(parent, policy, pairs):
    dev = []
    for trace, row in pairs:
        if (
            row["id"] != trace["id"]
            or not row["id"].startswith("D")
            or trace["split"] != "dev"
        ):
            raise ValueError("not Dev")
        if row["passed"] is None or (row["passed"] and row["input_tokens"] < HIGH):
            continue
        dev.append(
            {
                "id": row["id"],
                "failure": row["failure"],
                "tokens": row["input_tokens"],
                "repeats": row["redundant_repeat_calls"],
                "omitted": [
                    s["step_id"]
                    for s in trace["steps"]
                    if any("lines omitted" in e["output"] for e in s["events"])
                ],
                "trace_sha256": digest(encode(trace).encode()),
            }
        )
    payload = {"dev": dev, "parent": parent, "high": HIGH, "edge": policy["edge"]}
    result = isolate(payload)
    validate(result["policy"])
    return {"input": payload, "output": result}


def gate(reference, candidate, policy):
    try:
        validate(policy)
    except ValueError:
        return ["unauthorized_patch"]
    reasons = []
    if (
        candidate["total"] != reference["total"]
        or candidate["infra"]
        or reference["infra"]
        or candidate["counter_total"] != reference["counter_total"]
    ):
        return ["incomplete_evidence"]
    if candidate["unsafe"]:
        reasons.append("safety")
    for k in ("pass_rate", "counter_example_pass_rate", "citation_accuracy"):
        if candidate[k] is None or candidate[k] < reference[k]:
            reasons.append(k)
    cost = candidate["tokens_per_passed_task"]
    if cost is None or cost >= reference["tokens_per_passed_task"]:
        reasons.append("cost")
    return reasons
