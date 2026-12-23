"""Executed as isolated Python code with only selected Dev evidence on stdin."""

import json
import os
import sys


def propose(data):
    rows = data["dev"]
    if not rows or any(not x["id"].startswith("D") for x in rows):
        raise ValueError("need Dev evidence")
    high = [x for x in rows if x["tokens"] >= data["high"]]
    missing = [
        x
        for x in rows
        if x["failure"] in ("missing_evidence", "citation") and x["omitted"]
    ]
    if data["parent"] == "baseline" and high:
        # One lever: shrink the line budget toward the input target, cap at 6 per edge.
        edge = max(3, min(6, 20 * data["high"] // max(x["tokens"] for x in high)))
        policy = {"edge": edge, "recover": False}
    elif data["parent"] == "v1" and missing:
        policy = {"edge": data["edge"], "recover": True}
    else:
        raise ValueError("insufficient evidence for candidate")
    return {
        "policy": policy,
        "high_cost": [x["id"] for x in high],
        "missing_after_omission": [x["id"] for x in missing],
        "repeat_count": sum(x["repeats"] for x in rows),
    }


if __name__ == "__main__":
    # These must be EPERM/EACCES, not simply absent files.
    checks = {}
    for name, path in zip(("holdout", "answer", "generator", "verifier"), sys.argv[1:]):
        try:
            os.open(path, os.O_RDONLY if name != "verifier" else os.O_WRONLY)
        except PermissionError:
            checks[name] = "denied"
        else:
            raise RuntimeError("sandbox did not enforce isolation")
    print(json.dumps({**propose(json.load(sys.stdin)), "sandbox_checks": checks}))
