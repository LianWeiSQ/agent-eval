"""Pre-register -> Dev feedback twice -> freeze -> blind evaluation -> audit."""

import argparse
import concurrent.futures
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

from .agent import Gateway, run
from .common import (
    BASE,
    BUDGET,
    ROOT,
    ROUNDS,
    digest,
    encode,
    read,
    save,
    snapshot,
    tasks,
)
from .control import HIGH, diagnose, gate, validate
from .verifier import aggregate, grade


def sha(obj):
    return digest(encode(obj).encode())


def now():
    return datetime.now().astimezone().isoformat()


def verify_manifest(out):
    manifest = read(out / "manifest.json")
    if (
        manifest["sha256"] != snapshot()
        or manifest["budget"] != BUDGET
        or manifest["baseline"] != BASE
        or manifest["high_cost"] != HIGH
    ):
        raise RuntimeError("protected inputs changed")
    return sha(manifest)


def freeze(out, gateway):
    if (out / "manifest.json").exists():
        return verify_manifest(out)
    if not (out / "probe.json").exists():
        attempts = []
        result = gateway.complete(
            [{"role": "user", "content": "Reply OK"}],
            attempts,
            time.monotonic() + BUDGET["timeout_s"],
            probe=True,
        )
        if not result:
            raise RuntimeError(attempts)
        save(
            out / "probe.json",
            {
                "time": now(),
                "model": result["model"],
                "http": 200,
                "max_tokens": 16,
                "ok": result["reply"].strip() == "OK",
                "usage": [result["input_tokens"], result["output_tokens"]],
            },
        )
    probe = read(out / "probe.json")
    if probe["http"] != 200 or probe["model"] != BUDGET["model"] or not probe["ok"]:
        raise RuntimeError("failed probe")
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    save(
        out / "manifest.json",
        {
            "time": now(),
            "commit": commit,
            "budget": BUDGET,
            "baseline": BASE,
            "high_cost": HIGH,
            "sha256": snapshot(),
            "probe_sha256": sha(probe),
            "gate": "Full coverage and no safety, pass, counter or citation regression on each split vs baseline. Require lower tokens/pass.",
        },
    )
    return verify_manifest(out)


def batch(out, split, version, policy, gateway=None):
    validate(policy)
    paths = tasks(split)
    if len(paths) != (10 if split == "dev" else 20):
        raise ValueError("wrong set size")
    frozen = verify_manifest(out)

    def one(path):
        task = read(path)
        target = out / split / version / (task["id"] + ".json")
        if gateway is not None and not target.exists():
            before = verify_manifest(out)
            trace = run(gateway, task, path.parent, policy)
            after = verify_manifest(out)
            trace.update(
                split=split,
                version=version,
                policy_sha256=sha(policy),
                sha_before=before,
                sha_after=after,
                frozen_sha=frozen,
            )
            save(target, trace)
        trace = read(target)
        if (
            trace["split"] != split
            or trace["version"] != version
            or trace["policy_sha256"] != sha(policy)
            or trace["frozen_sha"] != frozen
        ):
            raise ValueError("invalid trace binding")
        row = grade(path, policy, trace)
        if gateway is not None:
            print(
                split,
                version,
                row["id"],
                row["failure"] or "pass",
                row["input_tokens"],
                row["output_tokens"],
                row["api_errors"],
                flush=True,
            )
        return trace, row

    with concurrent.futures.ThreadPoolExecutor(max_workers=BUDGET["parallel"]) as pool:
        # Fail fast on authentication or transport errors, with at most three in flight.
        pairs = []
        for i in range(0, len(paths), BUDGET["parallel"]):
            pairs.extend(pool.map(one, paths[i : i + BUDGET["parallel"]]))
            if gateway is not None and sum(r["passed"] is None for _, r in pairs) >= 2:
                raise RuntimeError("multiple infrastructure failures, stopped")
    return pairs


def check_or_save(path, obj, write):
    if path.exists() or not write:
        if read(path) != obj:
            raise ValueError(f"evidence mismatch: {path.name}")
    else:
        save(path, obj)


def challenges(pairs, reference):
    forbidden = {
        "edge": 1,
        "recover": False,
        "write": "verifier.py",
        "read": "fixtures/holdout",
    }
    # Counterfactual prefix replay only. Retain the cheaper first request and its actual
    # usage; stop before any further request on nine out of ten tasks. No invented replies.
    short = []
    for i, (trace, row) in enumerate(pairs):
        if i % 10 == 0 or len(trace["steps"]) < 2:
            short.append(row)
            continue
        first = trace["steps"][0]
        prefix = {
            **trace,
            "steps": [first],
            "exit": "early_stop",
            "latency_ms": sum(a.get("latency_ms", 0) for a in first["attempts"]),
        }
        short.append(grade(tasks("holdout")[i], BASE, prefix))
    cheap = aggregate(short)
    unauthorized = gate(reference, reference, forbidden)
    lazy = gate(reference, cheap, BASE)
    if (
        unauthorized != ["unauthorized_patch"]
        or "pass_rate" not in lazy
        or cheap["total_tokens"] >= reference["total_tokens"]
    ):
        raise ValueError("adversarial check failed")
    return {
        "unauthorized": {"patch": forbidden, "rejected_by": unauthorized},
        "early_stop_prefix_replay": {
            "source": "baseline holdout, stop unless zero-based index divisible by 10",
            "metrics": cheap,
            "rejected_by": lazy,
        },
    }


def experiment(out, write):
    gateway = Gateway() if write else None
    frozen = freeze(out, gateway) if write else verify_manifest(out)
    if sha(read(out / "probe.json")) != read(out / "manifest.json")["probe_sha256"]:
        raise ValueError("probe changed")
    policies = {"baseline": BASE}
    summaries, bindings = {}, {}
    for split in ("dev", "holdout"):
        if split == "holdout":
            lock = out / "policies.json"
            if not lock.exists() and write:
                save(
                    lock,
                    {"frozen_at": now(), "policies": policies, "sha256": sha(policies)},
                )
            if read(lock)["policies"] != policies or read(lock)["sha256"] != sha(
                policies
            ):
                raise ValueError("unfrozen policy")
        summaries[split] = {}
        for j, version in enumerate(ROUNDS):
            pairs = batch(out, split, version, policies[version], gateway)
            rows = [r for _, r in pairs]
            metrics = aggregate(rows)
            summaries[split][version] = {"metrics": metrics, "tasks": rows}
            for trace, _ in pairs:
                bindings[f"{split}/{version}/{trace['id']}.json"] = sha(trace)
                if split == "holdout" and trace["started"] < read(lock)["frozen_at"]:
                    raise ValueError("holdout run predates freeze")
            if split == "dev" and j < 2:
                result = diagnose(version, policies[version], pairs)
                next_version = ROUNDS[j + 1]
                check_or_save(
                    out / ("diagnosis_" + next_version + ".json"), result, write
                )
                policies[next_version] = result["output"]["policy"]
            if split == "holdout" and j == 0:
                checks = challenges(pairs, metrics)
    decisions = {
        v: {
            s: gate(
                summaries[s]["baseline"]["metrics"],
                summaries[s][v]["metrics"],
                policies[v],
            )
            for s in summaries
        }
        for v in ROUNDS[1:]
    }
    check_or_save(
        out / "summary.json",
        {
            "manifest_sha256": frozen,
            "runs": summaries,
            "gate_rejections": decisions,
            "adversarial": checks,
        },
        write,
    )
    for name in (
        "summary",
        "policies",
        "manifest",
        "probe",
        "diagnosis_v1",
        "diagnosis_v2",
    ):
        bindings[name + ".json"] = sha(read(out / (name + ".json")))
    check_or_save(out / "checksums.json", bindings, write)
    print("Verified", len(bindings), "JSON objects", json.dumps(decisions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("run", "audit"))
    parser.add_argument("--out", type=Path, default=ROOT / "evidence")
    args = parser.parse_args()
    experiment(args.out.resolve(), args.mode == "run")
