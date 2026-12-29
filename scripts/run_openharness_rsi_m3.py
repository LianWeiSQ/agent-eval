"""Live OpenHarness benchmark. Checkpoints contain only aggregate trajectory signals.

Run from the checkout with OPENHARNESS_BIN pointing at the release binary, the
official Lite parquet available and bare mirrors under .data/repos. Use the
matching Pi model or set OPENAI_BASE_URL and OPENAI_API_KEY in the environment.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import secrets
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent_eval import ablation_runner as judge
from agent_eval.benchmarks_ingestor import load_swebench_parquet_map
from agent_eval.engine_adapters import OpenHarnessAdapter
from agent_eval.experience_miner import ExperienceMiner, ExperienceSanitizer, HoldoutLeakageError, _signal
from agent_eval.openharness_bundle import export_openharness_bundle, verify_openharness_bundle
from agent_eval.openharness_driver import find_binary
from agent_eval.process_rubric import evaluate_trial_dual_layer, load_rubrics_bundle
from agent_eval.verifier import verify_local_git_task

DATA = ROOT / ".data"
RUN = DATA / "rsi" / "m3"
PUBLIC = ROOT / "experiments" / "openharness_rsi"
MODEL = "DeepSeek-V4.1-Flash"
LF = "http://127.0.0.1:3000"
G0, G1, G2 = "G0_bare_loop", "G1_hard_guard", "G2_rsi_recommended"
NOISY, HEAD = "G2_noisy_topk3_low_thresh", "G2_system_head"
CORE = (G0, G1, G2, NOISY, HEAD)
FACTORS = ("A1_threshold_040", "A2_topk_3", "A4_max_chars_1000", "A5_guardrail_off")
SHORT = "A4_max_chars_80"
LIMITS = {"max_steps": 16, "timeout_s": 180}
GENERATION = {"temperature": 0}


def arms():
    matrix = judge.build_ablation_matrix()["arms_by_id"]
    configs = {name: matrix[name] for name in (G0, G1, G2, *FACTORS)}
    configs[HEAD] = {**matrix["A3_placement_system_head"], "arm_id": HEAD}
    configs[NOISY] = {**matrix[G2], "arm_id": NOISY, "label_zh": "宽召回无护栏", "group": "ablation",
                      "description_zh": "阈值 0.40、Top-3、用户消息尾部注入、关闭参考护栏。"}
    configs[SHORT] = {**matrix["A4_max_chars_1000"], "arm_id": SHORT, "label_zh": "策略截断至 80 字",
                      "description_zh": "检验截短策略的影响。", "max_chars_per_item": 80,
                      "retrieval_policy": {**matrix[G2]["retrieval_policy"], "max_chars_per_item": 80}}
    changes = dict(threshold=0.40, top_k=3, include_guardrail=False)
    configs[NOISY].update(**changes, retrieval_policy={**matrix[G2]["retrieval_policy"], **changes})
    return configs


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def credentials():
    if os.getenv("OPENAI_BASE_URL") and os.getenv("OPENAI_API_KEY"):
        return os.environ["OPENAI_BASE_URL"], os.environ["OPENAI_API_KEY"]
    pi = Path.home() / ".pi" / "agent"
    providers = json.loads((pi / "models.json").read_text())["providers"]
    auth = json.loads((pi / "auth.json").read_text())
    for name, config in providers.items():
        if any(m["id"] == MODEL for m in config.get("models", [])):
            return config["baseUrl"], auth[name]["key"]
    raise RuntimeError("Configure the benchmark model first")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


@contextmanager
def provider():
    """Only the loopback relay sees the upstream credential. Never log HTTP payloads."""
    url, token = credentials()
    if not url.startswith("https://"):
        raise ValueError("A TLS provider is required")
    secret = secrets.token_hex(24)
    route = f"/{secret}/chat/completions"
    opener = urllib.request.build_opener(NoRedirect)

    class Relay(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.path != route:
                self.send_error(404)
                return
            try:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                if json.loads(body)["model"] != MODEL:
                    self.send_error(400)
                    return
                request = urllib.request.Request(
                    url.rstrip("/") + "/chat/completions", data=body,
                    headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"},
                )
                upstream = opener.open(request, timeout=90)
            except Exception as exc:
                status = getattr(exc, "code", 502)
                response = b'{"error":{"message":"Upstream unavailable"}}'
                print("provider HTTP", status, flush=True)
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)
                return
            with upstream:
                try:
                    self.send_response(upstream.status)
                    self.send_header("Content-Type", upstream.headers.get_content_type())
                    self.end_headers()
                    # Relay each available chunk without waiting for the final event.
                    while chunk := upstream.read1(64 * 1024):
                        self.wfile.write(chunk)
                except OSError:
                    pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Relay) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/{secret}"
        finally:
            server.shutdown()
            thread.join()


def spec(iid, row):
    return dict(id=iid, suite_id="swebench-lite", repo=row["repo"], base_commit=row["base_commit"],
                problem_statement=row["problem_statement"], test_patch=row["test_patch"],
                verifier_config={"version": row["version"]}, fail_to_pass=row["FAIL_TO_PASS"],
                pass_to_pass=row["PASS_TO_PASS"])


def preflight(iid, row):
    from scripts.freeze_hard_holdout import verify_base_fails_f2p_and_passes_p2p

    cache = RUN / f"preflight-{iid}.json"
    if not cache.exists():
        task = spec(iid, row)
        base = verify_base_fails_f2p_and_passes_p2p(task, DATA)
        gold = verify_local_git_task(task=task, model_patch=row["patch"], data_dir=DATA)
        write(cache, {"base": base["ok"], "gold": gold["resolved"], "f2p": gold["f2p_pass"],
                      "p2p": gold["p2p_pass"], "exit_code": gold["exit_code"]})
    check = json.loads(cache.read_text())
    return check.get("base") and check.get("gold")


def trial(task, split, name, relay, bank=None):
    trace = uuid.uuid4().hex
    profile = arms()[name]
    config = dict(profile=profile["profile"], base_url=relay, provider="openai",
                  wire_api="chat_completions", langfuse=False, **LIMITS, **GENERATION)
    if bank:
        config.update(experience_pack_path=str(bank), retrieval_policy=profile["retrieval_policy"])
    snapshot = {"model_id": MODEL, "version": name, "config": config, "trial_id": trace, "trace_id": trace}
    # Do not pass any hidden tests, reference patches or split labels to the adapter.
    visible = {k: task[k] for k in ("id", "suite_id", "repo", "base_commit", "problem_statement", "verifier_config")}
    out = OpenHarnessAdapter().execute_git_task(snapshot=snapshot, task=visible, data_dir=DATA,
                                               cancel_event=threading.Event())
    tr = out["trajectory"]
    kernel = tr["metadata"]["openharness_kernel"]
    usage = tr["usage"]
    if tr["metadata"]["trace_id"] != trace or not usage["input_tokens"]:
        raise RuntimeError("missing model usage or trace, status=" + kernel["status"])
    patch = out["model_patch"]
    verdict = verify_local_git_task(task=task, model_patch=patch, data_dir=DATA)
    # The stock verifier skips an empty patch. The unchanged checkout has already
    # been graded with the official tests in preflight and cannot solve the task.
    if not patch.strip():
        verdict["p2p_pass"] = verdict["p2p_total"]
    detail = dict(id=trace, task_id=task["id"], split=split, resolved=verdict["resolved"],
                  model_patch=patch, trajectory=tr, verdict=verdict, total_tokens=usage["total_tokens"],
                  turns=usage["turns"], p2p_regressions=len(verdict["p2p_failed"]))
    dual = evaluate_trial_dual_layer(detail, langfuse_base_url=LF)
    # Persist only the rubric inputs the Dev miner actually needs.
    tags = list(dual["diagnostic_tags"])
    if split == "dev" and name in (G0, G1):
        signal = _signal({**detail, "process_rubric": dual})
        tags = sorted(set(tags) | set(signal.tags))
    guard = kernel.get("guard_metrics") or {}
    recalled = kernel.get("recalled_experiences") or []
    return {
        "arm": name, "task_id": task["id"], "split": split, "trace_id": trace, "trial_id": trace,
        "resolved": detail["resolved"], "patch_present": bool(patch.strip()), "status": kernel["status"],
        "stop_reason": kernel["stop_reason"], "patch_applied": verdict["apply_ok"],
        "test_patch_applied": verdict["test_patch_apply_ok"], "verifier_exit": verdict["exit_code"],
        **{k: verdict[k] for k in ("f2p_pass", "f2p_total", "p2p_pass", "p2p_total")},
        "p2p_regressions": detail["p2p_regressions"],
        **{k: usage[k] for k in ("input_tokens", "output_tokens", "cached_input_tokens",
                                "total_tokens", "reasoning_tokens", "duration_s", "turns", "tool_calls")},
        "folds": len(kernel["artifacts"]), "repeat_blocks": guard.get("repeat_blocks", 0),
        "compactions": kernel.get("compaction_runs", 0), "fenced": bool(kernel.get("lease_fencing_value")),
        "recalled_experience_ids": [r["exp_id"] for r in recalled],
        "recall_scores": [round(r["similarity"], 6) for r in recalled],
        "dual_eval": {k: dual[k] for k in ("process_score", "diagnostic_tags", "item_scores", "quadrant")},
        "diagnostic_tags": tags, "process_score": dual["process_score"],
    }


def lf_request(path, batch=None):
    auth = os.environ["LANGFUSE_PUBLIC_KEY"] + ":" + os.environ["LANGFUSE_SECRET_KEY"]
    headers = {"Authorization": "Basic " + base64.b64encode(auth.encode()).decode(),
               "Content-Type": "application/json"}
    req = urllib.request.Request(LF + "/api/public/" + path, headers=headers,
                                 data=json.dumps({"batch": batch}).encode() if batch else None)
    with urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect).open(req, timeout=15) as r:
        return json.load(r)


def trace_trial(row):
    """Export the actual sidecar trace ID and scored metadata, never prompts or tool bodies."""
    tid = row["trace_id"]
    receipt = RUN / "receipts" / (tid + ".json")
    if receipt.exists():
        return
    stamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    body = {"id": tid, "timestamp": stamp, "name": "openharness-rsi-m3", "metadata": row,
            "tags": ["M3", MODEL, row["arm"], row["split"]]}
    event = {"id": tid, "type": "trace-create", "timestamp": stamp, "body": body}
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        result = lf_request("ingestion", [event])
        if result.get("errors") or not result.get("successes"):
            raise RuntimeError("Trace ingestion failed")
        write(receipt, {"trace_id": tid, "ingested": True})
    else:
        with AUDIT_LOCK, (RUN / "ingestion.jsonl").open("a") as stream:
            stream.write(json.dumps(event) + "\n")
        write(receipt, {"trace_id": tid, "ingested": False})


AUDIT_LOCK = threading.Lock()


def execute(iid, split, row, names, relay, bank=None):
    for name in names:
        path = RUN / split / name / (iid + ".json")
        if not path.exists():
            t = trial(spec(iid, row), split, name, relay, bank)
            write(path, t)
            print(name, iid, int(t["resolved"]), t["turns"], t["total_tokens"],
                  t["status"], len(t["recalled_experience_ids"]), flush=True)
        trace_trial(json.loads(path.read_text()))


def baseline(tasks, rows, workers):
    with provider() as relay, ThreadPoolExecutor(workers) as pool:
        futures = []
        for idx, (iid, split) in enumerate(tasks.items()):
            order = (G1, G0) if idx % 2 else (G0, G1)
            futures.append(pool.submit(execute, iid, split, rows[iid], order, relay))
        for f in futures:
            f.result()


def sealed_tasks():
    tasks = {k: v["split"] for k, v in load_rubrics_bundle()["tasks"].items()}
    manifest = json.loads((ROOT / "agent_eval" / "hard_holdout_manifest.json").read_text())
    if {k for k, v in tasks.items() if v == "hard_holdout"} != set(manifest["instance_ids"]):
        raise ValueError("Hard-Holdout manifests disagree")
    miner = ExperienceMiner(langfuse_host=LF)
    for iid, split in tasks.items():
        if split != "dev":
            try:
                miner.mine([{"task_id": iid, "split": "dev"}])
            except HoldoutLeakageError:
                continue
            raise RuntimeError("Frozen task crossed the mining boundary")
    return tasks


def read_trial(iid, split, name):
    row = json.loads((RUN / split / name / (iid + ".json")).read_text())
    if (row["task_id"], row["split"], row["arm"]) != (iid, split, name):
        raise ValueError("Checkpoint identity mismatch")
    return row


def bank_bytes(cards):
    return "".join(json.dumps(c, sort_keys=True) + "\n" for c in cards).encode()


def mine(tasks):
    # Single generic triggers avoid requiring all three template synonyms in one
    # issue. This fixed mapping is independent of repository names and test IDs.
    triggers = {"import_error": "import", "unverified_final_patch": "test", "large_output": "traceback",
                "redundant_tool_loop": "loop", "step_budget_overrun": "steps",
                "blind_edit_without_repro": "reproduce", "excessive_blast_radius": "refactor",
                "contrast": "failure"}
    miner = ExperienceMiner(langfuse_host=LF, llm_distill_fn=lambda s: {
        "trigger_keywords": [triggers[s["diagnostic_tag"]]]
    })
    dev = [read_trial(iid, "dev", arm) for iid, split in tasks.items() if split == "dev" for arm in (G0, G1)]
    bank = RUN / "candidate" / ".openharness" / "experiences.jsonl"
    bank.parent.mkdir(parents=True, exist_ok=True)
    created = json.loads(bank.read_text().splitlines()[0])["created_at_ms"] if bank.exists() else None
    cards = [ExperienceSanitizer.validate_and_clean(c) for c in miner.mine(dev, created_at_ms=created)]
    traces = {d["trace_id"] for d in dev}
    if not cards or any(set(c.source_trace_ids) - traces for c in cards):
        raise RuntimeError("Cannot establish Dev provenance")
    payload = bank_bytes(c.to_dict() for c in cards)
    if bank.exists() and bank.read_bytes() != payload:
        raise RuntimeError("Candidate changed after freeze")
    if not bank.exists():
        bank.write_bytes(payload)
    return bank, [c.to_dict() for c in cards]


def candidates(tasks, rows, workers, bank):
    # One worker owns a given task across arms, including the verifier. This keeps
    # the per-task editable Python environment from racing another checkout.
    with provider() as relay, ThreadPoolExecutor(workers) as pool:
        futures = []
        for idx, (iid, split) in enumerate(tasks.items()):
            order = [G2, NOISY, HEAD]
            if split == "dev":
                order.extend(FACTORS)
            offset = idx % len(order)
            rotated = order[offset:] + order[:offset]
            # The standard 1000-character cap cannot truncate a sanitized strategy.
            if split == "dev":
                rotated.append(SHORT)
            futures.append(pool.submit(execute, iid, split, rows[iid], rotated, relay, bank))
        for f in futures:
            f.result()


def aggregate(rows, name, group, baseline_rows):
    summary = judge.summarize_experiment_arm(
        rows, arm_id=name, split=group, arm_config=arms()[name], baseline_trials=baseline_rows)
    summary.pop("trials_digest")
    for key in ("p2p_pass", "p2p_total", "f2p_pass", "f2p_total", "folds", "repeat_blocks", "compactions"):
        summary[key] = sum(r[key] for r in rows)
    summary["empty_patches"] = sum(not r["patch_present"] for r in rows)
    summary["p2p_from_preflight"] = sum(r["p2p_pass"] for r in rows if not r["patch_present"])
    summary["p2p_ungraded"] = sum(r["p2p_total"] for r in rows if r["patch_present"] and r["verifier_exit"] is None)
    summary["fenced_trials"] = sum(r["fenced"] for r in rows)
    summary["step_limit_hits"] = sum(r["turns"] == LIMITS["max_steps"] for r in rows)
    summary["duration_s"] = round(sum(r["duration_s"] for r in rows), 3)
    return summary


def analyze(ledger, cards, tasks):
    """Recompute both the published scores and the referee decision from trace digests."""
    expected = {(iid, split, name) for iid, split in tasks.items()
                for name in (*CORE, *FACTORS, SHORT) if name in CORE or split == "dev"}
    if len(ledger) != len(expected) or {(r["task_id"], r["split"], r["arm"]) for r in ledger} != expected:
        raise ValueError("Incomplete matrix or split mismatch")
    if not cards:
        raise ValueError("Empty candidate")
    for card in cards:
        ExperienceSanitizer.validate_and_clean(card)
    source_ids = {t for c in cards for t in c["source_trace_ids"]}
    card_ids = {c["exp_id"] for c in cards}
    ids = {r["trace_id"] for r in ledger}
    if len(ids) != len(ledger) or not source_ids <= ids:
        raise ValueError("Missing or reused trace")
    for r in ledger:
        if (r["trial_id"] != r["trace_id"] or r["input_tokens"] <= 0
                or r["cached_input_tokens"] > r["input_tokens"]
                or r["total_tokens"] != r["input_tokens"] + r["output_tokens"]):
            raise ValueError("Invalid trial accounting")
        if (r["trace_id"] in source_ids and (r["split"] != "dev" or r["arm"] not in (G0, G1))
                or set(r["recalled_experience_ids"]) - card_ids
                or (r["arm"] in (G0, G1) and r["recalled_experience_ids"])):
            raise ValueError("Invalid recall provenance")

    def select(name, split):
        return [r for r in ledger if r["arm"] == name and (split == "all" or r["split"] == split)]

    def summaries(split):
        return {a: aggregate(select(a, split), a, split, select(G1, split) if a != G1 else None)
                for a in (*CORE, *FACTORS, SHORT) if select(a, split)}

    verdicts = {
        a: judge.evaluate_promotion_gates(
            experience_cards=cards, candidate_arm=arms()[a], baseline_dev=select(G1, "dev"),
            candidate_dev=select(a, "dev"), baseline_holdout=select(G1, "hard_holdout"),
            candidate_holdout=select(a, "hard_holdout"),
            holdout_trace_ids={r["trace_id"] for r in ledger if r["split"] != "dev"})
        for a in (G2, NOISY, HEAD)
    }
    return {"dev_summaries": summaries("dev"), "holdout_summaries": summaries("hard_holdout"),
            "legacy_holdout_summaries": summaries("holdout"), "all_summaries": summaries("all"),
            "gate_verdict": verdicts[G2], "gate_verdicts": verdicts, "experience_cards": cards,
            "trials": ledger}


def audit(row):
    tid = row["trace_id"]
    receipt = json.loads((RUN / "receipts" / (tid + ".json")).read_text())
    if not receipt["ingested"]:
        return False
    # The local ingestion API is asynchronous. Check readback, not only HTTP 207.
    for delay in (0, 1, 2, 4, 8):
        time.sleep(delay)
        try:
            remote = lf_request("traces/" + tid)
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
            continue
        meta = remote["metadata"]
        if (remote["id"] == tid and all(meta[k] == row[k] for k in (
                "arm", "task_id", "split", "total_tokens", "resolved", "recalled_experience_ids"))):
            return True
        break
    raise RuntimeError("Langfuse trace mismatch")


def sync_dashboard(report):
    # The dashboard uses its own three keys for the label, symptom and tags.
    cards = [{**c, "id": c["exp_id"], "trigger": c["scenario_summary"],
              "diagnostic_tags": [c["tool_error_fingerprint"]]} for c in report["experience_cards"]]
    target = DATA / "rsi" / "experiences.jsonl"
    target.parent.mkdir(exist_ok=True, parents=True)
    target.write_text("".join(json.dumps(c) + "\n" for c in cards))
    dashboard = {k: report[k] for k in ("dev_summaries", "holdout_summaries", "gate_verdict")}
    for key in ("dev_summaries", "holdout_summaries"):
        dashboard[key] = {("A3_placement_system_head" if a == HEAD else a): values
                          for a, values in dashboard[key].items()}
    judge.save_ablation_report(DATA, {**dashboard, "experience_cards": cards})


def write_archive(report):
    # One record per line for diffable evidence without repeating all the
    # whitespace in the nested rubric and bucket summaries.
    def compact(obj):
        return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))

    fields = []
    for key, value in report.items():
        if key.endswith("_summaries") or key == "gate_verdicts":
            body = "{\n    " + ",\n    ".join(compact(k) + ": " + compact(v) for k, v in value.items()) + "\n  }"
        elif isinstance(value, list):
            body = "[\n    " + ",\n    ".join(map(compact, value)) + "\n  ]"
        else:
            body = compact(value)
        fields.append(compact(key) + ": " + body)
    PUBLIC.mkdir(exist_ok=True, parents=True)
    (PUBLIC / "ablation_summary.json").write_text("{\n  " + ",\n  ".join(fields) + "\n}\n", encoding="utf-8")


def publish(tasks, bank, cards, workers):
    ledger = [read_trial(iid, split, name) for iid, split in tasks.items()
              for name in (*CORE, *FACTORS, SHORT) if name in CORE or split == "dev"]
    report = analyze(ledger, cards, tasks)
    with ThreadPoolExecutor(workers) as pool:
        readback = sum(pool.map(audit, report["trials"]))
    report.update(
        schema_version="1.0", model=MODEL, endpoint="OpenAI-Compatible Endpoint",
        temperature=GENERATION.get("temperature"), thinking=GENERATION.get("thinking", "auto"),
        budget=LIMITS, trace_count=len(report["trials"]), langfuse_verified=readback,
        preflight_verified=len(tasks), bank_sha256=hashlib.sha256(bank.read_bytes()).hexdigest(),
        binary_sha256=hashlib.sha256(Path(find_binary()).read_bytes()).hexdigest(),
        split_manifest=tasks, published_bundle=None,
    )
    verdict = report["gate_verdict"]
    if verdict["promoted"]:
        def scorecard(key):
            metrics = report[key][G2]
            return {"passed": True, **{k: metrics[k] for k in
                    ("task_count", "pass_at_1", "avg_process_score", "p2p_regressions", "avg_steps")}}

        target = PUBLIC / ("bundle-" + report["bank_sha256"][:12] + ".zip")
        export_openharness_bundle(target, cards, version="m3-" + report["bank_sha256"][:12],
                                  dev_scorecard=scorecard("dev_summaries"),
                                  hard_holdout_scorecard=scorecard("holdout_summaries"),
                                  experience=arms()[G2]["retrieval_policy"])
        report["published_bundle"] = verify_openharness_bundle(target)
    write_archive(report)
    sync_dashboard(report)
    print(len(report["trials"]), "trials,", readback, "verified Langfuse traces,", verdict["decision"])


def run(workers):
    tasks = sealed_tasks()
    rows = load_swebench_parquet_map()
    if not rows.keys() >= tasks.keys():
        raise RuntimeError("SWE-bench Lite parquet unavailable or incomplete")
    with ThreadPoolExecutor(workers) as pool:
        checks = list(pool.map(lambda i: preflight(i, rows[i]), tasks))
    failed = [i for i, ok in zip(tasks, checks) if not ok]
    if failed:
        print("Failed base/gold validation", failed)
        raise RuntimeError("Cannot grade the frozen matrix")
    baseline(tasks, rows, workers)
    bank, cards = mine(tasks)
    candidates(tasks, rows, workers, bank)
    publish(tasks, bank, cards, workers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sync-dashboard", action="store_true", help="Import the public result with no model calls")
    parser.add_argument("--resume", action="store_true", help="Reuse scored trial checkpoints in this workspace")
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        parser.error("workers must be between 1 and 16")
    if args.sync_dashboard:
        report = json.loads((PUBLIC / "ablation_summary.json").read_text())
        recomputed = analyze(report["trials"], report["experience_cards"], sealed_tasks())
        digest = hashlib.sha256(bank_bytes(report["experience_cards"])).hexdigest()
        if digest != report["bank_sha256"] or any(report[k] != v for k, v in recomputed.items()):
            raise ValueError("Archive does not match per-task results")
        sync_dashboard(report)
        return
    import fcntl

    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signature = {"model": MODEL, "generation": GENERATION, "limits": LIMITS, "arms": arms(),
                     "binary_sha256": hashlib.sha256(Path(find_binary()).read_bytes()).hexdigest()}
        marker = RUN / "config.json"
        if marker.exists():
            if not args.resume or signature != json.loads(marker.read_text()):
                parser.error("Use --resume with the original configuration or start in a fresh checkout")
        else:
            write(marker, signature)
        run(args.workers)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Avoid exposing provider URLs or credentials through exception text.
        sys.exit("M3 stopped (" + type(exc).__name__ + "). Review preflight, model and trace availability.")
