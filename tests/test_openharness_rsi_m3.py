"""Replay the published live evidence without model calls, credentials or a local seed cache."""
import hashlib
import http.client
import inspect
import json
import re
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from uuid import uuid4

import pytest

from scripts import run_openharness_rsi_m3 as m3


def test_relay_has_no_generation_policy():
    assert not re.search(r"\b(thinking|temperature|stream)\b", inspect.getsource(m3.provider))


def test_loopback_relay_preserves_native_generation_and_auth(monkeypatch):
    received = []
    first_event = threading.Event()
    token = uuid4().hex

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.append((self.path, self.headers.get("Authorization"), body))
            streaming = json.loads(body).get("stream")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if streaming else "application/json")
            self.end_headers()
            if streaming:
                self.wfile.write(b"data: {}\n\n")
                if first_event.wait(3):
                    self.wfile.write(b"data: [DONE]\n\n")
            else:
                self.wfile.write(b"{}")

    with ThreadingHTTPServer(("127.0.0.1", 0), Upstream) as server:
        host = f"127.0.0.1:{server.server_port}"
        monkeypatch.setattr(m3, "credentials", lambda: (f"https://{host}/v1", token))

        # Use cleartext only for this test's loopback upstream. The relay still requires TLS.
        def local_open(handler, request):
            assert request.host == host
            return handler.do_open(http.client.HTTPConnection, request)

        monkeypatch.setattr(urllib.request.HTTPSHandler, "https_open", local_open)
        monkeypatch.setenv("no_proxy", "127.0.0.1")
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            with m3.provider() as relay:
                for params in ({}, {"thinking": {"type": "enabled"}, "temperature": 0.7, "stream": True}):
                    body = json.dumps({"model": m3.MODEL, "messages": [], **params}, indent=2).encode()
                    with urllib.request.urlopen(relay + "/chat/completions", data=body, timeout=5) as response:
                        if params:
                            assert response.headers.get_content_type() == "text/event-stream"
                            assert response.readline() == b"data: {}\n"
                            assert response.readline() == b"\n"
                            first_event.set()
                            assert response.read() == b"data: [DONE]\n\n"
                        else:
                            assert response.read() == b"{}"
                    assert received[-1] == ("/v1/chat/completions", f"Bearer {token}", body)
        finally:
            server.shutdown()
            thread.join()
    assert len(received) == 2


@pytest.fixture(scope="module")
def report():
    return json.loads((m3.PUBLIC / "ablation_summary.json").read_text())


def test_archive_reaggregates_every_trial_and_gate(report):
    tasks = m3.sealed_tasks()
    cards = report["experience_cards"]
    assert tasks == report["split_manifest"]
    assert hashlib.sha256(m3.bank_bytes(cards)).hexdigest() == report["bank_sha256"]
    assert len(report["trials"]) == report["trace_count"] == report["langfuse_verified"] == 200
    for key, value in m3.analyze(report["trials"], cards, tasks).items():
        assert report[key] == value
    assert bool(report["published_bundle"]) == report["gate_verdict"]["promoted"]
    for arm in report["all_summaries"].values():
        assert arm["p2p_pass"] + arm["p2p_regressions"] + arm["p2p_ungraded"] == arm["p2p_total"]


def test_frozen_traces_are_rejected_even_if_relabeled(report):
    miner = m3.ExperienceMiner(langfuse_host=m3.LF)
    for trial in report["trials"]:
        if trial["split"] != "dev":
            with pytest.raises(m3.HoldoutLeakageError):
                miner.mine([trial])
            with pytest.raises(m3.HoldoutLeakageError):
                miner.mine([{**trial, "split": "dev"}])


def test_candidate_sources_and_single_factor_controls(report):
    dev = [x for x in report["trials"] if x["split"] == "dev" and x["arm"] in (m3.G0, m3.G1)]
    source_ids = {x["trace_id"] for x in dev}
    assert len(dev) == 16
    for card in report["experience_cards"]:
        assert set(card["source_trace_ids"]) <= source_ids
    baseline = m3.arms()[m3.G2]["retrieval_policy"]
    factors = set()
    for arm in (m3.HEAD, *m3.FACTORS, m3.SHORT):
        policy = m3.arms()[arm]["retrieval_policy"]
        changed = {key for key in baseline if baseline[key] != policy[key]}
        assert len(changed) == 1
        factors.update(changed)
    assert factors == {"threshold", "top_k", "placement", "max_chars_per_item", "include_guardrail"}
