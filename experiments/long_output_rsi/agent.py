"""Real Chat Completions loop. No shell, filesystem paths or answer channel for the model."""

import http.client
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

from .common import BUDGET, digest, encode
from .tools import RECOVERY, SYSTEM, Session, feedback, parse


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Gateway:
    def __init__(self):
        if "OPENAI_BASE_URL" in os.environ and "OPENAI_API_KEY" in os.environ:
            env = os.environ
        else:
            path = Path.home() / "coding/harness/openharness/.openagent/openagent.env"
            env = {
                k: v.strip().strip("\"'")
                for k, _, v in (
                    row.partition("=") for row in path.read_text().splitlines()
                )
            }
        self.url = env["OPENAI_BASE_URL"].rstrip("/") + "/chat/completions"
        self.key = env["OPENAI_API_KEY"]
        if not self.key or env.get("OPENAI_MODEL", BUDGET["model"]) != BUDGET["model"]:
            raise ValueError("missing credential or model mismatch")

    def complete(self, messages, attempts, deadline, probe=False):
        payload = {k: BUDGET[k] for k in ("model", "temperature", "max_tokens")}
        if probe:
            payload["max_tokens"] = 16
        body = encode({**payload, "messages": messages}).encode()
        request = urllib.request.Request(
            self.url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + self.key,
            },
        )
        client = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), NoRedirect()
        )
        for attempt in range(1 if probe else 1 + BUDGET["retries"]):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                attempts.append({"error": "deadline"})
                break
            start = time.monotonic()
            try:
                with client.open(
                    request, timeout=min(remaining, BUDGET["timeout_s"])
                ) as response:
                    data = json.load(response)
                item = data["choices"][0]
                usage = data["usage"]
                text = item["message"]["content"]
                if (
                    data["model"] != BUDGET["model"]
                    or not isinstance(text, str)
                    or self.key in text
                ):
                    raise ValueError()
                counts = [usage[k] for k in ("prompt_tokens", "completion_tokens")]
                if any(type(x) is not int or x < 0 for x in counts) or counts[0] == 0:
                    raise ValueError()
                attempts.append(
                    {
                        "http": 200,
                        "latency_ms": round((time.monotonic() - start) * 1000),
                    }
                )
                return {
                    "model": data["model"],
                    "request_sha256": digest(body),
                    "reply": text,
                    "finish": item.get("finish_reason"),
                    "input_tokens": counts[0],
                    "output_tokens": counts[1],
                }
            except urllib.error.HTTPError as e:
                error = f"http_{e.code}"
                retry = e.code in {408, 429, 500, 502, 503, 504}
            except (
                TimeoutError,
                urllib.error.URLError,
                ConnectionError,
                http.client.HTTPException,
                OSError,
            ) as e:
                error, retry = type(e).__name__, True
            except (KeyError, IndexError, ValueError, TypeError):
                error, retry = "response_schema_or_model", False
            attempts.append(
                {"error": error, "latency_ms": round((time.monotonic() - start) * 1000)}
            )
            if not retry or attempt >= BUDGET["retries"] or probe:
                break
            time.sleep(min(2 ** (attempt + 1), max(0, deadline - time.monotonic())))
        return None


def initial(task, policy):
    return [
        {"role": "system", "content": SYSTEM + (RECOVERY if policy["recover"] else "")},
        {
            "role": "user",
            "content": task["prompt"]
            + "\nAllowed open_output names in A,B order: "
            + encode(list(task["sources"])),
        },
    ]


def run(gateway, task, directory, policy):
    messages = initial(task, policy)
    session = Session(directory, task["sources"], policy)
    trace = {
        "id": task["id"],
        "started": datetime.now().astimezone().isoformat(),
        "steps": [],
        "exit": "step_limit",
    }
    start = time.monotonic()
    call_count = 0
    for step_id in range(1, BUDGET["max_steps"] + 1):
        if len(encode(messages).encode()) > BUDGET["max_context_bytes"]:
            trace["exit"] = "context_limit"
            break
        step = {"step_id": step_id, "attempts": [], "events": []}
        trace["steps"].append(step)
        result = gateway.complete(
            messages, step["attempts"], start + BUDGET["deadline_s"]
        )
        if result is None:
            trace["exit"] = "infra"
            break
        step.update(result)
        action = parse(result["reply"])
        if "final" in action:
            trace["exit"] = "final"
            break
        if not action:
            trace["exit"] = "invalid_json"
            break
        call_count += len(action["calls"])
        if call_count > BUDGET["max_calls"]:
            trace["exit"] = "call_limit"
            break
        step["events"] = [session.invoke(call) for call in action["calls"]]
        messages.extend(
            [
                {"role": "assistant", "content": encode(action)},
                {"role": "user", "content": feedback(step["events"])},
            ]
        )
    trace["latency_ms"] = round((time.monotonic() - start) * 1000)
    return trace
