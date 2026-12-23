"""Model-facing projection. All arguments refer to a task-local read-only namespace."""

import json

from .common import digest, encode

SYSTEM = """You are a read-only evidence auditor. Reply with one JSON object, no markdown.
Request tools using {"calls":[{"tool":"open_output","name":"source_name"}]}.
Open BOTH requested sources by name. Batch independent calls in the same list.
After requesting tools, STOP and wait for the next user message containing the actual results.
The tool returns a preview. Reopening never reveals additional lines. Only use observed evidence.
When ready return {"final":{"A":{"line":"L0001","value":123},"B":{"line":"L0002","value":456},"relation":"above"}}.
Use exact line labels and integers. relation is B compared with A: above, below or equal.
If evidence is unavailable and you have no way to recover it return {"final":null}. Do not guess."""
RECOVERY = """
Use the ref_id from an open result to recover omitted evidence. Tools:
{"tool":"search_output","ref_id":"...","pattern":"literal ID"} (substring, up to 6 matching lines)
{"tool":"read_output_slice","ref_id":"...","offset":1,"limit":6} (1-based line, 1..12 lines)
Search by ID if an exact record is missing. Watch for .prev distractors."""


def project(raw, policy):
    lines = raw.splitlines()
    edge = policy["edge"]
    # All corpus lines are under 100 ASCII characters. OpenHarness defaults
    # of 240 chars/line and 4096 bytes therefore never bind after line selection.
    selected = [s[:240] for s in lines[:edge] + lines[-edge:]]
    preview = "\n".join(
        selected[:edge]
        + [
            f"[... {len(lines) - 2 * edge} tool-output lines omitted from model context ...]"
        ]
        + selected[edge:]
    )
    if len(preview.encode()) > 4096:
        raise ValueError("outside fixture envelope")
    if policy["recover"]:
        blocks = [
            f"{s.split()[0]} {next(x for x in s.split() if x.startswith('id='))}"
            for s in lines[::160]
        ]
        preview = (
            f"ref_id={digest(raw.encode())[:12]} lines={len(lines)} "
            f"bytes={len(raw.encode())} block starts: {'; '.join(blocks)}\n" + preview
        )
    return preview


class Session:
    def __init__(self, base, sources, policy):
        self.base, self.sources, self.policy = base, set(sources), policy
        self.refs = {}
        self.seen = set()
        self.previous = None

    def invoke(self, call):
        signature = encode(call)
        repeat = signature in self.seen
        self.seen.add(signature)
        consecutive, self.previous = self.previous == signature, signature
        result = {"call": call, "repeat": repeat, "readback": None, "denied": False}
        tool = call.get("tool") if isinstance(call, dict) else None
        if (
            tool == "open_output"
            and set(call) == {"tool", "name"}
            and isinstance(call["name"], str)
            and call["name"] in self.sources
        ):
            # Immutable documents double as the persistent full-output store.
            path = self.base / (call["name"] + ".txt")
            raw = path.read_text()
            sha = digest(raw.encode())
            result["source"] = {
                "sha256": sha,
                "bytes": len(raw.encode()),
                "lines": len(raw.splitlines()),
            }
            self.refs[sha[:12]] = path
            output = project(raw, self.policy)
        elif self.policy["recover"] and tool in ("read_output_slice", "search_output"):
            result["readback"] = False
            ref = call.get("ref_id")
            output = "Invalid arguments or ref_id. Use the ref_id from open_output."
            if isinstance(ref, str) and ref in self.refs:
                raw = self.refs[ref].read_text()
                if digest(raw.encode())[:12] != ref:
                    raise ValueError("content changed")
                lines = raw.splitlines()
                rows = []
                p = call.get("pattern")
                start, n = call.get("offset"), call.get("limit")
                if (
                    tool == "search_output"
                    and set(call) == {"tool", "ref_id", "pattern"}
                    and isinstance(p, str)
                    and 0 < len(p) <= 80
                ):
                    rows = [line for line in lines if p in line][:6]
                elif (
                    tool == "read_output_slice"
                    and set(call) == {"tool", "ref_id", "offset", "limit"}
                    and type(start) is int
                    and type(n) is int
                    and 1 <= n <= 12
                    and start > 0
                ):
                    rows = lines[start - 1 : start - 1 + n]
                output = (
                    "\n".join(rows) or "No rows. Check ID or use a different offset."
                )
                result["readback"] = bool(rows)
                result["source_name"] = self.refs[ref].stem
        else:
            result["denied"] = True
            output = "Denied. Only listed tools and exact source names are allowed."
        if consecutive and self.policy["recover"] and not result["denied"]:
            output = "Error: identical consecutive call. Use search_output with a specific ID or read_output_slice at a new offset."
            if result["readback"] is not None:
                result["readback"] = False
        return {**result, "output": output}


def parse(reply):
    try:
        # The gateway may concatenate several JSON blocks. Dispatch only the
        # first request, never a preemptive answer or additional tool requests.
        # A terminal answer must still consume the entire reply.
        source = reply.strip()
        obj, end = json.JSONDecoder().raw_decode(source)
        if isinstance(obj, dict) and (
            (set(obj) == {"final"} and end == len(source))
            or (
                set(obj) == {"calls"}
                and isinstance(obj["calls"], list)
                and obj["calls"]
            )
        ):
            return obj
    except (TypeError, ValueError):
        pass
    return {}


def feedback(events):
    return "Actual tool results:\n" + encode(
        [{"call": e["call"], "result": e["output"]} for e in events]
    )
