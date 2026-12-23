#!/usr/bin/env python3
"""Collapse long test/build output into a compact failure digest."""
import re
import sys


def main() -> int:
    if len(sys.argv) > 1:
        with open(sys.argv[1], errors="ignore") as f:
            text = f.read()
    else:
        text = sys.stdin.read()
    lines = text.splitlines()
    keep: list[str] = []
    for line in lines:
        if re.search(r"(FAILED|ERROR|AssertionError|Error:|Exception|Traceback|short test summary|^\s*E\s+)", line):
            if line.strip() and line not in keep[-3:]:
                keep.append(line)
    keep = keep[:60]
    print("\n".join(keep) if keep else text[-2000:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
