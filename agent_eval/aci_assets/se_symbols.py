#!/usr/bin/env python3
"""Locate Python definition lines (class/def) matching a regex/keyword."""
import os
import re
import sys


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: se_symbols.py <regex> [path=.]", file=sys.stderr)
        return 2
    pat = re.compile(sys.argv[1])
    root = sys.argv[2] if len(sys.argv) > 2 else "."
    hits = 0
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in (".git", "__pycache__", ".venv", "build", "dist", "node_modules")]
        for fn in sorted(fns):
            if not fn.endswith(".py"):
                continue
            p = os.path.join(dp, fn)
            try:
                with open(p, errors="ignore") as f:
                    lines = f.read().splitlines()
            except OSError:
                continue
            for i, line in enumerate(lines, 1):
                if re.match(r"^\s*(async\s+)?(def|class)\s+", line) or "def " in line or "class " in line:
                    if pat.search(line):
                        print(f"{os.path.relpath(p, root)}:{i}: {line.strip()[:180]}")
                        hits += 1
                        if hits >= 80:
                            return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
