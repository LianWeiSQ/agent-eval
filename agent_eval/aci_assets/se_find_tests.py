#!/usr/bin/env python3
"""Suggest existing repository test files related to a source path."""
import os
import sys


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: se_find_tests.py <source_path>", file=sys.stderr)
        return 2
    src = sys.argv[1].replace("\\", "/")
    stem = os.path.splitext(os.path.basename(src))[0]
    if stem.startswith("test_"):
        stem = stem[5:]
    found = []
    for dp, dns, fns in os.walk("."):
        dns[:] = [d for d in dns if d not in (".git", "__pycache__", "build", "dist", ".venv")]
        for fn in fns:
            if not fn.startswith("test_") or not fn.endswith(".py"):
                continue
            p = os.path.normpath(os.path.join(dp, fn))
            base = fn[5:-3]
            if base == stem or stem in base or base in stem:
                found.append(p)
    for p in sorted(set(found))[:20]:
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
