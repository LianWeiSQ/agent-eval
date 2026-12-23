#!/usr/bin/env python3
"""Print a file slice with line numbers: se_slice.py <file> <start> <end>."""
import sys


def main() -> int:
    if len(sys.argv) != 4:
        print("usage: se_slice.py <file> <start_line> <end_line>", file=sys.stderr)
        return 2
    path, start, end = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    try:
        with open(path, errors="ignore") as f:
            lines = f.read().splitlines()
    except OSError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    start = max(1, start)
    end = min(len(lines), end)
    for i in range(start, end + 1):
        print(f"{i:5d}| {lines[i - 1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
