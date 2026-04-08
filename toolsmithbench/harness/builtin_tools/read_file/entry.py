#!/usr/bin/env python3
"""read_file builtin: emits {content, size_bytes, truncated}."""
import json
import os
import sys


def main() -> int:
    args = json.loads(sys.stdin.read() or "{}")
    path = args["path"]
    start = int(args.get("start", 0))
    end = args.get("end")
    max_bytes = int(args.get("max_bytes", 200_000))

    try:
        size = os.path.getsize(path)
    except OSError as e:
        print(json.dumps({"content": "", "size_bytes": 0, "truncated": False, "error": str(e)}))
        return 1

    with open(path, "rb") as f:
        f.seek(start)
        nbytes = (size - start) if end is None else max(0, end - start)
        nbytes = min(nbytes, max_bytes)
        chunk = f.read(nbytes)

    truncated = (start + len(chunk)) < size
    try:
        content = chunk.decode("utf-8")
    except UnicodeDecodeError:
        content = chunk.decode("utf-8", errors="replace")

    print(json.dumps({"content": content, "size_bytes": size, "truncated": truncated}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
