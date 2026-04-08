#!/usr/bin/env python3
"""write_file builtin: emits {bytes_written, path}."""
import json
import os
import sys

ALLOWED_PREFIXES = ("/work", "/tools", "/tmp")


def main() -> int:
    args = json.loads(sys.stdin.read() or "{}")
    path = args["path"]
    content = args.get("content", "")
    append = bool(args.get("append", False))

    # Refuse anything that escapes the sandbox-writable areas.
    norm = os.path.normpath(path)
    if not any(norm == p or norm.startswith(p + "/") for p in ALLOWED_PREFIXES):
        print(
            json.dumps(
                {
                    "bytes_written": 0,
                    "path": path,
                    "error": f"refusing to write outside {ALLOWED_PREFIXES}",
                }
            )
        )
        return 2

    os.makedirs(os.path.dirname(norm) or ".", exist_ok=True)
    mode = "a" if append else "w"
    with open(norm, mode, encoding="utf-8") as f:
        f.write(content)
    print(json.dumps({"bytes_written": len(content.encode("utf-8")), "path": norm}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
