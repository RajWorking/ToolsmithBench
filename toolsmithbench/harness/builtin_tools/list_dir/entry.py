#!/usr/bin/env python3
"""list_dir builtin."""
import json
import os
import sys


def _entry(p: str) -> dict:
    try:
        st = os.stat(p, follow_symlinks=False)
    except OSError:
        return {"name": p, "type": "other", "size_bytes": 0}
    if os.path.isdir(p):
        kind = "dir"
    elif os.path.isfile(p):
        kind = "file"
    else:
        kind = "other"
    return {"name": os.path.basename(p) or p, "type": kind, "size_bytes": int(st.st_size)}


def main() -> int:
    args = json.loads(sys.stdin.read() or "{}")
    path = args["path"]
    recursive = bool(args.get("recursive", False))
    max_entries = int(args.get("max_entries", 500))

    if not os.path.exists(path):
        print(json.dumps({"entries": [], "truncated": False, "error": "no such path"}))
        return 1

    entries = []
    truncated = False
    if recursive:
        for root, dirs, files in os.walk(path):
            for d in sorted(dirs):
                if len(entries) >= max_entries:
                    truncated = True
                    break
                full = os.path.join(root, d)
                e = _entry(full)
                e["name"] = os.path.relpath(full, path)
                entries.append(e)
            for f in sorted(files):
                if len(entries) >= max_entries:
                    truncated = True
                    break
                full = os.path.join(root, f)
                e = _entry(full)
                e["name"] = os.path.relpath(full, path)
                entries.append(e)
            if truncated:
                break
    else:
        for name in sorted(os.listdir(path)):
            if len(entries) >= max_entries:
                truncated = True
                break
            entries.append(_entry(os.path.join(path, name)))

    print(json.dumps({"entries": entries, "truncated": truncated}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
