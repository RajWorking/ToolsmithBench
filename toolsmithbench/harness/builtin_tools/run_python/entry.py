#!/usr/bin/env python3
"""run_python builtin: execute Python source without going through a shell."""
import json
import subprocess
import sys
import time


_MAX = 200_000


def main() -> int:
    args = json.loads(sys.stdin.read() or "{}")
    source = args["source"]
    cwd = args.get("cwd", "/work")
    stdin_text = args.get("stdin", "")
    timeout = float(args.get("timeout_seconds", 30))

    start = time.monotonic()
    try:
        proc = subprocess.run(
            [sys.executable, "-c", source],
            cwd=cwd,
            input=stdin_text.encode("utf-8"),
            capture_output=True,
            timeout=timeout,
        )
        stdout = proc.stdout.decode("utf-8", "replace")
        stderr = proc.stderr.decode("utf-8", "replace")
        exit_code = proc.returncode
    except subprocess.TimeoutExpired as e:
        stdout = (e.stdout or b"").decode("utf-8", "replace")
        stderr = (e.stderr or b"").decode("utf-8", "replace") + f"\n[timed out after {timeout}s]"
        exit_code = 124
    duration_ms = int((time.monotonic() - start) * 1000)

    if len(stdout) > _MAX:
        stdout = stdout[:_MAX] + "\n[truncated]"
    if len(stderr) > _MAX:
        stderr = stderr[:_MAX] + "\n[truncated]"

    print(
        json.dumps(
            {
                "stdout": stdout,
                "stderr": stderr,
                "exit_code": exit_code,
                "duration_ms": duration_ms,
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
