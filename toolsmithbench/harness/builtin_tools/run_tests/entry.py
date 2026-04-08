#!/usr/bin/env python3
"""run_tests builtin: thin wrapper that returns ok=(exit_code==0)."""
import json
import subprocess
import sys
import time


_MAX = 200_000


def main() -> int:
    args = json.loads(sys.stdin.read() or "{}")
    command = args["command"]
    cwd = args.get("cwd", "/work")
    timeout = float(args.get("timeout_seconds", 60))

    start = time.monotonic()
    try:
        proc = subprocess.run(
            ["bash", "-c", command],
            cwd=cwd,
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
                "ok": exit_code == 0,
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
