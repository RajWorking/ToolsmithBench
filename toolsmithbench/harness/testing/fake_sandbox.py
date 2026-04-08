"""In-process stub of `DockerSandbox`.

We need to test the dispatcher (call_tool / register_tool execution
semantics, schema validation, reuse counting, repair detection) and
oracle replay without spinning up Docker on every test run. The fake
sandbox runs entries via plain `subprocess` on the host, mapping
container paths back to host paths through the same `MountSet`
contract the real sandbox uses.

This is intentionally NOT a substitute for the real `DockerSandbox` in
production runs — there is no isolation, no resource limit, no network
namespace. Use only in tests.

The class lives in `harness.testing` (rather than `tests/` next to
`test_dispatcher.py`) so external task families can import it without
having to add the harness's private test directory to their PYTHONPATH:

    from harness.testing import FakeSandbox
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from harness.sandbox.docker import ExecResult
from harness.sandbox.mounts import CONTAINER_ASSETS, CONTAINER_TOOLS, CONTAINER_WORK


@dataclass
class FakeSandbox:
    """Bare-minimum DockerSandbox stand-in for tests."""

    tools_host: Path
    work_host: Path
    assets_host: Path | None = None

    def __post_init__(self) -> None:
        self.tools_host.mkdir(parents=True, exist_ok=True)
        self.work_host.mkdir(parents=True, exist_ok=True)

    # context-manager parity with the real DockerSandbox
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def start(self) -> None: ...
    def stop(self) -> None: ...

    # ----- exec --------------------------------------------------------------

    def exec(
        self,
        argv: Sequence[str],
        *,
        workdir: str | None = None,
        timeout: float | None = None,
        stdin: bytes | None = None,
        env: Mapping[str, str] | None = None,
    ) -> ExecResult:
        host_argv = [self._to_host_path(a) for a in argv]
        host_cwd = self._to_host_path(workdir) if workdir else str(self.work_host)
        full_env = os.environ.copy()
        if env:
            full_env.update(env)

        # The dispatcher passes JSON args on stdin. Inside a real container
        # those paths resolve directly; in the fake sandbox we walk the
        # JSON and translate any /work, /tools, /assets path strings.
        # Non-JSON stdin is left untouched.
        if stdin is not None:
            try:
                parsed = json.loads(stdin.decode("utf-8"))
                translated = self._translate_paths_in_obj(parsed)
                stdin = json.dumps(translated).encode("utf-8")
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass

        start = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(
                host_argv,
                cwd=host_cwd,
                input=stdin,
                capture_output=True,
                timeout=timeout if timeout is not None else 30.0,
                env=full_env,
            )
            stdout = proc.stdout or b""
            stderr = proc.stderr or b""
            exit_code = proc.returncode
        except subprocess.TimeoutExpired as e:
            timed_out = True
            stdout = e.stdout or b""
            stderr = e.stderr or b""
            exit_code = 124
        duration_ms = int((time.monotonic() - start) * 1000)

        return ExecResult(
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            duration_ms=duration_ms,
            timed_out=timed_out,
            truncated=False,
        )

    # ----- helpers -----------------------------------------------------------

    def _to_host_path(self, p: str) -> str:
        """Translate a container path back to its host equivalent."""
        if p.startswith(CONTAINER_TOOLS):
            return str(self.tools_host) + p[len(CONTAINER_TOOLS):]
        if p.startswith(CONTAINER_WORK):
            return str(self.work_host) + p[len(CONTAINER_WORK):]
        if self.assets_host is not None and p.startswith(CONTAINER_ASSETS):
            return str(self.assets_host) + p[len(CONTAINER_ASSETS):]
        return p

    def _translate_paths_in_obj(self, obj: Any) -> Any:
        if isinstance(obj, str):
            # Whole-string match: a single path argument like
            # "/work/answer.txt" gets translated cleanly.
            if obj.startswith((CONTAINER_TOOLS, CONTAINER_WORK, CONTAINER_ASSETS)):
                return self._to_host_path(obj)
            # Substring match: a longer string body (e.g. a shell command
            # passed via run_shell that mentions /assets, /work, /tools
            # inside its script body) gets all such substrings rewritten.
            # This is required so oracle replay through FakeSandbox can
            # execute aggregation scripts that hardcode these paths.
            #
            # CAVEAT: this assumes test data never contains "/work",
            # "/tools", or "/assets" as a literal substring (e.g. in a
            # transaction note). If a future family violates that
            # assumption, restructure to gate substitution on a marker
            # pattern.
            if (
                CONTAINER_TOOLS in obj
                or CONTAINER_WORK in obj
                or (self.assets_host is not None and CONTAINER_ASSETS in obj)
            ):
                s = obj.replace(CONTAINER_TOOLS, str(self.tools_host))
                s = s.replace(CONTAINER_WORK, str(self.work_host))
                if self.assets_host is not None:
                    s = s.replace(CONTAINER_ASSETS, str(self.assets_host))
                return s
            return obj
        if isinstance(obj, dict):
            return {k: self._translate_paths_in_obj(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._translate_paths_in_obj(v) for v in obj]
        return obj
