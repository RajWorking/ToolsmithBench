"""Docker-backed sandbox.

We shell out to the `docker` CLI rather than depending on the Python SDK so
the harness has zero non-pure-Python dependencies for sandboxing. The
trade-off is that we parse no Docker JSON beyond what we strictly need.

Lifecycle:
  1. `build_image()`     — one-time, idempotent build of the sandbox image.
  2. `DockerSandbox(...)` as a context manager — `docker run -d ... sleep infinity`.
  3. `exec(argv, ...)`   — `docker exec` with timeout, stdin, env, workdir.
  4. context exit         — `docker stop && docker rm`.

The container is launched with --network=none by default; tools that need
the network must opt in via SandboxConfig.network.
"""

from __future__ import annotations

import shutil
import subprocess
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Mapping, Sequence

from harness.sandbox.mounts import CONTAINER_WORK, MountSet

DEFAULT_IMAGE_TAG = "toolsmithbench:latest"
_DOCKERFILE_DIR = Path(__file__).parent


class SandboxError(RuntimeError):
    """Raised for any docker-related failure the runner cannot handle."""


@dataclass(frozen=True)
class SandboxConfig:
    image: str = DEFAULT_IMAGE_TAG
    network: str = "none"  # "none" | "bridge" | custom network name
    cpu_limit: str = "1.0"
    memory_limit: str = "1g"
    pids_limit: int = 256
    workdir: str = CONTAINER_WORK
    # Default per-exec timeout (seconds). Individual exec calls may override.
    default_timeout: float = 30.0
    # Hard cap on stdout/stderr captured per exec, in bytes. Truncation is
    # surfaced to the caller via ExecResult.truncated.
    output_byte_limit: int = 1_000_000


@dataclass
class ExecResult:
    exit_code: int
    stdout: bytes
    stderr: bytes
    duration_ms: int
    timed_out: bool = False
    truncated: bool = False

    @property
    def stdout_text(self) -> str:
        return self.stdout.decode("utf-8", errors="replace")

    @property
    def stderr_text(self) -> str:
        return self.stderr.decode("utf-8", errors="replace")


def _which_docker() -> str:
    path = shutil.which("docker")
    if not path:
        raise SandboxError(
            "docker CLI not found on PATH. Install Docker Desktop or set up "
            "the docker CLI before running ToolsmithBench."
        )
    return path


def docker_available() -> bool:
    """Return True if the docker daemon is reachable. Used by tests to skip."""
    try:
        path = _which_docker()
    except SandboxError:
        return False
    try:
        result = subprocess.run(
            [path, "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            timeout=5,
        )
    except (subprocess.SubprocessError, OSError):
        return False
    return result.returncode == 0


def build_image(
    tag: str = DEFAULT_IMAGE_TAG,
    *,
    dockerfile_dir: Path = _DOCKERFILE_DIR,
    force: bool = False,
) -> None:
    """Build the sandbox image. Idempotent unless `force=True`.

    We do not use BuildKit-only features so this works on stock daemons.
    """
    docker = _which_docker()
    if not force:
        # If the image already exists locally, skip the build.
        check = subprocess.run(
            [docker, "image", "inspect", tag],
            capture_output=True,
        )
        if check.returncode == 0:
            return

    cmd = [docker, "build", "-t", tag, "-f", str(dockerfile_dir / "Dockerfile"), str(dockerfile_dir)]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise SandboxError(
            f"docker build failed (exit {proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout.decode('utf-8', 'replace')}\n"
            f"STDERR:\n{proc.stderr.decode('utf-8', 'replace')}"
        )


@dataclass
class DockerSandbox:
    """A live ephemeral container scoped to a single episode.

    Use as a context manager:

        with DockerSandbox(config, mounts) as box:
            result = box.exec(["echo", "hi"])
    """

    config: SandboxConfig
    mounts: MountSet
    name: str = field(default_factory=lambda: f"tsb-{uuid.uuid4().hex[:12]}")
    container_id: str | None = field(default=None, init=False)

    # ----- lifecycle ---------------------------------------------------------

    def __enter__(self) -> "DockerSandbox":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def start(self) -> None:
        if self.container_id is not None:
            raise SandboxError("Sandbox already started.")
        docker = _which_docker()

        # Make sure rw host mount dirs exist; docker would otherwise create
        # them as root which is exactly the kind of surprise we want to avoid.
        for host in self.mounts.host_paths_to_create():
            host.mkdir(parents=True, exist_ok=True)

        cmd: list[str] = [
            docker, "run", "-d",
            "--name", self.name,
            "--network", self.config.network,
            "--cpus", self.config.cpu_limit,
            "--memory", self.config.memory_limit,
            "--pids-limit", str(self.config.pids_limit),
            "--workdir", self.config.workdir,
            # Drop most capabilities; we are not running privileged code.
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            *self.mounts.to_docker_args(),
            self.config.image,
            "sleep", "infinity",
        ]
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 0:
            raise SandboxError(
                f"docker run failed (exit {proc.returncode}):\n"
                f"{proc.stderr.decode('utf-8', 'replace')}"
            )
        self.container_id = proc.stdout.decode("utf-8").strip()

    def stop(self) -> None:
        if self.container_id is None:
            return
        docker = _which_docker()
        # `docker rm -f` is the simplest reliable teardown.
        subprocess.run(
            [docker, "rm", "-f", self.container_id],
            capture_output=True,
        )
        self.container_id = None

    # ----- execution ---------------------------------------------------------

    def exec(
        self,
        argv: Sequence[str],
        *,
        workdir: str | None = None,
        timeout: float | None = None,
        stdin: bytes | None = None,
        env: Mapping[str, str] | None = None,
    ) -> ExecResult:
        """Run `argv` inside the container. Captures stdout/stderr."""
        if self.container_id is None:
            raise SandboxError("Sandbox is not started.")
        docker = _which_docker()
        timeout_s = timeout if timeout is not None else self.config.default_timeout

        cmd: list[str] = [docker, "exec"]
        if workdir is not None:
            cmd += ["--workdir", workdir]
        else:
            cmd += ["--workdir", self.config.workdir]
        if env:
            for k, v in env.items():
                cmd += ["-e", f"{k}={v}"]
        if stdin is not None:
            cmd.append("-i")
        cmd.append(self.container_id)
        cmd.extend(argv)

        start = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(
                cmd,
                input=stdin,
                capture_output=True,
                timeout=timeout_s,
            )
            stdout = proc.stdout or b""
            stderr = proc.stderr or b""
            exit_code = proc.returncode
        except subprocess.TimeoutExpired as e:
            timed_out = True
            stdout = e.stdout or b""
            stderr = e.stderr or b""
            exit_code = 124  # conventional "timed out" code
            # Best-effort: kill anything still running for this exec.
            # docker exec doesn't expose a clean way to do this without the
            # exec id; rely on the container's own pid limits + the fact that
            # the next call will surface a fresh exec.
        duration_ms = int((time.monotonic() - start) * 1000)

        truncated = False
        cap = self.config.output_byte_limit
        if len(stdout) > cap:
            stdout = stdout[:cap]
            truncated = True
        if len(stderr) > cap:
            stderr = stderr[:cap]
            truncated = True

        return ExecResult(
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            duration_ms=duration_ms,
            timed_out=timed_out,
            truncated=truncated,
        )

    # ----- convenience -------------------------------------------------------

    def write_text(self, container_path: str, content: str) -> None:
        """Write a text file inside the container via `tee`.

        Useful for tests; production code should write through the host mount
        whenever possible to avoid an extra docker exec.
        """
        result = self.exec(
            ["sh", "-c", f"mkdir -p $(dirname {container_path}) && cat > {container_path}"],
            stdin=content.encode("utf-8"),
        )
        if result.exit_code != 0:
            raise SandboxError(
                f"write_text failed for {container_path}: {result.stderr_text}"
            )


@contextmanager
def ephemeral_sandbox(
    tools_host: Path,
    work_host: Path,
    *,
    assets_host: Path | None = None,
    config: SandboxConfig | None = None,
) -> Iterator[DockerSandbox]:
    """Convenience context manager for one-off episode-style sandbox usage."""
    cfg = config or SandboxConfig()
    mounts = MountSet.for_episode(
        tools_host=tools_host, work_host=work_host, assets_host=assets_host
    )
    box = DockerSandbox(cfg, mounts)
    box.start()
    try:
        yield box
    finally:
        box.stop()
