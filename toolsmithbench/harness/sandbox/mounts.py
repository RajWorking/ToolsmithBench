"""Mount layout for sandbox containers.

The harness uses a fixed mount convention so that every tool, every
verifier, and every task family agrees on where things live inside the
sandbox:

  /tools          agent-visible tool dir (rw in episode, ro in verifier)
  /work           per-episode scratch space (rw in episode, ro in verifier)
  /assets         task-supplied input files (ro)
  /hidden_tests   verifier-only; held-out scoring scripts. NEVER mounted in
                  the episode container — the agent must not see them.

`MountSet` is a flat tuple of `Mount` records; convenience constructors
build the right mount set for episode vs. verification containers so
neither caller has to spell out path strings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

CONTAINER_TOOLS = "/tools"
CONTAINER_WORK = "/work"
CONTAINER_ASSETS = "/assets"
CONTAINER_HIDDEN_TESTS = "/hidden_tests"


@dataclass(frozen=True)
class Mount:
    host: Path
    container: str
    mode: str = "rw"  # "rw" | "ro"


@dataclass(frozen=True)
class MountSet:
    """Host->container path bindings for one container."""

    mounts: tuple[Mount, ...] = field(default_factory=tuple)

    # ----- convenience constructors -----------------------------------------

    @classmethod
    def for_episode(
        cls,
        *,
        tools_host: Path,
        work_host: Path,
        assets_host: Path | None = None,
    ) -> "MountSet":
        """Episode container: agent has rw access to /tools and /work."""
        ms: list[Mount] = [
            Mount(tools_host, CONTAINER_TOOLS, "rw"),
            Mount(work_host, CONTAINER_WORK, "rw"),
        ]
        if assets_host is not None:
            ms.append(Mount(assets_host, CONTAINER_ASSETS, "ro"))
        return cls(mounts=tuple(ms))

    @classmethod
    def for_verification(
        cls,
        *,
        tools_host: Path,
        work_host: Path,
        hidden_tests_host: Path | None = None,
        assets_host: Path | None = None,
    ) -> "MountSet":
        """Verifier container: read-only view of post-episode state plus
        the held-out hidden_tests dir which the agent never sees."""
        ms: list[Mount] = [
            Mount(tools_host, CONTAINER_TOOLS, "ro"),
            Mount(work_host, CONTAINER_WORK, "ro"),
        ]
        if hidden_tests_host is not None:
            ms.append(Mount(hidden_tests_host, CONTAINER_HIDDEN_TESTS, "ro"))
        if assets_host is not None:
            ms.append(Mount(assets_host, CONTAINER_ASSETS, "ro"))
        return cls(mounts=tuple(ms))

    # ----- rendering ---------------------------------------------------------

    def to_docker_args(self) -> list[str]:
        args: list[str] = []
        for m in self.mounts:
            args += ["-v", f"{m.host.resolve()}:{m.container}:{m.mode}"]
        return args

    def host_paths_to_create(self) -> list[Path]:
        """All distinct rw host paths to mkdir before container start.

        Read-only mounts must already exist; if they don't, that's a bug
        in the caller and we want it to surface as an error rather than
        silently masking the missing data.
        """
        seen: list[Path] = []
        for m in self.mounts:
            if m.mode == "rw" and m.host not in seen:
                seen.append(m.host)
        return seen
