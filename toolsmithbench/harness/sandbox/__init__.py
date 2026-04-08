"""Sandbox: docker-backed isolated execution for episode and verifier runs."""

from harness.sandbox.docker import (
    DockerSandbox,
    ExecResult,
    SandboxConfig,
    SandboxError,
    build_image,
    docker_available,
    ephemeral_sandbox,
)
from harness.sandbox.mounts import (
    CONTAINER_ASSETS,
    CONTAINER_HIDDEN_TESTS,
    CONTAINER_TOOLS,
    CONTAINER_WORK,
    Mount,
    MountSet,
)

__all__ = [
    "DockerSandbox",
    "ExecResult",
    "SandboxConfig",
    "SandboxError",
    "build_image",
    "docker_available",
    "ephemeral_sandbox",
    "Mount",
    "MountSet",
    "CONTAINER_TOOLS",
    "CONTAINER_WORK",
    "CONTAINER_ASSETS",
    "CONTAINER_HIDDEN_TESTS",
]
