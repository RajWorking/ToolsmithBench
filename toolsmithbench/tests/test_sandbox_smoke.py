"""Smoke tests for the docker-backed sandbox.

Skipped automatically when the docker daemon isn't reachable so the rest of
the test suite stays runnable in any environment.
"""

from __future__ import annotations

import pytest

from harness.sandbox.docker import (
    DockerSandbox,
    SandboxConfig,
    build_image,
    docker_available,
)
from harness.sandbox.mounts import CONTAINER_TOOLS, CONTAINER_WORK, MountSet

pytestmark = pytest.mark.skipif(
    not docker_available(),
    reason="docker daemon is not reachable",
)


@pytest.fixture(scope="module")
def image():
    build_image()
    return "toolsmithbench:latest"


def _mounts(tmp_path):
    return MountSet.for_episode(
        tools_host=tmp_path / "tools",
        work_host=tmp_path / "work",
    )


def test_sandbox_echo(tmp_path, image):
    cfg = SandboxConfig(image=image, default_timeout=10)
    with DockerSandbox(cfg, _mounts(tmp_path)) as box:
        result = box.exec(["echo", "hello"])
    assert result.exit_code == 0
    assert result.stdout_text.strip() == "hello"
    assert not result.timed_out


def test_sandbox_workdir_default_is_work(tmp_path, image):
    cfg = SandboxConfig(image=image, default_timeout=10)
    with DockerSandbox(cfg, _mounts(tmp_path)) as box:
        result = box.exec(["pwd"])
    assert result.stdout_text.strip() == CONTAINER_WORK


def test_sandbox_tools_mount_is_writable_and_persists(tmp_path, image):
    cfg = SandboxConfig(image=image, default_timeout=10)
    with DockerSandbox(cfg, _mounts(tmp_path)) as box:
        result = box.exec(
            ["sh", "-c", f"echo persisted > {CONTAINER_TOOLS}/marker.txt && cat {CONTAINER_TOOLS}/marker.txt"]
        )
    assert result.exit_code == 0
    assert "persisted" in result.stdout_text
    # File survives container teardown because /tools is bind-mounted.
    host_file = tmp_path / "tools" / "marker.txt"
    assert host_file.exists()
    assert host_file.read_text().strip() == "persisted"


def test_sandbox_network_disabled_by_default(tmp_path, image):
    cfg = SandboxConfig(image=image, default_timeout=10)
    with DockerSandbox(cfg, _mounts(tmp_path)) as box:
        # `getent hosts` is a small, dependency-free way to ask for DNS.
        # With --network=none, this should fail (non-zero exit).
        result = box.exec(["getent", "hosts", "example.com"])
    assert result.exit_code != 0


def test_sandbox_exec_timeout(tmp_path, image):
    cfg = SandboxConfig(image=image, default_timeout=2.0)
    with DockerSandbox(cfg, _mounts(tmp_path)) as box:
        result = box.exec(["sleep", "5"], timeout=1.0)
    assert result.timed_out is True
    assert result.exit_code == 124


def test_sandbox_stdin(tmp_path, image):
    cfg = SandboxConfig(image=image, default_timeout=10)
    with DockerSandbox(cfg, _mounts(tmp_path)) as box:
        result = box.exec(["cat"], stdin=b"piped input\n")
    assert result.stdout_text == "piped input\n"


def test_sandbox_has_gpp_available(tmp_path, image):
    cfg = SandboxConfig(image=image, default_timeout=10)
    with DockerSandbox(cfg, _mounts(tmp_path)) as box:
        result = box.exec(["g++", "--version"])
    assert result.exit_code == 0
