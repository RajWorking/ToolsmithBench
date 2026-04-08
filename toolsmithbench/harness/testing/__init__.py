"""Public testing utilities for the harness.

These exist so external task families (and their test suites) can reuse
the same test scaffolding the harness's own tests use, without depending
on private test code under `toolsmithbench/tests/`.

Currently exposes:

  * `FakeSandbox` — a `subprocess`-backed stand-in for `DockerSandbox`,
    suitable for unit tests and CI environments without a Docker daemon.
"""

from harness.testing.fake_sandbox import FakeSandbox

__all__ = ["FakeSandbox"]
