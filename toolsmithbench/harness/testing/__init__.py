"""Public testing utilities for the harness.

These exist so external task families (and their test suites) can reuse
the same test scaffolding the harness's own tests use, without depending
on private test code under `toolsmithbench/tests/`.

Currently exposes:

  * `FakeSandbox` — a `subprocess`-backed stand-in for `DockerSandbox`,
    suitable for unit tests and CI environments without a Docker daemon.
  * hidden-test helpers used by shipped task-family test suites.
"""

from harness.testing.fake_sandbox import FakeSandbox
from harness.testing.hidden_test_support import (
    build_hidden_tests_report,
    make_temp_answer_dir,
    run_with_work_dir,
)

__all__ = [
    "FakeSandbox",
    "build_hidden_tests_report",
    "make_temp_answer_dir",
    "run_with_work_dir",
]
