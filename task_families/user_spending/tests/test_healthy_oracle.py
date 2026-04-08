"""End-to-end healthy-oracle test for user_spending.

This test intentionally uses the real Docker-backed sandbox and the real
family verifier. It rebuilds the sandbox image, then runs the family's
single checked-in `oracle.json` flow against every episode as part of
the repo-root `pytest -q` suite.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.family import load_family
from harness.oracle import check_family_oracle_health
from harness.sandbox import SandboxConfig, build_image, docker_available


FAMILY_ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(
    not docker_available(),
    reason="docker daemon is not reachable",
)


@pytest.fixture(scope="module")
def image() -> str:
    build_image(force=True)
    return "toolsmithbench:latest"


def _format_failures(report, *, label: str) -> str:
    failed = [r for r in report.reports if not r.success]
    if not failed:
        return ""
    details = "\n".join(
        f"  - {label} {r.task}: {r.error or r.short_status()}" for r in failed
    )
    return f"{label} failures:\n{details}"


def test_healthy_oracle_end_to_end(image, tmp_path):
    family = load_family(FAMILY_ROOT)
    sandbox_config = SandboxConfig(image=image)

    report = check_family_oracle_health(
        family=family,
        sandbox_config=sandbox_config,
        runs_root=tmp_path / "oracle",
    )

    failures = _format_failures(report, label="oracle")
    if failures:
        pytest.fail(failures)

    assert report.all_passed
    assert report.n_total == len(family.task_order())
