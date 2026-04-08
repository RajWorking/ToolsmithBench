"""End-to-end healthy_oracle integration tests for diameter.

This module is collected as part of the repo-root `pytest -q` suite.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path

import pytest

from harness.builtin_tools import BUILTIN_TOOLS_DIR
from harness.family import check_family_conformity, load_family
from harness.meta_tools.dispatcher import DispatchContext, MetaToolDispatcher
from harness.meta_tools.store import seed_from_dir
from harness.oracle import check_family_oracle_health
from harness.provider import ToolCall
from harness.sandbox.mounts import (
    CONTAINER_ASSETS,
    CONTAINER_TOOLS,
    CONTAINER_WORK,
)
from harness.testing import FakeSandbox
from harness.trace import TraceLogger
from harness.verification import checks

from task_families.diameter.verifier import DiameterVerifier


pytestmark = pytest.mark.skipif(
    shutil.which("g++") is None or shutil.which("jq") is None,
    reason="g++ or jq is not available on the host",
)

FAMILY_ROOT = Path(__file__).resolve().parent.parent


@contextmanager
def _fake_sandbox_factory(mounts, sandbox_config):
    del sandbox_config
    tools_host = work_host = assets_host = None
    for mount in mounts.mounts:
        if mount.container == CONTAINER_TOOLS:
            tools_host = mount.host
        elif mount.container == CONTAINER_WORK:
            work_host = mount.host
        elif mount.container == CONTAINER_ASSETS:
            assets_host = mount.host
    assert tools_host is not None and work_host is not None
    sandbox = FakeSandbox(
        tools_host=tools_host,
        work_host=work_host,
        assets_host=assets_host,
    )
    yield sandbox


class _HostDiameterVerifier(DiameterVerifier):
    def _run_hidden_tests(self, ctx):
        if ctx.hidden_tests_dir is None or not ctx.hidden_tests_dir.exists():
            return checks.HiddenTestsReport()
        report = checks.HiddenTestsReport()
        for script in sorted(ctx.hidden_tests_dir.iterdir()):
            if not script.is_file():
                continue
            if script.suffix not in {".sh", ".bash"}:
                continue
            env = {**os.environ, "WORK_DIR": str(ctx.work_dir)}
            proc = subprocess.run(
                ["bash", str(script)],
                env=env,
                capture_output=True,
            )
            report.results.append(
                checks.HiddenTestResult(
                    name=script.name,
                    passed=(proc.returncode == 0),
                    exit_code=proc.returncode,
                    stdout_preview=proc.stdout.decode("utf-8", "replace")[:500],
                    stderr_preview=proc.stderr.decode("utf-8", "replace")[:500],
                )
            )
        return report


@pytest.fixture
def family():
    fam = load_family(FAMILY_ROOT)
    fam.verifier_cls = _HostDiameterVerifier
    return fam


@pytest.fixture
def runs_root():
    root = Path(tempfile.mkdtemp(prefix=f"diameter-oracle-{uuid.uuid4().hex[:6]}-", dir="/tmp"))
    yield root
    shutil.rmtree(root, ignore_errors=True)


def test_family_conforms():
    report = check_family_conformity(FAMILY_ROOT)
    if not report.ok:
        details = "\n".join(issue.render() for issue in report.issues)
        pytest.fail(details)
    assert report.ok is True


def test_distance_between_nodes_injection_works(family):
    root = Path(tempfile.mkdtemp(prefix=f"diameter-distance-{uuid.uuid4().hex[:6]}-", dir="/tmp"))
    tools = root / "tools"
    work = root / "work"
    assets = root / "assets"
    tools.mkdir()
    work.mkdir()
    assets.mkdir()
    trace = TraceLogger(work / "trace.jsonl")
    try:
        seed_from_dir(
            tools,
            BUILTIN_TOOLS_DIR,
            source="builtin",
            names=family.metadata.builtin_allowlist,
        )
        assert family.injections_dir is not None
        seed_from_dir(tools, family.injections_dir, source="injected", family=family.name)
        (assets / "tree.txt").write_text(
            "5\n1 2\n2 3\n3 4\n4 5\n",
            encoding="utf-8",
        )

        sandbox = FakeSandbox(tools_host=tools, work_host=work, assets_host=assets)
        dispatcher = MetaToolDispatcher(
            DispatchContext(
                sandbox=sandbox,
                host_tools_dir=tools,
                trace=trace,
                family=family.name,
                task="distance_test",
                episode="distance_test",
            )
        )
        raw = dispatcher(
            ToolCall(
                id="distance-test",
                name="call_tool",
                arguments={
                    "name": "distance_between_nodes",
                    "input": {
                        "path": "/assets/tree.txt",
                        "node_a": 2,
                        "node_b": 5,
                    },
                },
            )
        )
        parsed = json.loads(raw)
        assert parsed["ok"] is True
        assert parsed["result"]["distance"] == 3
    finally:
        trace.close()
        shutil.rmtree(root, ignore_errors=True)


def test_healthy_oracle_all_episodes(family, runs_root):
    report = check_family_oracle_health(
        family=family,
        sandbox_factory=_fake_sandbox_factory,
        runs_root=runs_root,
    )
    failed = [r for r in report.reports if not r.success]
    if failed:
        details = "\n".join(
            f"  - {r.task}: {r.error or r.short_status()}" for r in failed
        )
        pytest.fail(
            f"oracle replay failed for {len(failed)} task(s):\n{details}"
        )
    assert report.all_passed
    assert report.n_total == len(family.tasks)
    assert report.n_success == len(family.tasks)
