"""Backward-compat shim — FakeSandbox now lives in harness.testing.

Existing harness tests import from `tests.fake_sandbox`; this re-export
keeps them working while the canonical home is `harness.testing`.
"""

from harness.testing.fake_sandbox import FakeSandbox

__all__ = ["FakeSandbox"]
