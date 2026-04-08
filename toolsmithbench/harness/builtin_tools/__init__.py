"""Built-in tools shipped with the harness.

These directories are copied into the per-episode `tools/` directory at the
start of a run. Once seeded, they are *not special* — the agent can read,
edit, or replace them just like any other tool.
"""

from pathlib import Path

BUILTIN_TOOLS_DIR = Path(__file__).parent
