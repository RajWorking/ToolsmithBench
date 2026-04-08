"""Sealed control surface exposed to the LLM.

Three tools, and only three: list_tools, call_tool, register_tool. Every
action the agent takes — even reading a file — flows through one of these.
The agent cannot edit or replace any of this code; it lives in the harness
package, not in /tools.
"""

from harness.meta_tools.dispatcher import MetaToolDispatcher
from harness.meta_tools.manifest import (
    Manifest,
    ManifestError,
    ManifestProvenance,
    load_manifest,
    save_manifest,
)
from harness.meta_tools.schemas import meta_tool_schemas

__all__ = [
    "MetaToolDispatcher",
    "Manifest",
    "ManifestError",
    "ManifestProvenance",
    "load_manifest",
    "save_manifest",
    "meta_tool_schemas",
]
