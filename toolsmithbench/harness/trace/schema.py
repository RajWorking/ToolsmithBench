"""Trace event schema.

A trace is a JSONL file. Each line is one TraceEvent. Verifiers and trace
probes consume the file by reading line-by-line; the runner appends to it
during execution.

We deliberately keep this schema small and stable. Anything tool-specific or
provider-specific lives inside `payload` rather than as a top-level field.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterator


class EventType(str, Enum):
    # Episode lifecycle
    EPISODE_START = "episode_start"
    EPISODE_END = "episode_end"

    # Provider (LLM) interaction
    PROVIDER_REQUEST = "provider_request"
    PROVIDER_RESPONSE = "provider_response"

    # Tool dispatch (everything the agent does flows through call_tool /
    # register_tool / list_tools).
    META_TOOL_CALL = "meta_tool_call"
    META_TOOL_RESULT = "meta_tool_result"

    # When call_tool dispatches into a concrete tool inside /tools, we log
    # the inner exec separately so verifiers can probe what was actually run.
    TOOL_EXEC = "tool_exec"
    TOOL_REGISTERED = "tool_registered"
    TOOL_REPAIRED = "tool_repaired"

    # Free-form notes from the harness (mode switches, seeding, etc.)
    NOTE = "note"
    ERROR = "error"


@dataclass
class TraceEvent:
    """One structured event on the trace timeline."""

    seq: int
    timestamp: float
    type: EventType
    payload: dict[str, Any] = field(default_factory=dict)

    def to_json_line(self) -> str:
        d = asdict(self)
        # asdict turns the enum into the enum, not the value, on Py<3.11.
        d["type"] = self.type.value if isinstance(self.type, EventType) else self.type
        return json.dumps(d, ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_json_line(cls, line: str) -> "TraceEvent":
        d = json.loads(line)
        return cls(
            seq=d["seq"],
            timestamp=d["timestamp"],
            type=EventType(d["type"]),
            payload=d.get("payload", {}),
        )


def load_trace(path: Path) -> Iterator[TraceEvent]:
    """Iterate every event in a trace file in order."""
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            yield TraceEvent.from_json_line(line)
