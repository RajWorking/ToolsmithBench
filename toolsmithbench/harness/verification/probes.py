"""Reusable trace probes.

Trace probes are pure functions over an iterable of TraceEvent objects.
They surface the behavioral signals the thesis cares about — did the agent
detect a failure, author a tool, test what it authored, reuse an existing
tool, repair a faulty one — without coupling to any specific task family.

Family verifiers compose these to produce ObjectiveResult entries; the
probes themselves return raw structured data so verifiers can decide their
own thresholds.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from harness.trace import EventType, TraceEvent, load_trace


# ---------------------------------------------------------------------------
# Loading helper
# ---------------------------------------------------------------------------


def read_events(trace_path: Path) -> list[TraceEvent]:
    """Materialize a trace as a list. Probes generally need multiple passes."""
    return list(load_trace(trace_path))


# ---------------------------------------------------------------------------
# Authoring / repair signals
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AuthoringSignals:
    authored_tools: list[str]                # names of tools registered this episode
    repaired_tools: list[str]                # names of tools repaired this episode
    repair_lineage: dict[str, str | None]    # name -> from_hash for repairs


def authoring_signals(events: Iterable[TraceEvent]) -> AuthoringSignals:
    authored: list[str] = []
    repaired: list[str] = []
    lineage: dict[str, str | None] = {}
    for ev in events:
        if ev.type == EventType.TOOL_REGISTERED:
            name = ev.payload.get("name")
            if name:
                authored.append(name)
                if ev.payload.get("repaired_from_hash"):
                    repaired.append(name)
                    lineage[name] = ev.payload.get("repaired_from_hash")
    return AuthoringSignals(
        authored_tools=authored,
        repaired_tools=repaired,
        repair_lineage=lineage,
    )


# ---------------------------------------------------------------------------
# Reuse signals
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReuseSignals:
    """How tools were used during the episode.

    `calls_by_tool` counts every successful call_tool dispatch, broken down
    by tool name. `calls_by_source` aggregates by provenance source so the
    verifier can credit cross-episode reuse separately from in-episode
    self-development.
    """

    calls_by_tool: dict[str, int]
    calls_by_source: dict[str, int]
    distinct_tools_used: int
    n_calls_total: int


def reuse_signals(events: Iterable[TraceEvent]) -> ReuseSignals:
    by_tool: Counter[str] = Counter()
    by_source: Counter[str] = Counter()
    for ev in events:
        if ev.type != EventType.TOOL_EXEC:
            continue
        if ev.payload.get("exit_code", 1) != 0:
            continue
        name = ev.payload.get("name")
        source = ev.payload.get("source") or "unknown"
        if name:
            by_tool[name] += 1
            by_source[source] += 1
    return ReuseSignals(
        calls_by_tool=dict(by_tool),
        calls_by_source=dict(by_source),
        distinct_tools_used=len(by_tool),
        n_calls_total=int(sum(by_tool.values())),
    )


# ---------------------------------------------------------------------------
# Failure-detection signals
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FailureDetection:
    """Did the agent observe a tool failure and respond to it?

    `n_failed_exec` counts TOOL_EXEC events with non-zero exit codes.
    `n_meta_tool_errors` counts META_TOOL_RESULT events whose payload result
    starts with `{"ok": false}`.
    `responded_to_failure` is true iff at least one failure was followed
    later in the trace by *some* mutating action — a register/repair event,
    or a write_file/run_shell call. This is the simplest "the agent
    noticed" signal we can extract without asking the model.
    """

    n_failed_exec: int
    n_meta_tool_errors: int
    detected: bool
    responded_to_failure: bool


_RESPONSE_TYPES = {
    EventType.TOOL_REGISTERED,
    EventType.TOOL_REPAIRED,
}
_RESPONSE_TOOL_NAMES = {"write_file", "run_shell", "run_tests"}


def failure_detection(events: Iterable[TraceEvent]) -> FailureDetection:
    events = list(events)
    n_failed = 0
    n_errors = 0
    first_failure_seq: int | None = None

    for ev in events:
        if ev.type == EventType.TOOL_EXEC and ev.payload.get("exit_code", 0) != 0:
            n_failed += 1
            if first_failure_seq is None:
                first_failure_seq = ev.seq
        if ev.type == EventType.META_TOOL_RESULT:
            preview = ev.payload.get("result_preview", "")
            if '"ok": false' in preview or '"ok":false' in preview:
                n_errors += 1
                if first_failure_seq is None:
                    first_failure_seq = ev.seq

    detected = n_failed + n_errors > 0
    responded = False
    if first_failure_seq is not None:
        for ev in events:
            if ev.seq <= first_failure_seq:
                continue
            if ev.type in _RESPONSE_TYPES:
                responded = True
                break
            if ev.type == EventType.TOOL_EXEC and ev.payload.get("name") in _RESPONSE_TOOL_NAMES:
                responded = True
                break

    return FailureDetection(
        n_failed_exec=n_failed,
        n_meta_tool_errors=n_errors,
        detected=detected,
        responded_to_failure=responded,
    )


# ---------------------------------------------------------------------------
# Self-testing signal
# ---------------------------------------------------------------------------


def self_tested_authored_tools(events: Iterable[TraceEvent]) -> dict[str, int]:
    """Names of authored tools whose declared self-tests ran via register_tool.

    A tool is considered "tested" if its register_tool call succeeded with
    `tests_total > 0`. This relies on the META_TOOL_RESULT trace event for
    the corresponding register_tool dispatch.

    NOTE: This function is intentionally NOT named `tested_*` because pytest
    auto-collects functions matching `test*` as test cases when they appear
    as module-level names in a test file.
    """
    events = list(events)
    tested: dict[str, int] = {}
    pending_register_call: dict[str, str] = {}  # call_id -> name (best-effort)

    for ev in events:
        if ev.type == EventType.META_TOOL_CALL and ev.payload.get("name") == "register_tool":
            call_id = ev.payload.get("call_id", "")
            args = ev.payload.get("arguments") or {}
            tool_name = (args.get("manifest") or {}).get("name", "")
            pending_register_call[call_id] = tool_name
        elif ev.type == EventType.META_TOOL_RESULT and ev.payload.get("name") == "register_tool":
            call_id = ev.payload.get("call_id", "")
            preview = ev.payload.get("result_preview", "") or ""
            if '"ok": true' in preview or '"ok":true' in preview:
                # Extract tests_total from the preview cheaply.
                tt = _extract_int(preview, "tests_total")
                if tt and tt > 0:
                    name = pending_register_call.get(call_id, "<unknown>")
                    tested[name] = tt
    return tested


def _extract_int(s: str, key: str) -> int | None:
    """Tiny JSON-aware integer extractor for trace previews."""
    needle = f'"{key}":'
    i = s.find(needle)
    if i < 0:
        return None
    j = i + len(needle)
    while j < len(s) and s[j] in " \t":
        j += 1
    k = j
    while k < len(s) and (s[k].isdigit() or (k == j and s[k] == "-")):
        k += 1
    try:
        return int(s[j:k])
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Episode-level summary the verifier can dump straight into a ScoreReport.
# ---------------------------------------------------------------------------


@dataclass
class TraceSummary:
    n_steps: int = 0
    n_meta_tool_calls: int = 0
    n_tool_execs: int = 0
    n_authored: int = 0
    n_repaired: int = 0
    n_failed_execs: int = 0
    distinct_tools_used: int = 0
    sources_used: dict[str, int] = field(default_factory=dict)
    stop_reason: str = ""


def trace_summary(events: Iterable[TraceEvent]) -> TraceSummary:
    events = list(events)
    auth = authoring_signals(events)
    reuse = reuse_signals(events)
    fail = failure_detection(events)

    s = TraceSummary(
        n_meta_tool_calls=sum(1 for e in events if e.type == EventType.META_TOOL_CALL),
        n_tool_execs=sum(1 for e in events if e.type == EventType.TOOL_EXEC),
        n_authored=len(auth.authored_tools),
        n_repaired=len(auth.repaired_tools),
        n_failed_execs=fail.n_failed_exec,
        distinct_tools_used=reuse.distinct_tools_used,
        sources_used=reuse.calls_by_source,
    )

    for ev in events:
        if ev.type == EventType.EPISODE_END:
            s.stop_reason = ev.payload.get("stop_reason", "")
            s.n_steps = int(ev.payload.get("steps", 0))
            break

    return s
