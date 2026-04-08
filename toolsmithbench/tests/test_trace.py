"""Tests for the JSONL trace logger and schema."""

from __future__ import annotations

import json

from harness.trace import EventType, TraceLogger, load_trace


def test_trace_round_trip(tmp_path):
    path = tmp_path / "trace.jsonl"
    with TraceLogger(path) as log:
        log.episode_start(family="hidden_failure", task="silent_csv", model="claude")
        log.log(EventType.META_TOOL_CALL, {"name": "list_tools", "arguments": {}})
        log.log(EventType.META_TOOL_RESULT, {"ok": True, "n_tools": 5})
        log.note("seeded builtins", count=5)
        log.episode_end(success=True, score=0.83)

    events = list(load_trace(path))
    assert [e.type for e in events] == [
        EventType.EPISODE_START,
        EventType.META_TOOL_CALL,
        EventType.META_TOOL_RESULT,
        EventType.NOTE,
        EventType.EPISODE_END,
    ]
    assert events[0].payload["family"] == "hidden_failure"
    assert events[3].payload["count"] == 5
    assert events[-1].payload["score"] == 0.83
    # seq is monotonic, starts at 1
    assert [e.seq for e in events] == [1, 2, 3, 4, 5]


def test_trace_is_valid_jsonl(tmp_path):
    path = tmp_path / "trace.jsonl"
    with TraceLogger(path) as log:
        log.note("hello")
        log.error("uh oh", code="E_BAD")

    raw_lines = path.read_text().splitlines()
    assert len(raw_lines) == 2
    for line in raw_lines:
        # every line is independently parseable
        d = json.loads(line)
        assert "seq" in d and "timestamp" in d and "type" in d


def test_trace_logger_is_append_only(tmp_path):
    path = tmp_path / "trace.jsonl"
    with TraceLogger(path) as log:
        log.note("first")
    # second logger on the same path keeps existing content
    with TraceLogger(path) as log:
        log.note("second")
    events = list(load_trace(path))
    assert [e.payload["message"] for e in events] == ["first", "second"]
    # The second logger restarts seq numbering from 1 (per-instance counter).
    # That's deliberate; verifiers should treat (run_id, seq) as the key.
    assert [e.seq for e in events] == [1, 1]
