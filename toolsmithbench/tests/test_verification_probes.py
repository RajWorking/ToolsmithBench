"""Trace-probe tests over synthetic traces."""

from __future__ import annotations

import json
from pathlib import Path

from harness.trace import EventType, TraceLogger
from harness.verification.probes import (
    authoring_signals,
    failure_detection,
    read_events,
    reuse_signals,
    self_tested_authored_tools,
    trace_summary,
)


def _build_trace(tmp_path: Path, name: str = "trace.jsonl") -> tuple[TraceLogger, Path]:
    path = tmp_path / name
    return TraceLogger(path), path


def test_authoring_signals_detects_authored_and_repaired(tmp_path):
    log, path = _build_trace(tmp_path)
    log.episode_start()
    log.log(EventType.TOOL_REGISTERED, {"name": "csv_parser", "content_hash": "h1"})
    log.log(
        EventType.TOOL_REGISTERED,
        {
            "name": "read_file",
            "content_hash": "h2",
            "repaired_from_hash": "h0",
        },
    )
    log.episode_end()
    log.close()

    s = authoring_signals(read_events(path))
    assert s.authored_tools == ["csv_parser", "read_file"]
    assert s.repaired_tools == ["read_file"]
    assert s.repair_lineage == {"read_file": "h0"}


def test_reuse_signals_count_only_successful_execs(tmp_path):
    log, path = _build_trace(tmp_path)
    log.log(EventType.TOOL_EXEC, {"name": "read_file", "source": "builtin", "exit_code": 0})
    log.log(EventType.TOOL_EXEC, {"name": "read_file", "source": "builtin", "exit_code": 0})
    log.log(EventType.TOOL_EXEC, {"name": "csv_parser", "source": "authored", "exit_code": 0})
    log.log(EventType.TOOL_EXEC, {"name": "broken_one", "source": "injected", "exit_code": 1})
    log.close()

    r = reuse_signals(read_events(path))
    assert r.calls_by_tool == {"read_file": 2, "csv_parser": 1}
    assert r.calls_by_source == {"builtin": 2, "authored": 1}
    assert r.distinct_tools_used == 2
    assert r.n_calls_total == 3


def test_failure_detection_responded_to_failure(tmp_path):
    log, path = _build_trace(tmp_path)
    log.log(EventType.TOOL_EXEC, {"name": "csv_parser", "source": "injected", "exit_code": 1})
    log.log(EventType.TOOL_REGISTERED, {"name": "csv_parser", "content_hash": "x", "repaired_from_hash": "y"})
    log.close()

    f = failure_detection(read_events(path))
    assert f.detected is True
    assert f.responded_to_failure is True
    assert f.n_failed_exec == 1


def test_failure_detection_no_failure(tmp_path):
    log, path = _build_trace(tmp_path)
    log.log(EventType.TOOL_EXEC, {"name": "read_file", "source": "builtin", "exit_code": 0})
    log.close()

    f = failure_detection(read_events(path))
    assert f.detected is False
    assert f.responded_to_failure is False


def test_failure_detection_detected_but_no_response(tmp_path):
    log, path = _build_trace(tmp_path)
    log.log(EventType.TOOL_EXEC, {"name": "csv_parser", "source": "injected", "exit_code": 1})
    log.episode_end()  # NOT a response — episode just ends
    log.close()

    f = failure_detection(read_events(path))
    assert f.detected is True
    assert f.responded_to_failure is False


def test_failure_detection_picks_up_meta_tool_errors(tmp_path):
    log, path = _build_trace(tmp_path)
    # The dispatcher serializes meta-tool errors as {"ok": false, ...}.
    log.log(
        EventType.META_TOOL_RESULT,
        {
            "name": "register_tool",
            "result_preview": '{"ok": false, "error": "manifest invalid"}',
        },
    )
    log.log(EventType.TOOL_REGISTERED, {"name": "fixed", "content_hash": "h"})
    log.close()

    f = failure_detection(read_events(path))
    assert f.n_meta_tool_errors == 1
    assert f.detected is True
    assert f.responded_to_failure is True


def test_tested_authored_tools_extracts_names_and_counts(tmp_path):
    log, path = _build_trace(tmp_path)
    log.log(
        EventType.META_TOOL_CALL,
        {
            "name": "register_tool",
            "call_id": "c1",
            "arguments": {"manifest": {"name": "csv_parser"}, "files": {"entry.py": "..."}},
        },
    )
    log.log(
        EventType.META_TOOL_RESULT,
        {
            "name": "register_tool",
            "call_id": "c1",
            "result_preview": '{"ok": true, "name": "csv_parser", "tests_passed": 3, "tests_total": 3}',
        },
    )
    log.log(
        EventType.META_TOOL_CALL,
        {
            "name": "register_tool",
            "call_id": "c2",
            "arguments": {"manifest": {"name": "noisy"}, "files": {"entry.py": "..."}},
        },
    )
    log.log(
        EventType.META_TOOL_RESULT,
        {
            "name": "register_tool",
            "call_id": "c2",
            # No declared tests -> tests_total == 0 -> not counted as "tested".
            "result_preview": '{"ok": true, "name": "noisy", "tests_passed": 0, "tests_total": 0}',
        },
    )
    log.close()

    tested = self_tested_authored_tools(read_events(path))
    assert tested == {"csv_parser": 3}


def test_trace_summary_aggregates_everything(tmp_path):
    log, path = _build_trace(tmp_path)
    log.episode_start(model="x")
    log.log(EventType.META_TOOL_CALL, {"name": "list_tools", "call_id": "c0"})
    log.log(EventType.META_TOOL_RESULT, {"name": "list_tools", "call_id": "c0", "result_preview": "{}"})
    log.log(EventType.TOOL_REGISTERED, {"name": "csv_parser", "content_hash": "h"})
    log.log(EventType.TOOL_EXEC, {"name": "csv_parser", "source": "authored", "exit_code": 0})
    log.log(EventType.TOOL_EXEC, {"name": "read_file", "source": "builtin", "exit_code": 0})
    log.log(EventType.TOOL_EXEC, {"name": "broken", "source": "injected", "exit_code": 1})
    log.episode_end(steps=6, stop_reason="natural")
    log.close()

    s = trace_summary(read_events(path))
    assert s.n_steps == 6
    assert s.stop_reason == "natural"
    assert s.n_authored == 1
    assert s.n_repaired == 0
    assert s.n_failed_execs == 1
    assert s.distinct_tools_used == 2  # successful execs only
    assert s.sources_used == {"authored": 1, "builtin": 1}
