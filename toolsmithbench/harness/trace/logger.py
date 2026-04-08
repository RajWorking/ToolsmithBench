"""Append-only JSONL trace logger.

Single writer per file. Thread-safe within a process via a Lock; we do not
attempt cross-process locking because each episode owns its own trace file.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from harness.trace.schema import EventType, TraceEvent


class TraceLogger:
    """Open a JSONL file for append; emit one event per `log()` call."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")
        self._lock = threading.Lock()
        self._seq = 0

    # ----- core API ----------------------------------------------------------

    def log(self, type: EventType, payload: dict[str, Any] | None = None) -> TraceEvent:
        with self._lock:
            self._seq += 1
            event = TraceEvent(
                seq=self._seq,
                timestamp=time.time(),
                type=type,
                payload=payload or {},
            )
            self._fh.write(event.to_json_line())
            self._fh.write("\n")
            self._fh.flush()
            return event

    # ----- convenience helpers ----------------------------------------------

    def episode_start(self, **payload: Any) -> TraceEvent:
        return self.log(EventType.EPISODE_START, payload)

    def episode_end(self, **payload: Any) -> TraceEvent:
        return self.log(EventType.EPISODE_END, payload)

    def note(self, message: str, **extra: Any) -> TraceEvent:
        return self.log(EventType.NOTE, {"message": message, **extra})

    def error(self, message: str, **extra: Any) -> TraceEvent:
        return self.log(EventType.ERROR, {"message": message, **extra})

    # ----- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            if not self._fh.closed:
                self._fh.flush()
                self._fh.close()

    def __enter__(self) -> "TraceLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
