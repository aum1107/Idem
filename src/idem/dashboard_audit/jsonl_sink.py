"""JSONL file audit sink (Phase 3 Step 4).

One ``AuditEvent`` per JSON line. For synthetic stub data only: the sink has
no retention or access control and refuses ``is_stub`` False events with
``ValueError`` until a later phase defines both (D-16).
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from idem.dashboard_audit.interfaces import AuditEvent, AuditSink


class JsonlAuditSink:
    """Append-only JSONL audit sink for synthetic stub events."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)

    def write(self, event: AuditEvent) -> None:
        if not isinstance(event, AuditEvent):
            raise TypeError("event must be an AuditEvent")
        if not event.is_stub:
            raise ValueError(
                "Phase 3 file audit sink accepts stub events only (is_stub=True); "
                "retention and access control are not defined"
            )
        record = asdict(event)
        record["timestamp"] = event.timestamp.isoformat()
        record["ingested_at"] = event.ingested_at.isoformat()
        line = json.dumps(record, sort_keys=True, allow_nan=False)
        with self._path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")


__all__ = ["AuditSink", "JsonlAuditSink"]
