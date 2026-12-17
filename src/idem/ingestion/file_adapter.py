"""File/folder ingestion adapter (Phase 3 Step 4).

Reads small synthetic files from one folder in sorted filename order. Capture
time is ``base_time + index * interval_s``; it never uses file mtime or the
system clock. ``ingested_at`` comes from an injectable clock callable.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

from idem.ingestion.interfaces import SourceAdapter, SourceItem, SourceType

Clock = Callable[[], datetime]


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _finite_real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite real number")
    try:
        converted = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be a finite real number") from None
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be a finite real number")
    return converted


class FileAdapter:
    """Source adapter for one folder of files (synthetic data in Phase 3)."""

    def __init__(
        self,
        folder: str | Path,
        *,
        source_id: str,
        base_time: datetime,
        interval_s: float,
        source_type: SourceType = "file",
        source_clock_offset_s: float = 0.0,
        clock: Clock | None = None,
    ) -> None:
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("source_id must be a non-empty string")
        if not isinstance(source_type, str) or source_type != "file":
            raise ValueError('FileAdapter requires source_type "file"')
        if (
            not isinstance(base_time, datetime)
            or base_time.tzinfo is None
            or base_time.utcoffset() is None
        ):
            raise ValueError("base_time must be a timezone-aware datetime")
        interval = _finite_real("interval_s", interval_s)
        if interval < 0.0:
            raise ValueError("interval_s must be non-negative")
        offset = _finite_real("source_clock_offset_s", source_clock_offset_s)
        if clock is None:
            resolved_clock: Clock = _utc_now
        elif callable(clock):
            resolved_clock = clock
        else:
            raise TypeError("clock must be callable or None")

        self._folder = Path(folder)
        self._source_id = source_id
        self._source_type: SourceType = "file"
        self._base_time = base_time
        self._interval_s = interval
        self._offset_s = offset
        self._clock = resolved_clock

    def iter_items(self) -> Iterator[SourceItem]:
        if not self._folder.exists():
            raise FileNotFoundError(self._folder)
        if not self._folder.is_dir():
            raise NotADirectoryError(self._folder)
        files = sorted(
            (path for path in self._folder.iterdir() if path.is_file()),
            key=lambda path: path.name,
        )
        for index, path in enumerate(files):
            payload = path.read_bytes()
            timestamp = self._base_time + timedelta(seconds=index * self._interval_s)
            yield SourceItem(
                source_id=self._source_id,
                source_type=self._source_type,
                observation_id=f"{self._source_id}:{index:06d}",
                timestamp=timestamp,
                ingested_at=self._clock(),
                frame_ref=path.name,
                payload=payload,
                source_clock_offset_s=self._offset_s,
            )


__all__ = ["Clock", "FileAdapter", "SourceAdapter"]
