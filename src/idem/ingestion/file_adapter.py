"""File/folder ingestion adapter (Phase 3 Step 4, revised Step 4b).

Reads small synthetic files from one folder in sorted filename order. Sorting
is by plain filename (code-point order); zero-pad numbered names if numeric
order is required (``frame10`` sorts before ``frame2``). Capture time is
``base_time + index * interval_s``; it never uses file mtime or the system
clock. ``ingested_at`` comes from an injectable clock callable.

Skipped files (recorded in the read-only ``skipped`` tuple as ``(name,
reason)`` after iteration; nothing raises for them):

- hidden files (name starts with ``.``): reason ``"hidden"``;
- ``Thumbs.db`` and ``desktop.ini`` (case-insensitive): reason
  ``"system_file"``;
- symlinks (``is_symlink``): reason ``"symlink"``;
- zero-byte files: reason ``"empty"``.

Subfolders stay ignored and are not recorded in ``skipped``. The checks run in
the order hidden, system_file, symlink, empty.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

from idem.ingestion.interfaces import (
    IDENTIFIER_MAX_LENGTH,
    SourceAdapter,
    SourceItem,
    SourceType,
    is_valid_identifier,
)

Clock = Callable[[], datetime]

_HIDDEN_PREFIX = "."
_SYSTEM_FILES = ("thumbs.db", "desktop.ini")
_OBSERVATION_SUFFIX_LENGTH = len(":000000")
_MAX_SOURCE_ID_LENGTH = IDENTIFIER_MAX_LENGTH - _OBSERVATION_SUFFIX_LENGTH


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


def _skip_reason(path: Path) -> str | None:
    """Return the skip reason for one folder entry, or None if it is a data file."""
    name = path.name
    if name.startswith(_HIDDEN_PREFIX):
        return "hidden"
    if name.lower() in _SYSTEM_FILES:
        return "system_file"
    if path.is_symlink():
        return "symlink"
    if not path.is_file():
        return None
    if path.stat().st_size == 0:
        return "empty"
    return None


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
        if not is_valid_identifier(source_id, max_length=_MAX_SOURCE_ID_LENGTH):
            raise ValueError(
                "source_id must match ^[A-Za-z0-9._:-]+$ and be at most 121 characters "
                "(leaving room for ':000000')"
            )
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
        self._skipped: tuple[tuple[str, str], ...] = ()

    @property
    def skipped(self) -> tuple[tuple[str, str], ...]:
        """Read-only ``(name, reason)`` entries skipped during the last iteration."""
        return self._skipped

    def iter_items(self) -> Iterator[SourceItem]:
        if not self._folder.exists():
            raise FileNotFoundError(self._folder)
        if not self._folder.is_dir():
            raise NotADirectoryError(self._folder)
        files: list[Path] = []
        skipped: list[tuple[str, str]] = []
        for path in sorted(self._folder.iterdir(), key=lambda entry: entry.name):
            reason = _skip_reason(path)
            if reason is not None:
                skipped.append((path.name, reason))
            elif path.is_file():
                files.append(path)
        self._skipped = tuple(skipped)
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
