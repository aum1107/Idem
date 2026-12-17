"""Source adapter contract for the ingestion package (Phase 3 Step 3)."""

from __future__ import annotations

import math
import numbers
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol, runtime_checkable

SourceType = Literal["camera", "drone", "file", "unknown"]
_SOURCE_TYPES = ("camera", "drone", "file", "unknown")
IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9._:-]+$")
IDENTIFIER_MAX_LENGTH = 128


def is_valid_identifier(value: object, *, max_length: int = IDENTIFIER_MAX_LENGTH) -> bool:
    """Return True when ``value`` matches the schema ID pattern and length limit."""
    return (
        isinstance(value, str)
        and 1 <= len(value) <= max_length
        and IDENTIFIER_PATTERN.fullmatch(value) is not None
    )


@dataclass(frozen=True)
class SourceItem:
    """One raw input unit produced by a source adapter.

    ``timestamp`` is capture time on the source clock (timezone-aware).
    ``ingested_at`` is the separate central receive time (D-07). Effective time
    is ``timestamp + source_clock_offset_s``. ``payload`` holds the raw bytes;
    the adapter does not decode them.
    """

    source_id: str
    source_type: SourceType
    observation_id: str
    timestamp: datetime
    ingested_at: datetime
    frame_ref: str | None
    payload: bytes
    source_clock_offset_s: float = 0.0

    def __post_init__(self) -> None:
        if not is_valid_identifier(self.source_id):
            raise ValueError(
                "source_id must match ^[A-Za-z0-9._:-]+$ and be at most 128 characters"
            )
        if not is_valid_identifier(self.observation_id):
            raise ValueError(
                "observation_id must match ^[A-Za-z0-9._:-]+$ and be at most 128 characters"
            )
        if not isinstance(self.source_type, str) or self.source_type not in _SOURCE_TYPES:
            raise ValueError(f"unknown source_type: {self.source_type!r}")
        for name in ("timestamp", "ingested_at"):
            value = getattr(self, name)
            if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
                raise ValueError(f"{name} must be a timezone-aware datetime")
        offset = self.source_clock_offset_s
        if isinstance(offset, bool) or not isinstance(offset, numbers.Real):
            raise ValueError("source_clock_offset_s must be a finite real number")
        try:
            offset_value = float(offset)
        except OverflowError:
            raise ValueError("source_clock_offset_s must be a finite real number") from None
        if not math.isfinite(offset_value):
            raise ValueError("source_clock_offset_s must be a finite real number")
        if not isinstance(self.payload, bytes) or not self.payload:
            raise ValueError("payload must be non-empty bytes")


@runtime_checkable
class SourceAdapter(Protocol):
    """Contract for a source adapter (file/folder now; camera/drone later).

    Inputs:
        No arguments to ``iter_items``; the adapter is configured when it is
        constructed (source id, source type, and optional clock offset).

    Outputs:
        An iterator of ``SourceItem`` values in source order. Each item has a
        ``source_id`` and ``observation_id`` that match the schema ID pattern
        ``^[A-Za-z0-9._:-]+$`` and are at most 128 characters, ``source_type``,
        timezone-aware ``timestamp`` and ``ingested_at``, an optional
        ``frame_ref``, non-empty raw ``payload`` bytes, and a finite
        ``source_clock_offset_s`` (default 0.0). ``SourceItem`` enforces these
        rules itself.

    Errors:
        ``FileNotFoundError`` / ``OSError`` when a configured path cannot be
        read; ``ValueError`` for invalid adapter configuration (for example a
        ``source_id`` that does not match the schema ID pattern or does not
        leave room for the observation suffix, or a non-finite clock offset).

    Must not do:
        Must not decode images or video, detect faces, compute quality or
        embeddings, match identities, apply the decision policy, or write
        audit records. Must not use the system clock as ``timestamp``. Must
        not change source metadata after an item is produced.
    """

    def iter_items(self) -> Iterator[SourceItem]:
        """Yield the next raw source item; see the class contract."""
        ...
