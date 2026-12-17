"""Source adapter contract for the ingestion package (Phase 3 Step 3)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol, runtime_checkable

SourceType = Literal["camera", "drone", "file", "unknown"]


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


@runtime_checkable
class SourceAdapter(Protocol):
    """Contract for a source adapter (file/folder now; camera/drone later).

    Inputs:
        No arguments to ``iter_items``; the adapter is configured when it is
        constructed (source id, source type, and optional clock offset).

    Outputs:
        An iterator of ``SourceItem`` values in source order. Each item has a
        non-empty ``source_id`` and ``observation_id``, ``source_type``,
        timezone-aware ``timestamp`` and ``ingested_at``, an optional
        ``frame_ref``, raw ``payload`` bytes, and ``source_clock_offset_s``
        (default 0.0).

    Errors:
        ``FileNotFoundError`` / ``OSError`` when a configured path cannot be
        read; ``ValueError`` for invalid adapter configuration (for example an
        empty ``source_id`` or a non-finite clock offset).

    Must not do:
        Must not decode images or video, detect faces, compute quality or
        embeddings, match identities, apply the decision policy, or write
        audit records. Must not use the system clock as ``timestamp``. Must
        not change source metadata after an item is produced.
    """

    def iter_items(self) -> Iterator[SourceItem]:
        """Yield the next raw source item; see the class contract."""
        ...
