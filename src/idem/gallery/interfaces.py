"""Gallery contract for the gallery package (Phase 3 Step 3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from idem.embedding.interfaces import Embedding

GalleryPurpose = Literal["reid", "hostel"]


@dataclass(frozen=True)
class Template:
    """One enrolled identity template: an identity ID and its embedding."""

    identity_id: str
    embedding: Embedding


@runtime_checkable
class Gallery(Protocol):
    """Contract for an in-memory-only identity template gallery.

    One template is stored per identity ID; aggregation of multiple samples
    for one identity happens upstream of ``enroll``. Each gallery has a
    read-only ``purpose`` attribute: ``"reid"`` for 1:N Re-ID or
    ``"hostel"`` for 1:1 verification. The hostel gallery is docs-only in
    Phase 3 (docs/05). The 1:N matcher accepts only ``purpose == "reid"``.

    Inputs:
        ``enroll`` takes one ``Template``; ``delete`` takes an identity ID.
        No file paths, database handles or network addresses are accepted in
        Phase 3.

    Outputs:
        ``list_templates`` returns a deterministic snapshot (identity ID
        ascending) with exactly one template per identity ID. ``__len__``
        returns the number of enrolled identities.

    Errors:
        ``TypeError`` for wrong input types; ``ValueError`` for an empty or
        blank identity ID or a duplicate enroll; ``KeyError`` when deleting an
        unknown identity ID.

    Must not do:
        Must not persist templates to disk or network in Phase 3, encrypt,
        store raw frames or crops, share state between 1:N Re-ID and 1:1
        hostel stores, compute similarity, apply threshold or margin, or
        produce a decision outcome. Each instance is one path-local store. The
        ``purpose`` attribute must not change after construction.
    """

    @property
    def purpose(self) -> GalleryPurpose:
        """Read-only gallery purpose: ``"reid"`` or ``"hostel"``."""
        ...

    def enroll(self, template: Template) -> None:
        """Add one identity template; see the class contract."""
        ...

    def delete(self, identity_id: str) -> None:
        """Remove one identity template; see the class contract."""
        ...

    def list_templates(self) -> tuple[Template, ...]:
        """Return a deterministic snapshot of all templates; see the class contract."""
        ...

    def __len__(self) -> int:
        """Return the number of enrolled identities."""
        ...
