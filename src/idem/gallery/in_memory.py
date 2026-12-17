"""In-memory gallery implementation (Phase 3 Step 4).

No persistence, no encryption, no disk or network access. Phase 3 supports
only ``purpose="reid"``; the hostel gallery remains docs-only (D-04).
"""

from __future__ import annotations

from idem.embedding.interfaces import Embedding
from idem.gallery.interfaces import GalleryPurpose, Template


class InMemoryGallery:
    """Path-local in-memory template gallery for 1:N Re-ID."""

    def __init__(self, purpose: GalleryPurpose = "reid") -> None:
        if purpose != "reid":
            raise ValueError(
                'Phase 3 in-memory gallery supports only purpose "reid"; '
                "the hostel gallery is docs-only"
            )
        self._purpose: GalleryPurpose = purpose
        self._templates: dict[str, Template] = {}

    @property
    def purpose(self) -> GalleryPurpose:
        return self._purpose

    def enroll(self, template: Template) -> None:
        if not isinstance(template, Template):
            raise TypeError("template must be a Template")
        if not isinstance(template.identity_id, str) or not template.identity_id.strip():
            raise ValueError("identity_id must be a non-empty string")
        if not isinstance(template.embedding, Embedding):
            raise TypeError("template.embedding must be an Embedding")
        if template.identity_id in self._templates:
            raise ValueError(f"duplicate identity_id: {template.identity_id}")
        self._templates[template.identity_id] = template

    def delete(self, identity_id: str) -> None:
        if not isinstance(identity_id, str):
            raise TypeError("identity_id must be a string")
        if identity_id not in self._templates:
            raise KeyError(identity_id)
        del self._templates[identity_id]

    def list_templates(self) -> tuple[Template, ...]:
        return tuple(self._templates[key] for key in sorted(self._templates))

    def __len__(self) -> int:
        return len(self._templates)


__all__ = ["InMemoryGallery"]
