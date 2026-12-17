"""In-memory gallery tests (Phase 3 Step 4). Synthetic IDs and vectors only."""

from __future__ import annotations

import pytest

from idem.embedding.stub import StubEmbedder
from idem.gallery.in_memory import InMemoryGallery
from idem.gallery.interfaces import Gallery, Template


def make_template(identity_id: str, payload: bytes) -> Template:
    return Template(
        identity_id=identity_id,
        embedding=StubEmbedder().embed(payload),
    )


def test_in_memory_gallery_enroll_list_delete_and_purpose() -> None:
    gallery = InMemoryGallery()
    assert isinstance(gallery, Gallery)
    assert gallery.purpose == "reid"
    assert len(gallery) == 0
    assert gallery.list_templates() == ()

    template_b = make_template("anon-id-b", b"synthetic-b")
    template_a = make_template("anon-id-a", b"synthetic-a")
    gallery.enroll(template_b)
    gallery.enroll(template_a)
    assert len(gallery) == 2
    assert gallery.list_templates() == (template_a, template_b)

    with pytest.raises(ValueError):
        gallery.enroll(make_template("anon-id-a", b"synthetic-again"))
    with pytest.raises(ValueError):
        gallery.enroll(make_template("   ", b"synthetic-blank"))
    with pytest.raises(TypeError):
        gallery.enroll("not-a-template")  # type: ignore[arg-type]

    gallery.delete("anon-id-a")
    assert gallery.list_templates() == (template_b,)
    with pytest.raises(KeyError):
        gallery.delete("unknown-id")

    other = InMemoryGallery(purpose="reid")
    assert len(other) == 0
    assert gallery.list_templates() == (template_b,)


def test_in_memory_gallery_purpose_is_validated_and_read_only() -> None:
    with pytest.raises(ValueError):
        InMemoryGallery(purpose="hostel")
    with pytest.raises(ValueError):
        InMemoryGallery(purpose="other")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        InMemoryGallery(purpose=123)  # type: ignore[arg-type]

    gallery = InMemoryGallery(purpose="reid")
    with pytest.raises(AttributeError):
        gallery.purpose = "reid"  # type: ignore[misc]
