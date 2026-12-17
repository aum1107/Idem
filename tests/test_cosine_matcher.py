"""Cosine matcher tests (Phase 3 Step 4). Synthetic vectors only."""

from __future__ import annotations

import numpy as np
import pytest
from contract_helpers import assert_matcher_contract, make_gallery

from idem.embedding.interfaces import Embedding
from idem.embedding.stub import StubEmbedder
from idem.gallery.in_memory import InMemoryGallery
from idem.gallery.interfaces import Template
from idem.matching.cosine import CosineMatcher
from idem.matching.interfaces import Matcher


def test_cosine_matcher_passes_executable_contract() -> None:
    assert_matcher_contract(CosineMatcher(), make_gallery)


def test_cosine_matcher_ranks_in_memory_gallery_and_does_not_decide() -> None:
    matcher = CosineMatcher()
    assert isinstance(matcher, Matcher)
    embedder = StubEmbedder()
    gallery = InMemoryGallery(purpose="reid")
    gallery.enroll(Template("anon-id-a", embedder.embed(b"synthetic-face-a")))
    gallery.enroll(Template("anon-id-b", embedder.embed(b"synthetic-face-b")))
    query = embedder.embed(b"synthetic-face-a")
    before = gallery.list_templates()

    candidates = matcher.match(query, gallery)
    assert len(candidates) == 2
    assert candidates[0][0] == "anon-id-a"
    assert candidates[0][1] == pytest.approx(1.0, abs=1e-12)
    assert all(type(score) is float for _, score in candidates)
    assert all(-1.0 <= score <= 1.0 for _, score in candidates)
    assert gallery.list_templates() == before

    assert matcher.match(query, InMemoryGallery()) == []

    bad_dimension_gallery = InMemoryGallery()
    bad_dimension_gallery.enroll(
        Template(
            "anon-id-bad",
            Embedding(np.ones(4, dtype=np.float64), query.model_version),
        )
    )
    with pytest.raises(ValueError):
        matcher.match(query, bad_dimension_gallery)


def test_cosine_matcher_rejects_model_version_mismatch_and_bad_gallery_type() -> None:
    matcher = CosineMatcher()
    query = Embedding(np.array([1.0, 0.0], dtype=np.float64), "stub-0.0.0")
    gallery = InMemoryGallery(purpose="reid")
    gallery.enroll(
        Template(
            "anon-id-x",
            Embedding(np.array([1.0, 0.0], dtype=np.float64), "stub-0.0.1"),
        )
    )
    with pytest.raises(ValueError):
        matcher.match(query, gallery)
    with pytest.raises(TypeError):
        matcher.match("not-an-embedding", gallery)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        matcher.match(query, "not-a-gallery")  # type: ignore[arg-type]
