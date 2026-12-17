"""Stub embedder tests (Phase 3 Step 4). Synthetic bytes only."""

from __future__ import annotations

import math

import numpy as np
import pytest

from idem.embedding.interfaces import Embedder, Embedding
from idem.embedding.stub import StubEmbedder


def test_stub_embedder_is_deterministic_float64_unit_vector_and_versioned() -> None:
    embedder = StubEmbedder()
    assert isinstance(embedder, Embedder)
    payload = b"plain synthetic bytes, not an image"
    first = embedder.embed(payload)
    second = embedder.embed(payload)
    other = embedder.embed(b"different synthetic bytes")

    assert isinstance(first, Embedding)
    assert first == second
    assert np.array_equal(first.vector, second.vector)
    assert not np.array_equal(first.vector, other.vector)
    assert first.vector.dtype == np.float64
    assert first.vector.shape == (512,)
    assert np.all(np.isfinite(first.vector))
    assert math.isclose(float(np.linalg.norm(first.vector)), 1.0, rel_tol=1e-12)
    assert first.model_version.startswith("stub-")
    assert first.model_version == "stub-0.0.0"
    assert first.vector.flags.writeable is False


def test_stub_embedder_rejects_wrong_input_types_and_empty_crop() -> None:
    with pytest.raises(TypeError):
        StubEmbedder().embed("not-bytes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        StubEmbedder().embed(b"")


def test_stub_embedder_custom_dimension_is_validated() -> None:
    embedding = StubEmbedder(dimension=8).embed(b"synthetic")
    assert embedding.vector.shape == (8,)
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            StubEmbedder(dimension=bad)  # type: ignore[arg-type]
