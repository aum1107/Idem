"""Stub embedder tests (Phase 3 Step 4). Synthetic bytes only."""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest

from idem.embedding.interfaces import Embedder, Embedding
from idem.embedding.stub import StubEmbedder

GOLDEN_PAYLOAD = b"synthetic golden payload 0001"
GOLDEN_HEAD = [
    -0.020603127968656407,
    0.01349816766229625,
    0.016266028802336855,
    -0.053349752209872134,
    -0.001800743772946282,
]
GOLDEN_VECTOR_SHA256 = "4cf90841b6cc3613392a74676fe32fa56b005e0c8bf0a5ec8634258cd904e60e"
GOLDEN_MESSAGE = "numpy random stream changed; stub vectors are no longer reproducible"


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


def test_stub_embedder_same_length_payloads_differ_and_pairwise_cosine_below_half() -> None:
    embedder = StubEmbedder()
    payloads = [f"synthetic-payload-{index:03d}".encode() for index in range(50)]
    assert len({len(payload) for payload in payloads}) == 1
    vectors = [embedder.embed(payload).vector for payload in payloads]
    assert not np.array_equal(vectors[0], vectors[1])
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            cosine = float(np.dot(vectors[i], vectors[j]))
            assert cosine < 0.5, (i, j, cosine)


def test_stub_embedder_golden_vector_is_pinned() -> None:
    vector = StubEmbedder().embed(GOLDEN_PAYLOAD).vector
    assert vector[:5].tolist() == GOLDEN_HEAD, GOLDEN_MESSAGE
    digest = hashlib.sha256(vector.tobytes()).hexdigest()
    assert digest == GOLDEN_VECTOR_SHA256, GOLDEN_MESSAGE
