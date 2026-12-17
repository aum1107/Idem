"""Deterministic SHA-256 stub embedder (Phase 3 Step 4).

Never decodes images. Hashes the face-crop bytes, seeds a float64 RNG and
returns a unit-norm ``Embedding`` with a ``stub-`` model version.
"""

from __future__ import annotations

import hashlib

import numpy as np

from idem.embedding.interfaces import Embedding

STUB_MODEL_VERSION = "stub-0.0.0"
DEFAULT_DIMENSION = 512


class StubEmbedder:
    """Deterministic unit-vector stub embedder (not evidence)."""

    def __init__(self, *, dimension: int = DEFAULT_DIMENSION) -> None:
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
            raise ValueError("dimension must be a positive integer")
        self._dimension = dimension
        self.model_version = STUB_MODEL_VERSION

    def embed(self, face_crop: bytes) -> Embedding:
        if not isinstance(face_crop, bytes):
            raise TypeError("face_crop must be bytes")
        if not face_crop:
            raise ValueError("face_crop must not be empty")
        digest = hashlib.sha256(face_crop).digest()
        seed = int.from_bytes(digest[:8], "big")
        rng = np.random.default_rng(seed)
        vector = rng.standard_normal(self._dimension).astype(np.float64)
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm == 0.0:
            raise ValueError("stub embedder produced an invalid vector norm")
        vector = vector / norm
        return Embedding(vector=vector, model_version=self.model_version)


__all__ = ["DEFAULT_DIMENSION", "STUB_MODEL_VERSION", "StubEmbedder"]
