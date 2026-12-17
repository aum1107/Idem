"""Embedder contract for the embedding package (Phase 3 Step 3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True, eq=False)
class Embedding:
    """Versioned face embedding.

    ``vector`` must be a non-empty 1-D finite float64 numpy array with
    non-zero norm. ``model_version`` must be a non-empty string; stub
    implementations use a ``stub-`` prefix (D-08). The stored vector is a
    read-only copy: the caller's array and its flags are not changed.
    """

    vector: np.ndarray
    model_version: str

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Embedding):
            return NotImplemented
        return self.model_version == other.model_version and np.array_equal(
            self.vector, other.vector
        )

    def __post_init__(self) -> None:
        if not isinstance(self.vector, np.ndarray) or self.vector.dtype != np.float64:
            raise ValueError("embedding vector must be a float64 numpy array")
        if self.vector.ndim != 1 or self.vector.size == 0:
            raise ValueError("embedding vector must be a non-empty 1-D array")
        if not np.all(np.isfinite(self.vector)):
            raise ValueError("embedding vector must contain only finite values")
        if float(np.linalg.norm(self.vector)) == 0.0:
            raise ValueError("embedding vector must have a non-zero norm")
        if not isinstance(self.model_version, str) or not self.model_version.strip():
            raise ValueError("model_version must be a non-empty string")
        copied = np.array(self.vector, copy=True)
        copied.setflags(write=False)
        object.__setattr__(self, "vector", copied)


@runtime_checkable
class Embedder(Protocol):
    """Contract for a face embedder.

    Inputs:
        One face crop as raw bytes (as produced by the detector).

    Outputs:
        One ``Embedding`` carrying the float64 vector and the exact
        ``model_version`` that produced it. The same input and seed must give
        the same version and a deterministic vector for a given implementation.

    Errors:
        ``TypeError`` for non-bytes input; ``ValueError`` for an empty crop or
        for a vector that violates the ``Embedding`` rules.

    Must not do:
        Must not return an unversioned vector, an identity ID, a score or a
        decision. Must not access a gallery, apply threshold or margin, or
        write audit records. Stub implementations use a ``stub-`` version
        prefix (D-08) and their outputs are not evidence.
    """

    def embed(self, face_crop: bytes) -> Embedding:
        """Return a versioned embedding for one face crop; see the class contract."""
        ...
