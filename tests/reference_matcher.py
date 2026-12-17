"""Reference matcher for contract tests only (Phase 3 Step 3b, G4).

Float64 cosine similarity clamped to [-1, 1] with ``np.clip``. Never rescales
and never decides an outcome. Test-only code; no implementation lives here.
"""

from __future__ import annotations

import math

import numpy as np

from idem.embedding.interfaces import Embedding
from idem.gallery.interfaces import Gallery
from idem.matching.interfaces import Candidate


class ReferenceMatcher:
    """Small test-only matcher that satisfies the Matcher contract."""

    def __init__(self, *, clamp: bool = True) -> None:
        self._clamp = clamp

    def match(self, query: Embedding, gallery: Gallery) -> list[Candidate]:
        if not isinstance(query, Embedding):
            raise TypeError("query must be an Embedding")
        if getattr(gallery, "purpose", None) != "reid":
            raise ValueError('1:N matching requires gallery.purpose == "reid"')
        query_vector = np.asarray(query.vector, dtype=np.float64)
        query_norm = float(np.linalg.norm(query_vector))
        candidates: list[Candidate] = []
        for template in gallery.list_templates():
            template_vector = np.asarray(template.embedding.vector, dtype=np.float64)
            if template.embedding.model_version != query.model_version:
                raise ValueError("gallery template model_version differs from query model_version")
            if template_vector.shape != query_vector.shape:
                raise ValueError("gallery template dimension differs from query dimension")
            denominator = float(query_norm * np.linalg.norm(template_vector))
            if denominator == 0.0:
                raise ValueError("zero-norm embedding vector")
            similarity = float(np.dot(query_vector, template_vector) / denominator)
            if not math.isfinite(similarity):
                raise ValueError("non-finite cosine similarity")
            if self._clamp:
                similarity = float(np.clip(similarity, -1.0, 1.0))
            candidates.append((template.identity_id, similarity))
        candidates.sort(key=lambda candidate: (-candidate[1], candidate[0]))
        return candidates
