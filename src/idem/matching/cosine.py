"""Float64 cosine matcher (Phase 3 Step 4).

Returns ranked candidates only. Clamps cosine similarity to [-1, 1] with
``np.clip``; never rescales and never decides an outcome (D-14).
"""

from __future__ import annotations

import math

import numpy as np

from idem.common.decision import Candidate
from idem.embedding.interfaces import Embedding
from idem.gallery.interfaces import Gallery
from idem.matching.interfaces import Matcher


class CosineMatcher:
    """1:N cosine matcher for reid-purpose galleries."""

    def match(self, query: Embedding, gallery: Gallery) -> list[Candidate]:
        if not isinstance(query, Embedding):
            raise TypeError("query must be an Embedding")
        if not isinstance(gallery, Gallery):
            raise TypeError("gallery must implement the Gallery contract")
        if gallery.purpose != "reid":
            raise ValueError('1:N matching requires gallery.purpose == "reid"')
        query_vector = np.asarray(query.vector, dtype=np.float64)
        query_norm = float(np.linalg.norm(query_vector))
        if not math.isfinite(query_norm) or query_norm == 0.0:
            raise ValueError("query embedding must have a finite non-zero norm")
        candidates: list[Candidate] = []
        for template in gallery.list_templates():
            template_embedding = template.embedding
            if template_embedding.model_version != query.model_version:
                raise ValueError("gallery template model_version differs from query model_version")
            template_vector = np.asarray(template_embedding.vector, dtype=np.float64)
            if template_vector.shape != query_vector.shape:
                raise ValueError("gallery template dimension differs from query dimension")
            denominator = float(query_norm * np.linalg.norm(template_vector))
            if not math.isfinite(denominator) or denominator == 0.0:
                raise ValueError("gallery template must have a finite non-zero norm")
            similarity = float(np.dot(query_vector, template_vector) / denominator)
            if not math.isfinite(similarity):
                raise ValueError("non-finite cosine similarity")
            clamped = float(np.clip(similarity, -1.0, 1.0))
            candidates.append((template.identity_id, clamped))
        candidates.sort(key=lambda candidate: (-candidate[1], candidate[0]))
        return candidates


__all__ = ["CosineMatcher", "Matcher"]
