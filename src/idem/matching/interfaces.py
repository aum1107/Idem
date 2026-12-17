"""Matcher contract for the matching package (Phase 3 Step 3)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from idem.embedding.interfaces import Embedding
from idem.gallery.interfaces import Gallery

Candidate = tuple[str, float]


@runtime_checkable
class Matcher(Protocol):
    """Contract for the 1:N matcher (cosine similarity per A-06).

    Inputs:
        One query ``Embedding`` and one ``Gallery``.

    Outputs:
        A list of ``Candidate`` pairs ``(identity_id, similarity)`` in
        descending similarity order (identity ID ascending on ties), with
        exactly one score per gallery identity. Every similarity must be a
        Python ``float`` (IEEE 754 binary64) and a finite value in [-1, 1].
        Similarity is not a probability.

    Errors:
        ``TypeError`` for wrong input types; ``ValueError`` for invalid input
        such as incompatible dimensions or a non-finite vector. Returns an
        empty list for an empty gallery.

    Must not do:
        Must not aggregate duplicate identity scores (templates are aggregated
        upstream), apply threshold or margin, call ``decide()``, or return a
        ``DecisionResult`` or any outcome. Must not modify the gallery or the
        query embedding. Similarity only, never a decision (D-14).
    """

    def match(self, query: Embedding, gallery: Gallery) -> list[Candidate]:
        """Rank gallery identities by similarity to the query; see the class contract."""
        ...
