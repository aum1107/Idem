"""Matcher contract for the matching package (Phase 3 Step 3)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from idem.common.decision import Candidate
from idem.embedding.interfaces import Embedding
from idem.gallery.interfaces import Gallery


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
        After computing cosine similarity in float64, the matcher must clamp to
        [-1.0, 1.0] (for example with ``np.clip``). It must never rescale
        scores. Similarity is not a probability.

    Errors:
        ``TypeError`` for wrong input types; ``ValueError`` when any gallery
        template's ``embedding.model_version`` differs from the query's, when
        any template's dimension differs from the query's, when
        ``gallery.purpose`` is not ``"reid"``, or for other invalid input such
        as a non-finite vector. Returns an empty list for an empty reid gallery.

    Must not do:
        Must not aggregate duplicate identity scores (templates are aggregated
        upstream), rescale similarities, apply threshold or margin, call
        ``decide()``, or return a ``DecisionResult`` or any outcome. Must not
        modify the gallery or the query embedding. Similarity only, never a
        decision (D-14).
    """

    def match(self, query: Embedding, gallery: Gallery) -> list[Candidate]:
        """Rank gallery identities by similarity to the query; see the class contract."""
        ...
