"""Executable matcher contract checks (Phase 3 Step 3b, G4).

Test-only helpers. Synthetic vectors and IDs only; no images or real data.
A matcher implementation passes when ``assert_matcher_contract`` returns
without an ``AssertionError``. The Step 4 stub matcher must pass the same
helper.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np

from idem.embedding.interfaces import Embedding
from idem.gallery.interfaces import Gallery, Template
from idem.matching.interfaces import Matcher

GalleryPurpose = Literal["reid", "hostel"]
GalleryFactory = Callable[..., Gallery]

CONTRACT_MODEL_VERSION = "stub-0.0.0"
SELF_SIMILARITY_SAMPLES = 5000
SELF_SIMILARITY_DIMENSIONS = 512
SELF_SIMILARITY_SEED = 20261217


class ContractGallery:
    """Minimal in-memory gallery fake for the executable matcher contract."""

    def __init__(self, purpose: GalleryPurpose = "reid") -> None:
        self._purpose: GalleryPurpose = purpose
        self._templates: dict[str, Template] = {}

    @property
    def purpose(self) -> GalleryPurpose:
        return self._purpose

    def enroll(self, template: Template) -> None:
        if not isinstance(template, Template):
            raise TypeError("template must be a Template")
        if not isinstance(template.identity_id, str) or not template.identity_id.strip():
            raise ValueError("identity_id must be a non-empty string")
        if template.identity_id in self._templates:
            raise ValueError(f"duplicate identity_id: {template.identity_id}")
        self._templates[template.identity_id] = template

    def delete(self, identity_id: str) -> None:
        if identity_id not in self._templates:
            raise KeyError(identity_id)
        del self._templates[identity_id]

    def list_templates(self) -> tuple[Template, ...]:
        return tuple(self._templates[key] for key in sorted(self._templates))

    def __len__(self) -> int:
        return len(self._templates)


def make_gallery(
    templates: Sequence[Template] = (),
    *,
    purpose: GalleryPurpose = "reid",
) -> Gallery:
    """Build a fresh gallery for one contract check.

    Matcher contract callers pass a factory with this signature:
    ``make_gallery(templates, purpose=...) -> Gallery``.
    """
    gallery = ContractGallery(purpose=purpose)
    for template in templates:
        gallery.enroll(template)
    return gallery


def _vector(seed: int, dimensions: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal(dimensions).astype(np.float64)


def _embedding(seed: int, *, version: str = CONTRACT_MODEL_VERSION) -> Embedding:
    return Embedding(vector=_vector(seed), model_version=version)


def _expect_value_error(call: Callable[[], object], context: str) -> None:
    try:
        call()
    except ValueError:
        return
    raise AssertionError(f"matcher contract: expected ValueError for {context}")


def _check_candidate_shape_and_range(candidates: object, context: str) -> list[tuple[str, float]]:
    assert isinstance(candidates, list), f"{context}: output must be a list"
    checked: list[tuple[str, float]] = []
    for item in candidates:
        assert isinstance(item, tuple) and len(item) == 2, (
            f"{context}: each candidate must be a (identity_id, score) tuple"
        )
        identity_id, score = item
        assert isinstance(identity_id, str) and identity_id.strip(), (
            f"{context}: identity_id must be a non-empty string"
        )
        assert type(score) is float, f"{context}: score must be a Python float"
        assert math.isfinite(score), f"{context}: score must be finite"
        assert -1.0 <= score <= 1.0, f"{context}: score {score!r} outside [-1, 1]"
        checked.append((identity_id, score))
    return checked


def _check_ranking(candidates: list[tuple[str, float]], context: str) -> None:
    for (left_id, left_score), (right_id, right_score) in zip(
        candidates, candidates[1:], strict=False
    ):
        if left_score < right_score:
            raise AssertionError(f"{context}: scores are not descending")
        if left_score == right_score and left_id > right_id:
            raise AssertionError(f"{context}: tied identities are not ascending by ID")


def assert_matcher_contract(matcher: Matcher, make_gallery: GalleryFactory) -> None:
    """Check the 1:N Matcher protocol contract (G1-G4).

    A valid matcher must:
    - return ``list[(str, float)]`` with Python floats;
    - return one score per gallery identity;
    - sort by score descending, identity ID ascending on ties;
    - return ``[]`` for an empty gallery;
    - keep every score in ``[-1, 1]``, including self-similarity over at
      least 5000 seeded random 512-d float64 vectors (cosine in float64,
      clamped with ``np.clip``, never rescaled);
    - raise ``ValueError`` for a model_version mismatch, a dimension mismatch,
      or a gallery whose purpose is not ``"reid"``;
    - not modify the query embedding or the gallery inputs.
    """
    # Empty reid gallery -> no candidates.
    query = _embedding(101)
    empty_result = matcher.match(query, make_gallery())
    assert isinstance(empty_result, list), "empty gallery: output must be a list"
    assert empty_result == [], "empty gallery: output must be []"

    # Mixed gallery: self-similarity, an exact tie, and another identity.
    query_vector = _vector(202)
    tie_vector = _vector(303)
    other_vector = _vector(404)
    version = CONTRACT_MODEL_VERSION
    query = Embedding(vector=query_vector.copy(), model_version=version)
    templates = [
        Template("anon-id-g", Embedding(vector=other_vector, model_version=version)),
        Template(
            "anon-id-tie-b",
            Embedding(vector=tie_vector.copy(), model_version=version),
        ),
        Template(
            "anon-id-tie-a",
            Embedding(vector=tie_vector.copy(), model_version=version),
        ),
        Template(
            "anon-id-self",
            Embedding(vector=query_vector.copy(), model_version=version),
        ),
    ]
    gallery = make_gallery(templates)
    query_before = query.vector.copy()
    query_writeable_before = query.vector.flags.writeable
    templates_before = gallery.list_templates()
    length_before = len(gallery)

    candidates = _check_candidate_shape_and_range(matcher.match(query, gallery), "mixed gallery")
    expected_ids = {template.identity_id for template in templates}
    returned_ids = [identity_id for identity_id, _ in candidates]
    assert len(returned_ids) == len(set(returned_ids)), (
        "mixed gallery: duplicate identity_id in output"
    )
    assert set(returned_ids) == expected_ids, "mixed gallery: identity set mismatch"
    _check_ranking(candidates, "mixed gallery")

    scores_by_id = dict(candidates)
    assert scores_by_id["anon-id-tie-a"] == scores_by_id["anon-id-tie-b"], (
        "tie check: identical templates must get identical scores"
    )
    tie_ids = [
        identity_id for identity_id, _ in candidates if identity_id.startswith("anon-id-tie-")
    ]
    assert tie_ids == ["anon-id-tie-a", "anon-id-tie-b"], (
        "tie check: tied identities must be ordered by ascending ID"
    )
    assert scores_by_id["anon-id-self"] >= 1.0 - 1e-12, "self-similarity must be close to 1"

    # Inputs must not be modified.
    assert np.array_equal(query.vector, query_before), "query vector was modified"
    assert query.vector.flags.writeable == query_writeable_before, (
        "query vector flags were modified"
    )
    assert gallery.list_templates() == templates_before, "gallery templates were modified"
    assert len(gallery) == length_before, "gallery length was modified"

    # Model version mismatch, including a mismatch on a later template.
    query = _embedding(505)
    mismatched = Embedding(vector=_vector(606), model_version="stub-0.0.1")
    _expect_value_error(
        lambda: matcher.match(query, make_gallery([Template("anon-id-x", mismatched)])),
        "model_version mismatch",
    )
    mixed_versions = make_gallery(
        [
            Template("anon-id-good", _embedding(707)),
            Template("anon-id-bad", mismatched),
        ]
    )
    _expect_value_error(
        lambda: matcher.match(query, mixed_versions),
        "model_version mismatch on one gallery template",
    )

    # Dimension mismatch.
    wrong_dimension = Embedding(
        vector=np.array([0.1, 0.2, 0.3], dtype=np.float64),
        model_version=CONTRACT_MODEL_VERSION,
    )
    _expect_value_error(
        lambda: matcher.match(query, make_gallery([Template("anon-id-dim", wrong_dimension)])),
        "dimension mismatch",
    )

    # Hostel-purpose gallery is not valid for the 1:N Re-ID matcher.
    _expect_value_error(
        lambda: matcher.match(query, make_gallery(purpose="hostel")),
        "empty hostel-purpose gallery",
    )
    _expect_value_error(
        lambda: matcher.match(
            query,
            make_gallery([Template("anon-id-hostel", _embedding(808))], purpose="hostel"),
        ),
        "hostel-purpose gallery",
    )

    # Self-similarity over at least 5000 seeded random 512-d float64 vectors.
    rng = np.random.default_rng(SELF_SIMILARITY_SEED)
    for index in range(SELF_SIMILARITY_SAMPLES):
        vector = rng.standard_normal(SELF_SIMILARITY_DIMENSIONS).astype(np.float64)
        embedding = Embedding(vector=vector, model_version=CONTRACT_MODEL_VERSION)
        identity_id = f"self-{index:04d}"
        one_gallery = make_gallery([Template(identity_id, embedding)])
        result = _check_candidate_shape_and_range(
            matcher.match(embedding, one_gallery), f"self-similarity vector {index}"
        )
        assert len(result) == 1 and result[0][0] == identity_id, (
            f"self-similarity vector {index}: wrong candidate"
        )
        assert result[0][1] >= 1.0 - 1e-12, (
            f"self-similarity vector {index}: score {result[0][1]!r} is not near 1"
        )
