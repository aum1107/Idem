"""Executable matcher contract tests (Phase 3 Step 3b, G1-G4).

Synthetic seeded vectors only; no images.
"""

from __future__ import annotations

import numpy as np
import pytest
from contract_helpers import assert_matcher_contract, make_gallery
from reference_matcher import ReferenceMatcher


class UnclampedReferenceMatcher(ReferenceMatcher):
    """Reference matcher variant that skips the [-1, 1] clamp."""

    def __init__(self) -> None:
        super().__init__(clamp=False)


def test_reference_matcher_passes_executable_contract() -> None:
    assert_matcher_contract(ReferenceMatcher(), make_gallery)


def test_unclamped_matcher_fails_executable_contract() -> None:
    # Vector index 2 from the seeded 5000-vector sequence has a float64
    # self-cosine of 1.0000000000000002 without the clamp.
    with pytest.raises(AssertionError):
        assert_matcher_contract(UnclampedReferenceMatcher(), make_gallery)


def test_unclamped_matcher_reports_out_of_range_self_similarity() -> None:
    rng = np.random.default_rng(20261217)
    vectors = [rng.standard_normal(512).astype(np.float64) for _ in range(3)]
    assert float(np.dot(vectors[2], vectors[2]) / (np.linalg.norm(vectors[2]) ** 2)) > 1.0
