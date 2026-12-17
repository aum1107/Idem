"""Detector and quality gate contracts for the detection_quality package."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from idem.common.observation import FaceBBox, Quality
from idem.ingestion.interfaces import SourceItem


@dataclass(frozen=True)
class Detection:
    """Face detection result for one source item.

    When ``found`` is False, ``bbox``, ``crop_ref`` and ``crop`` must be None.
    ``detector_version`` must be non-empty; stub implementations use a
    ``stub-`` prefix (D-08).
    """

    found: bool
    bbox: FaceBBox | None
    crop_ref: str | None
    crop: bytes | None
    detector_version: str


@dataclass(frozen=True)
class QualityAssessment:
    """Quality gate output for one detection.

    ``quality.state`` is one of ``usable``, ``low_quality`` or
    ``insufficient``. ``evidence_conflict`` covers conflicts inside this
    observation's own evidence only (doc 07 R-5). Stub implementations use a
    ``stub-`` version prefix (D-08).
    """

    quality: Quality
    evidence_conflict: bool = False
    quality_gate_version: str = ""


@runtime_checkable
class Detector(Protocol):
    """Contract for a face detector.

    Inputs:
        One ``SourceItem`` from a source adapter.

    Outputs:
        One ``Detection``. If no face is found, ``found`` is False and the box,
        reference and crop fields are None. Otherwise a face box and crop are
        returned with a non-empty version.

    Errors:
        ``TypeError`` for a non-``SourceItem`` input; ``ValueError`` for an
        empty payload or invalid detector state.

    Must not do:
        Must not compute quality state, embed, match, decide an outcome, or
        keep mutable state across observations. Must not return or modify an
        identity outcome. Stub implementations must not decode images and must
        use a ``stub-`` version prefix (D-08).
    """

    def detect(self, item: SourceItem) -> Detection:
        """Detect a face in one source item; see the class contract."""
        ...


@runtime_checkable
class QualityGate(Protocol):
    """Contract for the quality gate.

    Inputs:
        The ``SourceItem`` and the ``Detection`` produced for that same item.

    Outputs:
        One ``QualityAssessment`` with ``quality.state`` in ``usable`` /
        ``low_quality`` / ``insufficient``, a finite score in [0, 1], an
        optional evidence-conflict flag for this observation only, and a
        non-empty gate version.

    Errors:
        ``TypeError`` for wrong input types; ``ValueError`` for mismatched or
        empty inputs or a non-finite quality score.

    Must not do:
        Must not embed, match, apply threshold or margin, or decide an outcome.
        Must not inspect other observations or raise a review flag from a
        cross-observation signal (D-09). Stub implementations must not decode
        images and must use a ``stub-`` version prefix (D-08).
    """

    def assess(self, item: SourceItem, detection: Detection) -> QualityAssessment:
        """Assess quality of one detection; see the class contract."""
        ...
