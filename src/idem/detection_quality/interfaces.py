"""Detector and quality gate contracts for the detection_quality package."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from idem.common.observation import FaceBBox, Quality
from idem.ingestion.interfaces import SourceItem


@dataclass(frozen=True)
class Detection:
    """Face detection result for one source item.

    ``observation_id`` must match the item and be non-empty. When ``found`` is
    False, ``bbox``, ``crop_ref`` and ``crop`` must all be None. When ``found``
    is True, ``bbox`` and a non-empty ``crop`` are required. ``detector_version``
    must be non-empty; stub implementations use a ``stub-`` prefix (D-08).
    """

    observation_id: str
    found: bool
    bbox: FaceBBox | None
    crop_ref: str | None
    crop: bytes | None
    detector_version: str

    def __post_init__(self) -> None:
        if not isinstance(self.observation_id, str) or not self.observation_id.strip():
            raise ValueError("observation_id must be a non-empty string")
        if not isinstance(self.detector_version, str) or not self.detector_version.strip():
            raise ValueError("detector_version must be a non-empty string")
        if not isinstance(self.found, bool):
            raise ValueError("found must be a bool")
        if self.found:
            if not isinstance(self.bbox, FaceBBox):
                raise ValueError("found=True requires a FaceBBox")
            if not isinstance(self.crop, bytes) or not self.crop:
                raise ValueError("found=True requires non-empty crop bytes")
        elif self.bbox is not None or self.crop_ref is not None or self.crop is not None:
            raise ValueError("found=False requires bbox, crop_ref and crop to be None")


@dataclass(frozen=True)
class QualityAssessment:
    """Quality gate output for one detection.

    ``observation_id`` must match the detection and be non-empty.
    ``quality.state`` is one of ``usable``, ``low_quality`` or
    ``insufficient``. When ``detection.found`` is False the gate must return
    state ``insufficient``. ``evidence_conflict`` covers conflicts inside this
    observation's own evidence only (doc 07 R-5). ``quality_gate_version`` is
    required and must be non-empty; stub implementations use a ``stub-``
    version prefix (D-08).
    """

    observation_id: str
    quality: Quality
    quality_gate_version: str
    evidence_conflict: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.observation_id, str) or not self.observation_id.strip():
            raise ValueError("observation_id must be a non-empty string")
        if not isinstance(self.quality_gate_version, str) or not self.quality_gate_version.strip():
            raise ValueError("quality_gate_version must be a non-empty string")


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
        One ``QualityAssessment`` with the same ``observation_id`` as the item,
        ``quality.state`` in ``usable`` / ``low_quality`` / ``insufficient``,
        a finite score in [0, 1], an optional evidence-conflict flag for this
        observation only, and a non-empty gate version. When
        ``detection.found`` is False the gate must return state
        ``insufficient``.

    Errors:
        ``TypeError`` for wrong input types; ``ValueError`` when
        ``detection.observation_id`` differs from ``item.observation_id``, for
        other mismatched or empty inputs, or for a non-finite quality score.

    Must not do:
        Must not embed, match, apply threshold or margin, or decide an outcome.
        Must not inspect other observations or raise a review flag from a
        cross-observation signal (D-09). Stub implementations must not decode
        images and must use a ``stub-`` version prefix (D-08).
    """

    def assess(self, item: SourceItem, detection: Detection) -> QualityAssessment:
        """Assess quality of one detection; see the class contract."""
        ...
