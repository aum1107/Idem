"""Deterministic SHA-256 stub detector and quality gate (Phase 3 Step 4).

These stubs never decode images or video. They hash the payload bytes and
derive placeholder metadata from the digest. Their versions start with
``stub-`` and their outputs are not evidence.
"""

from __future__ import annotations

import hashlib
from typing import Literal

from idem.common.observation import FaceBBox, Quality
from idem.detection_quality.interfaces import Detection, QualityAssessment
from idem.ingestion.interfaces import SourceItem

STUB_VERSION = "stub-0.0.0"

# Placeholder quality band cut-offs for the stub ONLY. These are NOT decision
# thresholds and are NOT part of the decision policy; they only spread stub
# quality states across synthetic payloads.
USABLE_BAND_MIN = 0.65
LOW_QUALITY_BAND_MIN = 0.30


def _bbox_from_digest(digest: bytes) -> FaceBBox:
    return FaceBBox(
        x=float(digest[0]) / 255.0 * 100.0,
        y=float(digest[1]) / 255.0 * 100.0,
        width=10.0 + float(digest[2]) / 255.0 * 50.0,
        height=10.0 + float(digest[3]) / 255.0 * 50.0,
    )


def _score_from_digest(digest: bytes) -> float:
    return int.from_bytes(digest[:8], "big") / float(2**64 - 1)


class StubDetector:
    """Deterministic stub detector: always returns one face from SHA-256."""

    version = STUB_VERSION

    def detect(self, item: SourceItem) -> Detection:
        if not isinstance(item, SourceItem):
            raise TypeError("item must be a SourceItem")
        if not item.payload:
            raise ValueError("payload must not be empty")
        digest = hashlib.sha256(item.payload).digest()
        return Detection(
            observation_id=item.observation_id,
            found=True,
            bbox=_bbox_from_digest(digest),
            crop_ref=item.frame_ref,
            crop=item.payload,
            detector_version=self.version,
        )


class StubQualityGate:
    """Deterministic stub quality gate: SHA-256 bands, no image decoding."""

    version = STUB_VERSION

    def assess(self, item: SourceItem, detection: Detection) -> QualityAssessment:
        if not isinstance(item, SourceItem) or not isinstance(detection, Detection):
            raise TypeError("item must be a SourceItem and detection must be a Detection")
        if detection.observation_id != item.observation_id:
            raise ValueError("detection observation_id differs from item observation_id")
        if not detection.found:
            return QualityAssessment(
                observation_id=item.observation_id,
                quality=Quality(state="insufficient", score=0.0),
                quality_gate_version=self.version,
                evidence_conflict=False,
            )
        digest = hashlib.sha256(item.payload).digest()
        score = _score_from_digest(digest)
        state: Literal["usable", "low_quality", "insufficient"]
        if score >= USABLE_BAND_MIN:
            state = "usable"
        elif score >= LOW_QUALITY_BAND_MIN:
            state = "low_quality"
        else:
            state = "insufficient"
        return QualityAssessment(
            observation_id=item.observation_id,
            quality=Quality(state=state, score=score),
            quality_gate_version=self.version,
            evidence_conflict=False,
        )


__all__ = [
    "LOW_QUALITY_BAND_MIN",
    "STUB_VERSION",
    "StubDetector",
    "StubQualityGate",
    "USABLE_BAND_MIN",
]
