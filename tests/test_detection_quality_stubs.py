"""Stub detector and quality gate tests (Phase 3 Step 4). Synthetic bytes only."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta

import pytest

from idem.detection_quality.interfaces import (
    Detection,
    Detector,
    QualityAssessment,
    QualityGate,
)
from idem.detection_quality.stubs import StubDetector, StubQualityGate
from idem.ingestion.interfaces import SourceItem

TIMESTAMP = datetime(2026, 12, 17, 10, 0, tzinfo=UTC)


def make_item(payload: bytes = b"this is not an image file", observation_id: str = "obs-0001"):
    return SourceItem(
        source_id="file-source-01",
        source_type="file",
        observation_id=observation_id,
        timestamp=TIMESTAMP,
        ingested_at=TIMESTAMP + timedelta(seconds=1),
        frame_ref="synthetic://frame/0001",
        payload=payload,
    )


def test_stub_detector_is_deterministic_versioned_and_does_not_decode() -> None:
    detector = StubDetector()
    assert isinstance(detector, Detector)
    item = make_item(b"plain text, not a JPEG or PNG")
    first = detector.detect(item)
    second = detector.detect(item)

    assert first == second
    assert isinstance(first, Detection)
    assert first.observation_id == item.observation_id
    assert first.found is True
    assert first.detector_version.startswith("stub-")
    assert first.detector_version == "stub-0.0.0"
    assert first.crop == item.payload
    assert first.crop_ref == item.frame_ref
    assert first.bbox is not None
    assert first.bbox.x >= 0 and first.bbox.y >= 0
    assert first.bbox.width > 0 and first.bbox.height > 0


def test_stub_detector_rejects_wrong_input_type() -> None:
    with pytest.raises(TypeError):
        StubDetector().detect("not-an-item")  # type: ignore[arg-type]


def test_stub_detector_derives_bbox_from_sha256_of_payload() -> None:
    item = make_item(b"synthetic-payload-for-bbox")
    detection = StubDetector().detect(item)
    digest = hashlib.sha256(item.payload).digest()
    expected_x = float(digest[0]) / 255.0 * 100.0
    expected_y = float(digest[1]) / 255.0 * 100.0
    expected_width = 10.0 + float(digest[2]) / 255.0 * 50.0
    expected_height = 10.0 + float(digest[3]) / 255.0 * 50.0
    assert detection.bbox is not None
    assert detection.bbox.x == expected_x
    assert detection.bbox.y == expected_y
    assert detection.bbox.width == expected_width
    assert detection.bbox.height == expected_height


def test_stub_quality_gate_found_false_returns_insufficient() -> None:
    item = make_item()
    detection = StubDetector().detect(item)
    no_face = Detection(
        observation_id=item.observation_id,
        found=False,
        bbox=None,
        crop_ref=None,
        crop=None,
        detector_version=detection.detector_version,
    )
    gate = StubQualityGate()
    assert isinstance(gate, QualityGate)
    assessment = gate.assess(item, no_face)
    assert isinstance(assessment, QualityAssessment)
    assert assessment.observation_id == item.observation_id
    assert assessment.quality.state == "insufficient"
    assert assessment.quality.score == 0.0
    assert assessment.quality_gate_version.startswith("stub-")
    assert assessment.quality_gate_version == "stub-0.0.0"


def test_stub_quality_gate_carries_observation_id_and_is_deterministic() -> None:
    item = make_item(b"synthetic-quality-payload")
    gate = StubQualityGate()
    detection = StubDetector().detect(item)
    first = gate.assess(item, detection)
    second = gate.assess(item, detection)
    assert first == second
    assert first.observation_id == item.observation_id
    assert 0.0 <= first.quality.score <= 1.0
    assert first.quality_gate_version.startswith("stub-")
    assert first.evidence_conflict is False


def test_stub_quality_gate_rejects_mismatched_observation_id_and_wrong_types() -> None:
    item = make_item()
    detection = StubDetector().detect(item)
    other_item = make_item(observation_id="obs-9999")
    with pytest.raises(ValueError):
        StubQualityGate().assess(other_item, detection)
    with pytest.raises(TypeError):
        StubQualityGate().assess("not-an-item", detection)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        StubQualityGate().assess(item, "not-a-detection")  # type: ignore[arg-type]


def test_stub_quality_gate_covers_usable_low_quality_and_insufficient() -> None:
    gate = StubQualityGate()
    detector = StubDetector()
    states: set[str] = set()
    for index in range(300):
        item = make_item(f"synthetic-payload-{index:04d}".encode())
        assessment = gate.assess(item, detector.detect(item))
        assert assessment.observation_id == item.observation_id
        assert 0.0 <= assessment.quality.score <= 1.0
        assert assessment == gate.assess(item, detector.detect(item))
        states.add(assessment.quality.state)
    assert states == {"usable", "low_quality", "insufficient"}
