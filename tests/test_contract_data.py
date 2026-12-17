"""Self-enforcing contract data carriers and AuditEvent tests (Step 3b, G5-G6).

Synthetic data only; no images.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError, fields
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pytest

from idem.common.config import load_policy_config
from idem.common.decision import DecisionResult, decide
from idem.common.observation import FaceBBox, Quality
from idem.dashboard_audit.interfaces import AuditEvent
from idem.detection_quality.interfaces import Detection, QualityAssessment
from idem.embedding.interfaces import Embedding
from idem.ingestion.interfaces import SourceItem

TIMESTAMP = datetime(2026, 12, 17, 10, 0, tzinfo=UTC)
INGESTED_AT = TIMESTAMP + timedelta(seconds=1)
BBOX = FaceBBox(x=0.0, y=0.0, width=10.0, height=10.0)


def make_item(**overrides: Any) -> SourceItem:
    values: dict[str, Any] = {
        "source_id": "file-source-01",
        "source_type": "file",
        "observation_id": "obs-0001",
        "timestamp": TIMESTAMP,
        "ingested_at": INGESTED_AT,
        "frame_ref": "synthetic://frame/0001",
        "payload": b"synthetic-frame-bytes",
    }
    values.update(overrides)
    return SourceItem(**values)


def make_detection(**overrides: Any) -> Detection:
    values: dict[str, Any] = {
        "observation_id": "obs-0001",
        "found": True,
        "bbox": BBOX,
        "crop_ref": "synthetic://crop/0001",
        "crop": b"synthetic-crop-bytes",
        "detector_version": "stub-0.0.0",
    }
    values.update(overrides)
    return Detection(**values)


def make_assessment(**overrides: Any) -> QualityAssessment:
    values: dict[str, Any] = {
        "observation_id": "obs-0001",
        "quality": Quality(state="usable", score=0.9),
        "evidence_conflict": False,
        "quality_gate_version": "stub-0.0.0",
    }
    values.update(overrides)
    return QualityAssessment(**values)


def make_config() -> Any:
    return load_policy_config(
        {
            "threshold": 0.8,
            "margin": 0.1,
            "calibration_id": "synthetic-cal-0001",
            "dataset_hash": "synthetic-hash-0001",
        }
    )


def make_result() -> DecisionResult:
    return decide(
        "usable",
        [("anon-id-a", 0.9), ("anon-id-b", 0.6)],
        False,
        make_config(),
        observation_id="obs-0001",
        model_version="stub-0.0.0",
    )


def make_event(**overrides: Any) -> AuditEvent:
    result = make_result()
    values: dict[str, Any] = {
        "observation_id": result.observation_id,
        "source_id": "file-source-01",
        "source_type": "file",
        "timestamp": TIMESTAMP,
        "ingested_at": INGESTED_AT,
        "quality_state": result.quality_state,
        "quality_score": 0.9,
        "detector_version": "stub-0.0.0",
        "quality_gate_version": "stub-0.0.0",
        "embedder_version": "stub-0.0.0",
        "is_stub": True,
        "not_evidence": True,
        "primary_outcome": result.primary_outcome,
        "reason_code": result.reason_code,
        "candidate_identity_id": result.candidate_identity_id,
        "top_score": result.top_score,
        "second_score": result.second_score,
        "margin_observed": result.margin_observed,
        "threshold_used": result.threshold_used,
        "margin_used": result.margin_used,
        "calibration_id": result.calibration_id,
        "model_version": result.model_version,
        "anomaly_event_ids": result.anomaly_event_ids,
        "review_required": result.review_required,
        "quality_warning": result.quality_warning,
    }
    values.update(overrides)
    return AuditEvent(**values)


# --- G5: SourceItem ---


@pytest.mark.parametrize(
    "overrides",
    [
        {"source_id": ""},
        {"source_id": "   "},
        {"observation_id": ""},
        {"observation_id": "   "},
        {"timestamp": datetime(2026, 12, 17, 10, 0)},
        {"ingested_at": datetime(2026, 12, 17, 10, 0, 1)},
        {"source_clock_offset_s": float("nan")},
        {"source_clock_offset_s": float("inf")},
        {"source_clock_offset_s": float("-inf")},
        {"source_clock_offset_s": 10**400},
        {"source_clock_offset_s": True},
        {"payload": b""},
        {"payload": "not-bytes"},
        {"timestamp": "2026-12-17T10:00:00+00:00"},
        {"source_type": "satellite"},
    ],
    ids=[
        "empty-source-id",
        "blank-source-id",
        "empty-observation-id",
        "blank-observation-id",
        "naive-timestamp",
        "naive-ingested-at",
        "nan-offset",
        "inf-offset",
        "neg-inf-offset",
        "overflow-offset",
        "bool-offset",
        "empty-payload",
        "non-bytes-payload",
        "string-timestamp",
        "unknown-source-type",
    ],
)
def test_source_item_rejects_invalid_values(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        make_item(**overrides)


@pytest.mark.parametrize("field", ["source_id", "observation_id"])
@pytest.mark.parametrize(
    "bad",
    ["bad id", "bad/id", "bad\\id", "bad\nid", "bad\r\nid", "föö", "x" * 129, "x" * 128 + "\n"],
    ids=[
        "space",
        "slash",
        "backslash",
        "newline",
        "crlf",
        "unicode",
        "too-long",
        "trailing-newline-at-max-length",
    ],
)
def test_source_item_enforces_schema_identifier_pattern_and_length(field: str, bad: str) -> None:
    with pytest.raises(ValueError):
        make_item(**{field: bad})


@pytest.mark.parametrize("value", ["A-z_0.9:", "a" * 128, "source.with-colon_and.dot:01"])
def test_source_item_accepts_schema_identifier_characters_and_max_length(value: str) -> None:
    item = make_item(source_id=value, observation_id=value)
    assert item.source_id == value
    assert item.observation_id == value
    assert len(item.source_id) <= 128
    assert len(item.observation_id) <= 128


# --- G5: Detection ---


@pytest.mark.parametrize(
    "overrides",
    [
        {"observation_id": ""},
        {"observation_id": "   "},
        {"detector_version": ""},
        {"detector_version": "   "},
        {"found": False},
        {"found": False, "bbox": BBOX, "crop": None, "crop_ref": None},
        {"found": False, "bbox": None, "crop": b"x", "crop_ref": None},
        {"found": False, "bbox": None, "crop": None, "crop_ref": "synthetic://crop"},
        {"found": True, "bbox": None},
        {"found": True, "crop": None},
        {"found": True, "crop": b""},
    ],
    ids=[
        "empty-observation-id",
        "blank-observation-id",
        "empty-detector-version",
        "blank-detector-version",
        "found-false-default-fields",
        "found-false-with-bbox",
        "found-false-with-crop",
        "found-false-with-crop-ref",
        "found-true-without-bbox",
        "found-true-without-crop",
        "found-true-with-empty-crop",
    ],
)
def test_detection_rejects_invalid_values(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        make_detection(**overrides)


def test_detection_without_face_allows_only_none_metadata() -> None:
    detection = make_detection(found=False, bbox=None, crop_ref=None, crop=None)
    assert detection.found is False
    assert detection.bbox is None and detection.crop_ref is None and detection.crop is None


# --- G5: QualityAssessment ---


def test_quality_assessment_requires_version_and_observation_id() -> None:
    with pytest.raises(TypeError):
        QualityAssessment(
            observation_id="obs-0001",
            quality=Quality(state="usable", score=0.9),
        )  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        QualityAssessment(
            quality=Quality(state="usable", score=0.9),
            quality_gate_version="stub-0.0.0",
        )  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "overrides",
    [
        {"observation_id": ""},
        {"observation_id": "   "},
        {"quality_gate_version": ""},
        {"quality_gate_version": "   "},
    ],
    ids=[
        "empty-observation-id",
        "blank-observation-id",
        "empty-gate-version",
        "blank-gate-version",
    ],
)
def test_quality_assessment_rejects_invalid_values(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        make_assessment(**overrides)


# --- G5: Embedding read-only copy ---


def test_embedding_stores_read_only_copy_and_mutation_raises() -> None:
    caller = np.array([3.0, 4.0], dtype=np.float64)
    assert caller.flags.writeable is True
    embedding = Embedding(vector=caller, model_version="stub-0.0.0")

    assert caller.flags.writeable is True
    assert embedding.vector.flags.writeable is False
    with pytest.raises(ValueError):
        embedding.vector[0] = 0.0

    caller[0] = 99.0
    assert np.array_equal(embedding.vector, np.array([3.0, 4.0], dtype=np.float64))

    read_only = np.array([1.0, 0.0], dtype=np.float64)
    read_only.setflags(write=False)
    copied = Embedding(vector=read_only, model_version="stub-0.0.0")
    assert read_only.flags.writeable is False
    assert copied.vector.flags.writeable is False


# --- G6: AuditEvent and AuditSink ---


def test_audit_event_carries_result_fields_and_provenance_without_raw_data() -> None:
    event = make_event()
    result = make_result()
    assert event.observation_id == result.observation_id
    assert event.primary_outcome == result.primary_outcome
    assert event.reason_code == result.reason_code
    assert event.candidate_identity_id == result.candidate_identity_id
    assert event.top_score == result.top_score
    assert event.second_score == result.second_score
    assert event.margin_observed == result.margin_observed
    assert event.threshold_used == result.threshold_used
    assert event.margin_used == result.margin_used
    assert event.calibration_id == result.calibration_id
    assert event.model_version == result.model_version
    assert event.quality_state == result.quality_state
    assert event.anomaly_event_ids == result.anomaly_event_ids
    assert event.review_required == result.review_required
    assert event.quality_warning == result.quality_warning
    assert event.source_id == "file-source-01"
    assert event.source_type == "file"
    assert event.timestamp == TIMESTAMP
    assert event.ingested_at == INGESTED_AT
    assert event.quality_score == 0.9
    assert event.detector_version == "stub-0.0.0"
    assert event.quality_gate_version == "stub-0.0.0"
    assert event.embedder_version == "stub-0.0.0"
    assert event.is_stub is True
    assert event.not_evidence is True

    names = {field.name for field in fields(AuditEvent)}
    forbidden = {
        "frame",
        "frame_ref",
        "frame_bytes",
        "crop",
        "crop_ref",
        "payload",
        "embedding",
        "embedding_vector",
        "vector",
        "templates",
    }
    assert names.isdisjoint(forbidden)
    for value in (getattr(event, name) for name in names):
        assert not isinstance(value, (bytes, bytearray, memoryview, np.ndarray))


def test_audit_event_is_frozen() -> None:
    event = make_event()
    with pytest.raises(FrozenInstanceError):
        event.quality_score = 0.1  # type: ignore[misc]


def test_audit_event_not_evidence_is_true_whenever_is_stub() -> None:
    with pytest.raises(ValueError):
        make_event(is_stub=True, not_evidence=False)
    non_stub = make_event(
        is_stub=False,
        not_evidence=False,
        detector_version="model-1.0.0",
        quality_gate_version="model-1.0.0",
        embedder_version="model-1.0.0",
        model_version="model-1.0.0",
    )
    assert non_stub.not_evidence is False


def test_audit_event_is_stub_equals_any_stub_component_version() -> None:
    # All-stub versions with is_stub False must fail.
    with pytest.raises(ValueError):
        make_event(is_stub=False, not_evidence=False)
    # Mixed stub and real versions with is_stub False must fail.
    with pytest.raises(ValueError):
        make_event(
            is_stub=False,
            not_evidence=False,
            detector_version="stub-0.0.0",
            quality_gate_version="model-1.0.0",
            embedder_version="model-1.0.0",
            model_version="model-1.0.0",
        )
    # Mixed stub and real versions with is_stub True is valid.
    mixed = make_event(
        is_stub=True,
        not_evidence=True,
        detector_version="stub-0.0.0",
        quality_gate_version="model-1.0.0",
        embedder_version="model-1.0.0",
        model_version="model-1.0.0",
    )
    assert mixed.is_stub is True
    assert mixed.not_evidence is True
    # All-real versions with is_stub True must fail.
    with pytest.raises(ValueError):
        make_event(
            is_stub=True,
            not_evidence=True,
            detector_version="model-1.0.0",
            quality_gate_version="model-1.0.0",
            embedder_version="model-1.0.0",
            model_version="model-1.0.0",
        )


def test_audit_event_model_version_must_equal_embedder_version() -> None:
    with pytest.raises(ValueError):
        make_event(embedder_version="stub-0.0.1", model_version="stub-0.0.0")


@pytest.mark.parametrize(
    "overrides",
    [
        {"observation_id": ""},
        {"source_id": ""},
        {"source_type": "lidar"},
        {"timestamp": datetime(2026, 12, 17, 10, 0)},
        {"ingested_at": datetime(2026, 12, 17, 10, 0, 1)},
        {"quality_state": "bad"},
        {"quality_score": float("nan")},
        {"quality_score": 1.5},
        {"detector_version": ""},
        {"quality_gate_version": ""},
        {"embedder_version": ""},
        {"is_stub": "yes"},
        {"primary_outcome": "unknown"},
        {"reason_code": "unknown"},
        {"model_version": ""},
    ],
    ids=[
        "empty-observation-id",
        "empty-source-id",
        "unknown-source-type",
        "naive-timestamp",
        "naive-ingested-at",
        "invalid-quality-state",
        "nan-quality-score",
        "out-of-range-quality-score",
        "empty-detector-version",
        "empty-gate-version",
        "empty-embedder-version",
        "non-bool-is-stub",
        "invalid-outcome",
        "invalid-reason",
        "empty-model-version",
    ],
)
def test_audit_event_rejects_invalid_values(overrides: dict[str, Any]) -> None:
    with pytest.raises((TypeError, ValueError)):
        make_event(**overrides)
