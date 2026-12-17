"""Contract tests for the Phase 3 Step 3 module interfaces.

Trivial in-memory fakes only. Synthetic bytes, IDs and timestamps; no images.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import numpy as np
import pytest
from contract_helpers import assert_matcher_contract, make_gallery

from idem.common.config import PolicyConfig, load_policy_config
from idem.common.decision import DecisionResult, decide
from idem.common.observation import FaceBBox, Quality
from idem.dashboard_audit.interfaces import AuditEvent, AuditSink
from idem.detection_quality.interfaces import (
    Detection,
    Detector,
    QualityAssessment,
    QualityGate,
)
from idem.embedding.interfaces import Embedder, Embedding
from idem.gallery.interfaces import Gallery, Template
from idem.ingestion.interfaces import SourceAdapter, SourceItem
from idem.matching.interfaces import Candidate, Matcher


class FakeSourceAdapter:
    def __init__(self, items: Iterable[SourceItem]) -> None:
        self._items = list(items)

    def iter_items(self) -> Iterator[SourceItem]:
        return iter(self._items)


class FakeDetector:
    def __init__(self, version: str = "stub-0.0.0") -> None:
        self.version = version

    def detect(self, item: SourceItem) -> Detection:
        if not isinstance(item, SourceItem):
            raise TypeError("item must be a SourceItem")
        if not item.payload:
            raise ValueError("payload must not be empty")
        return Detection(
            observation_id=item.observation_id,
            found=True,
            bbox=FaceBBox(x=0.0, y=0.0, width=10.0, height=10.0),
            crop_ref=item.frame_ref,
            crop=item.payload,
            detector_version=self.version,
        )


class FakeQualityGate:
    def __init__(self, version: str = "stub-0.0.0") -> None:
        self.version = version

    def assess(self, item: SourceItem, detection: Detection) -> QualityAssessment:
        if not isinstance(item, SourceItem) or not isinstance(detection, Detection):
            raise TypeError("expected SourceItem and Detection")
        if detection.observation_id != item.observation_id:
            raise ValueError("detection.observation_id must match item.observation_id")
        if not detection.found:
            return QualityAssessment(
                observation_id=item.observation_id,
                quality=Quality(state="insufficient", score=0.0),
                evidence_conflict=False,
                quality_gate_version=self.version,
            )
        return QualityAssessment(
            observation_id=item.observation_id,
            quality=Quality(state="usable", score=0.9),
            evidence_conflict=False,
            quality_gate_version=self.version,
        )


class FakeEmbedder:
    def __init__(self, version: str = "stub-0.0.0") -> None:
        self.version = version

    def embed(self, face_crop: bytes) -> Embedding:
        if not isinstance(face_crop, bytes):
            raise TypeError("face_crop must be bytes")
        if not face_crop:
            raise ValueError("face_crop must not be empty")
        digest = hashlib.sha256(face_crop).digest()
        vector = np.frombuffer(digest, dtype=np.uint8).astype(np.float64)
        vector = vector / np.linalg.norm(vector)
        return Embedding(vector=vector, model_version=self.version)


class FakeGallery:
    def __init__(self, purpose: Literal["reid", "hostel"] = "reid") -> None:
        self._purpose: Literal["reid", "hostel"] = purpose
        self._templates: dict[str, Template] = {}

    @property
    def purpose(self) -> Literal["reid", "hostel"]:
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


class FakeMatcher:
    def match(self, query: Embedding, gallery: Gallery) -> list[Candidate]:
        if not isinstance(query, Embedding):
            raise TypeError("query must be an Embedding")
        if gallery.purpose != "reid":
            raise ValueError('1:N matching requires gallery.purpose == "reid"')
        candidates: list[Candidate] = []
        for template in gallery.list_templates():
            if template.embedding.model_version != query.model_version:
                raise ValueError("model_version mismatch")
            vector = template.embedding.vector
            if vector.shape != query.vector.shape:
                raise ValueError("dimension mismatch")
            denominator = float(np.linalg.norm(query.vector) * np.linalg.norm(vector))
            if denominator == 0.0:
                raise ValueError("zero-norm vector")
            similarity = float(np.dot(query.vector, vector) / denominator)
            similarity = float(np.clip(similarity, -1.0, 1.0))
            candidates.append((template.identity_id, similarity))
        candidates.sort(key=lambda candidate: (-candidate[1], candidate[0]))
        return candidates


class FakeAuditSink:
    def __init__(self) -> None:
        self.records: list[AuditEvent] = []

    def write(self, event: AuditEvent) -> None:
        if not isinstance(event, AuditEvent):
            raise TypeError("event must be an AuditEvent")
        self.records.append(event)


def make_item(
    payload: bytes = b"synthetic-frame-bytes", observation_id: str = "obs-0001"
) -> SourceItem:
    timestamp = datetime(2026, 12, 16, 10, 0, tzinfo=UTC)
    return SourceItem(
        source_id="file-source-01",
        source_type="file",
        observation_id=observation_id,
        timestamp=timestamp,
        ingested_at=timestamp + timedelta(seconds=1),
        frame_ref="synthetic://frame/0001",
        payload=payload,
    )


def make_embedding(seed: bytes, version: str = "stub-0.0.0") -> Embedding:
    return FakeEmbedder(version).embed(seed)


def make_config() -> PolicyConfig:
    return load_policy_config(
        {
            "threshold": 0.8,
            "margin": 0.1,
            "calibration_id": "synthetic-cal-0001",
            "dataset_hash": "synthetic-hash-0001",
        }
    )


def make_audit_event(result: DecisionResult, **overrides: Any) -> AuditEvent:
    timestamp = datetime(2026, 12, 17, 10, 0, tzinfo=UTC)
    values: dict[str, Any] = {
        "observation_id": result.observation_id,
        "source_id": "file-source-01",
        "source_type": "file",
        "timestamp": timestamp,
        "ingested_at": timestamp + timedelta(seconds=1),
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


PROTOCOLS = [SourceAdapter, Detector, QualityGate, Embedder, Gallery, Matcher, AuditSink]


def test_trivial_fakes_satisfy_protocols() -> None:
    assert isinstance(FakeSourceAdapter([]), SourceAdapter)
    assert isinstance(FakeDetector(), Detector)
    assert isinstance(FakeQualityGate(), QualityGate)
    assert isinstance(FakeEmbedder(), Embedder)
    assert isinstance(FakeGallery(), Gallery)
    assert isinstance(FakeMatcher(), Matcher)
    assert isinstance(FakeAuditSink(), AuditSink)


@pytest.mark.parametrize("protocol", PROTOCOLS, ids=[item.__name__ for item in PROTOCOLS])
def test_contract_docstrings_cover_inputs_outputs_errors_and_must_not_do(protocol: Any) -> None:
    doc = protocol.__doc__ or ""
    for section in ("Inputs:", "Outputs:", "Errors:", "Must not do:"):
        assert section in doc, f"{protocol.__name__} docstring lacks {section!r}"


def test_source_adapter_yields_raw_items_with_separate_timestamps() -> None:
    item = make_item()
    items = list(FakeSourceAdapter([item]).iter_items())
    assert items == [item]
    assert isinstance(item.payload, bytes) and item.payload
    assert item.source_id == "file-source-01"
    assert item.source_type == "file"
    assert item.timestamp.utcoffset() is not None
    assert item.ingested_at.utcoffset() is not None
    assert item.ingested_at > item.timestamp
    assert item.source_clock_offset_s == 0.0


def test_detector_and_quality_gate_produce_metadata_not_decisions() -> None:
    item = make_item()
    detection = FakeDetector().detect(item)
    assert isinstance(detection, Detection)
    assert not isinstance(detection, DecisionResult)
    assert detection.found is True
    assert detection.observation_id == item.observation_id
    assert detection.crop == item.payload
    assert detection.detector_version == "stub-0.0.0"
    assert detection.bbox is not None

    assessment = FakeQualityGate().assess(item, detection)
    assert isinstance(assessment, QualityAssessment)
    assert not isinstance(assessment, DecisionResult)
    assert assessment.observation_id == item.observation_id
    assert assessment.quality.state in ("usable", "low_quality", "insufficient")
    assert 0.0 <= assessment.quality.score <= 1.0
    assert assessment.quality_gate_version == "stub-0.0.0"

    with pytest.raises(TypeError):
        FakeDetector().detect("not-an-item")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        FakeDetector().detect(make_item(payload=b""))

    # Mismatched observation_id is an input error for the gate contract.
    other_item = make_item(observation_id="obs-9999")
    with pytest.raises(ValueError):
        FakeQualityGate().assess(other_item, detection)

    # No face found must map to quality state "insufficient".
    no_face = Detection(
        observation_id=item.observation_id,
        found=False,
        bbox=None,
        crop_ref=None,
        crop=None,
        detector_version="stub-0.0.0",
    )
    no_face_assessment = FakeQualityGate().assess(item, no_face)
    assert no_face_assessment.quality.state == "insufficient"


def test_embedder_returns_versioned_float64_embedding_and_is_deterministic() -> None:
    embedder = FakeEmbedder()
    first = embedder.embed(b"synthetic-face-a")
    second = embedder.embed(b"synthetic-face-a")
    other = embedder.embed(b"synthetic-face-b")
    assert first == second
    assert not np.array_equal(first.vector, other.vector)
    assert first.vector.dtype == np.float64
    assert first.vector.ndim == 1
    assert math.isclose(float(np.linalg.norm(first.vector)), 1.0, rel_tol=1e-12)
    assert first.model_version == "stub-0.0.0"

    with pytest.raises(TypeError):
        embedder.embed("not-bytes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        embedder.embed(b"")


@pytest.mark.parametrize(
    ("vector", "version"),
    [
        (np.zeros(4, dtype=np.float32), "stub-0.0.0"),
        (np.ones((2, 2), dtype=np.float64), "stub-0.0.0"),
        (np.array([], dtype=np.float64), "stub-0.0.0"),
        (np.zeros(4, dtype=np.float64), "stub-0.0.0"),
        (np.array([np.nan, 1.0], dtype=np.float64), "stub-0.0.0"),
        (np.array([np.inf, 1.0], dtype=np.float64), "stub-0.0.0"),
        (np.array([1.0, 0.0], dtype=np.float64), ""),
        (np.array([1.0, 0.0], dtype=np.float64), "   "),
    ],
)
def test_embedding_validation_rejects_invalid_vectors(vector: np.ndarray, version: str) -> None:
    with pytest.raises(ValueError):
        Embedding(vector=vector, model_version=version)


def test_gallery_is_in_memory_one_template_per_identity() -> None:
    gallery = FakeGallery()
    assert gallery.purpose == "reid"
    assert len(gallery) == 0
    assert gallery.list_templates() == ()

    with pytest.raises(AttributeError):
        gallery.purpose = "hostel"  # type: ignore[misc]
    assert FakeGallery(purpose="hostel").purpose == "hostel"

    template_b = Template(identity_id="anon-id-b", embedding=make_embedding(b"id-b"))
    template_a = Template(identity_id="anon-id-a", embedding=make_embedding(b"id-a"))
    gallery.enroll(template_b)
    gallery.enroll(template_a)
    assert len(gallery) == 2
    assert gallery.list_templates() == (template_a, template_b)

    with pytest.raises(ValueError):
        gallery.enroll(Template(identity_id="anon-id-a", embedding=make_embedding(b"again")))
    with pytest.raises(ValueError):
        gallery.enroll(Template(identity_id=" ", embedding=make_embedding(b"blank")))
    with pytest.raises(TypeError):
        gallery.enroll("not-a-template")  # type: ignore[arg-type]

    gallery.delete("anon-id-a")
    assert gallery.list_templates() == (template_b,)
    with pytest.raises(KeyError):
        gallery.delete("unknown-id")

    # Separate instances are separate path-local stores.
    other = FakeGallery()
    assert len(other) == 0
    assert other.list_templates() == ()


def test_matcher_returns_one_float64_similarity_per_identity_ranked() -> None:
    gallery = FakeGallery()
    for identity_id, seed in (
        ("anon-id-a", b"face-a"),
        ("anon-id-b", b"face-b"),
        ("anon-id-c", b"face-c"),
    ):
        gallery.enroll(Template(identity_id=identity_id, embedding=make_embedding(seed)))
    before = gallery.list_templates()
    query = make_embedding(b"face-a")

    candidates = FakeMatcher().match(query, gallery)
    assert len(candidates) == len(gallery)
    identity_ids = [identity_id for identity_id, _ in candidates]
    assert len(set(identity_ids)) == len(identity_ids)
    assert set(identity_ids) == {"anon-id-a", "anon-id-b", "anon-id-c"}
    for identity_id, similarity in candidates:
        assert isinstance(identity_id, str)
        assert type(similarity) is float
        assert math.isfinite(similarity)
        assert -1.0 <= similarity <= 1.0
    assert [similarity for _, similarity in candidates] == sorted(
        (similarity for _, similarity in candidates), reverse=True
    )
    # The matcher returns similarity only; it cannot produce an outcome.
    assert not isinstance(candidates, DecisionResult)
    # It does not change the gallery.
    assert gallery.list_templates() == before

    # Empty gallery: no candidates (the decision policy maps this to no_candidates).
    assert FakeMatcher().match(query, FakeGallery()) == []

    # Incompatible dimensions are an input error.
    with pytest.raises(ValueError):
        FakeMatcher().match(
            query,
            _gallery_with(Template("anon-id-x", Embedding(np.ones(2), "stub-0.0.0"))),
        )


def test_fake_matcher_passes_executable_contract() -> None:
    assert_matcher_contract(FakeMatcher(), make_gallery)


def _gallery_with(template: Template) -> FakeGallery:
    gallery = FakeGallery()
    gallery.enroll(template)
    return gallery


def test_matcher_output_is_accepted_by_decide() -> None:
    gallery = FakeGallery()
    for identity_id, seed in (("anon-id-a", b"face-a"), ("anon-id-b", b"face-b")):
        gallery.enroll(Template(identity_id=identity_id, embedding=make_embedding(seed)))
    query = make_embedding(b"face-a")
    candidates = FakeMatcher().match(query, gallery)
    result = decide(
        "usable",
        candidates,
        False,
        make_config(),
        observation_id="obs-0001",
        model_version=query.model_version,
    )
    assert isinstance(result, DecisionResult)
    assert result.observation_id == "obs-0001"
    assert result.model_version == "stub-0.0.0"


def test_audit_sink_writes_once_per_event_without_mutation() -> None:
    sink = FakeAuditSink()
    config = make_config()
    first = decide(
        "usable",
        [("anon-id-a", 0.9), ("anon-id-b", 0.6)],
        False,
        config,
        observation_id="obs-0001",
        model_version="stub-0.0.0",
    )
    second = decide(
        "usable",
        [("anon-id-a", 0.9), ("anon-id-b", 0.89)],
        False,
        config,
        observation_id="obs-0002",
        model_version="stub-0.0.0",
    )
    first_event = make_audit_event(first)
    second_event = make_audit_event(second)
    before = (first.primary_outcome, first.reason_code, first.candidate_identity_id)
    sink.write(first_event)
    sink.write(second_event)
    assert sink.records == [first_event, second_event]
    assert (first.primary_outcome, first.reason_code, first.candidate_identity_id) == before
    with pytest.raises(TypeError):
        sink.write("not-an-event")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        sink.write(first)  # type: ignore[arg-type]
