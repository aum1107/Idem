"""JSONL file audit sink tests (Phase 3 Step 4). Synthetic stub data only."""

from __future__ import annotations

import json
from dataclasses import fields
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from idem.common.config import load_policy_config
from idem.common.decision import DecisionResult, decide
from idem.dashboard_audit.interfaces import AuditEvent, AuditSink
from idem.dashboard_audit.jsonl_sink import JsonlAuditSink

TIMESTAMP = datetime(2026, 12, 17, 10, 0, tzinfo=UTC)


def make_result(observation_id: str = "obs-0001") -> DecisionResult:
    config = load_policy_config(
        {
            "threshold": 0.8,
            "margin": 0.1,
            "calibration_id": "synthetic-cal-0001",
            "dataset_hash": "synthetic-hash-0001",
        }
    )
    return decide(
        "usable",
        [("anon-id-a", 0.9), ("anon-id-b", 0.6)],
        False,
        config,
        observation_id=observation_id,
        model_version="stub-0.0.0",
    )


def make_event(
    observation_id: str = "obs-0001",
    *,
    is_stub: bool = True,
    not_evidence: bool = True,
    version: str = "stub-0.0.0",
) -> AuditEvent:
    result = make_result(observation_id)
    return AuditEvent(
        observation_id=result.observation_id,
        source_id="file-source-01",
        source_type="file",
        timestamp=TIMESTAMP,
        ingested_at=TIMESTAMP + timedelta(seconds=1),
        quality_state=result.quality_state,
        quality_score=0.9,
        detector_version=version,
        quality_gate_version=version,
        embedder_version=version,
        is_stub=is_stub,
        not_evidence=not_evidence,
        primary_outcome=result.primary_outcome,
        reason_code=result.reason_code,
        candidate_identity_id=result.candidate_identity_id,
        top_score=result.top_score,
        second_score=result.second_score,
        margin_observed=result.margin_observed,
        threshold_used=result.threshold_used,
        margin_used=result.margin_used,
        calibration_id=result.calibration_id,
        model_version=version,
        anomaly_event_ids=result.anomaly_event_ids,
        review_required=result.review_required,
        quality_warning=result.quality_warning,
    )


def test_jsonl_sink_writes_one_line_per_event_without_raw_data(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    sink = JsonlAuditSink(path)
    assert isinstance(sink, AuditSink)

    first = make_event("obs-0001")
    second = make_event("obs-0002")
    sink.write(first)
    sink.write(second)

    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert len(lines) == 2
    expected_keys = {field.name for field in fields(AuditEvent)}
    parsed = [json.loads(line) for line in lines]
    assert [record["observation_id"] for record in parsed] == ["obs-0001", "obs-0002"]
    assert [record["candidate_identity_id"] for record in parsed] == ["anon-id-a", "anon-id-a"]
    for record in parsed:
        assert set(record) == expected_keys
        assert record["is_stub"] is True
        assert record["not_evidence"] is True
        assert record["timestamp"] == TIMESTAMP.isoformat()
        assert record["ingested_at"] == (TIMESTAMP + timedelta(seconds=1)).isoformat()
    forbidden_keys = {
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
    assert expected_keys.isdisjoint(forbidden_keys)
    for token in ("frame_ref", "crop", "embedding", "payload"):
        assert token not in text


def test_jsonl_sink_refuses_non_stub_event(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    sink = JsonlAuditSink(path)
    non_stub = make_event(
        is_stub=False,
        not_evidence=False,
        version="model-1.0.0",
    )
    with pytest.raises(ValueError):
        sink.write(non_stub)
    assert not path.exists() or path.read_text(encoding="utf-8") == ""


def test_jsonl_sink_rejects_non_audit_event(tmp_path: Path) -> None:
    sink = JsonlAuditSink(tmp_path / "audit.jsonl")
    result = make_result()
    with pytest.raises(TypeError):
        sink.write("not-an-event")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        sink.write(result)  # type: ignore[arg-type]


def test_jsonl_sink_appends_without_mutating_event(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    sink = JsonlAuditSink(str(path))
    event = make_event()
    before: dict[str, Any] = {
        field.name: getattr(event, field.name) for field in fields(AuditEvent)
    }
    sink.write(event)
    sink.write(event)
    after = {field.name: getattr(event, field.name) for field in fields(AuditEvent)}
    assert before == after
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_jsonl_sink_writes_utf8_lf_only(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    sink = JsonlAuditSink(path)
    sink.write(make_event("obs-0001"))
    sink.write(make_event("obs-0002"))
    raw = path.read_bytes()
    assert b"\r" not in raw
    assert raw.count(b"\n") == 2
    assert raw.endswith(b"\n")
    lines = raw.decode("utf-8").splitlines()
    assert len(lines) == 2
    assert [json.loads(line)["observation_id"] for line in lines] == ["obs-0001", "obs-0002"]
