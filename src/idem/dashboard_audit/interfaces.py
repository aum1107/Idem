"""Audit sink contract for the dashboard_audit package (Phase 3 Step 3)."""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, runtime_checkable

from idem.common.decision import VALID_QUALITY_STATES, DecisionResult, Outcome
from idem.ingestion.interfaces import SourceType

_SOURCE_TYPES = ("camera", "drone", "file", "unknown")


@dataclass(frozen=True)
class AuditEvent:
    """One complete, self-contained audit record for a decision result.

    It carries source metadata, quality state and score, per-component
    versions, ``is_stub``, and all ``DecisionResult`` fields. ``not_evidence``
    must be True whenever ``is_stub`` is True. It must not contain raw frames,
    face crops, embedding vectors or ``frame_ref`` (D-15).
    """

    observation_id: str
    source_id: str
    source_type: SourceType
    timestamp: datetime
    ingested_at: datetime
    quality_state: str
    quality_score: float
    detector_version: str
    quality_gate_version: str
    embedder_version: str
    is_stub: bool
    primary_outcome: Outcome
    reason_code: str
    candidate_identity_id: str | None
    top_score: float | None
    second_score: float | None
    margin_observed: float | None
    threshold_used: float
    margin_used: float
    calibration_id: str
    model_version: str
    anomaly_event_ids: tuple[str, ...] = ()
    review_required: bool = False
    quality_warning: bool = False
    not_evidence: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.observation_id, str) or not self.observation_id.strip():
            raise ValueError("observation_id must be a non-empty string")
        if not isinstance(self.source_id, str) or not self.source_id.strip():
            raise ValueError("source_id must be a non-empty string")
        if self.source_type not in _SOURCE_TYPES:
            raise ValueError(f"unknown source_type: {self.source_type!r}")
        for name in ("timestamp", "ingested_at"):
            value = getattr(self, name)
            if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
                raise ValueError(f"{name} must be a timezone-aware datetime")
        if self.quality_state not in VALID_QUALITY_STATES:
            raise ValueError(f"unknown quality_state: {self.quality_state!r}")
        score = self.quality_score
        if isinstance(score, bool) or not isinstance(score, numbers.Real):
            raise ValueError("quality_score must be a finite real number in [0, 1]")
        try:
            score_value = float(score)
        except OverflowError:
            raise ValueError("quality_score must be a finite real number in [0, 1]") from None
        if not math.isfinite(score_value) or not 0.0 <= score_value <= 1.0:
            raise ValueError("quality_score must be a finite real number in [0, 1]")
        for name in (
            "detector_version",
            "quality_gate_version",
            "embedder_version",
            "model_version",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.model_version != self.embedder_version:
            raise ValueError("model_version must equal embedder_version")
        if not isinstance(self.is_stub, bool):
            raise ValueError("is_stub must be a bool")
        if not isinstance(self.not_evidence, bool):
            raise ValueError("not_evidence must be a bool")
        any_stub = any(
            version.startswith("stub-")
            for version in (
                self.detector_version,
                self.quality_gate_version,
                self.embedder_version,
                self.model_version,
            )
        )
        if self.is_stub != any_stub:
            raise ValueError(
                "is_stub must equal whether any component/model version starts with 'stub-'"
            )
        if self.is_stub and not self.not_evidence:
            raise ValueError("not_evidence must be true when is_stub is true")
        # Reuse DecisionResult validation for outcome, reason, provenance and
        # the candidate-identity rule.
        DecisionResult(
            observation_id=self.observation_id,
            primary_outcome=self.primary_outcome,
            reason_code=self.reason_code,
            candidate_identity_id=self.candidate_identity_id,
            top_score=self.top_score,
            second_score=self.second_score,
            margin_observed=self.margin_observed,
            threshold_used=self.threshold_used,
            margin_used=self.margin_used,
            calibration_id=self.calibration_id,
            model_version=self.model_version,
            quality_state=self.quality_state,
            anomaly_event_ids=self.anomaly_event_ids,
            review_required=self.review_required,
            quality_warning=self.quality_warning,
        )


@runtime_checkable
class AuditSink(Protocol):
    """Contract for an append-only audit sink of audit events.

    Inputs:
        One ``AuditEvent`` per ``write`` call. An audit event carries
        ``source_id``, timestamps and ``candidate_identity_id``; these are
        personal data under `docs/02_lawful_use_privacy_plan.md`. The Phase 3
        file sink is for synthetic stub data only and has no retention or
        access control.

    Outputs:
        A durable audit record with the event fields (one JSON line per event
        in the Phase 3 file sink); ``write`` returns None. The event carries
        ``not_evidence = True`` whenever ``is_stub`` is True.

    Errors:
        ``TypeError`` for anything that is not an ``AuditEvent``;
        ``ValueError`` from the Phase 3 file sink when an event has
        ``is_stub`` False (refused until a later phase defines retention and
        access control); ``OSError`` when the caller-supplied output path
        cannot be written.

    Must not do:
        Must not modify the event or change its primary outcome, must not
        store raw frames, face crops, embedding vectors or ``frame_ref``, must
        not decide or re-score, and must not merge anomaly logic into the
        policy. One write produces exactly one audit record.
    """

    def write(self, event: AuditEvent) -> None:
        """Append one audit event to the audit log; see the class contract."""
        ...
