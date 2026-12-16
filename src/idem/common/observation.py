"""Pydantic v2 observation record model mirroring schema 0.1.1.

The model must accept and reject the same records as
``schemas/observation.schema.json`` (with ``FormatChecker``). The schema is the
specification; this model is the in-code form used by the pipeline.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "0.1.1"
SOURCE_TYPES = ("camera", "drone", "file", "unknown")
QUALITY_STATES = ("usable", "low_quality", "insufficient")
QUALITY_ISSUES = (
    "too_small",
    "blurry",
    "occluded",
    "extreme_pose",
    "low_light",
    "partial_face",
    "other",
)
DATA_ORIGINS = ("development", "consented_test", "target_pilot", "operational", "unknown")

Identifier = Annotated[
    str,
    Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$"),
]
NonEmptyVersion = Annotated[str, Field(min_length=1, max_length=128)]
UnitScore = Annotated[float, Field(ge=0, le=1)]
NonNegative = Annotated[float, Field(ge=0)]


def _require_aware(value: datetime | None) -> datetime | None:
    if value is not None and (value.tzinfo is None or value.utcoffset() is None):
        raise ValueError("must be a timezone-aware RFC 3339 date-time")
    return value


class FaceBBox(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    x: NonNegative
    y: NonNegative
    width: Annotated[float, Field(gt=0)]
    height: Annotated[float, Field(gt=0)]


class Pose(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    yaw_deg: float | None = None
    pitch_deg: float | None = None
    roll_deg: float | None = None


class Quality(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    state: Literal["usable", "low_quality", "insufficient"]
    score: UnitScore
    face_size_px: list[NonNegative] | None = Field(default=None, min_length=2, max_length=2)
    blur_score: UnitScore | None = None
    occlusion_score: UnitScore | None = None
    pose: Pose | None = None
    issues: list[
        Literal[
            "too_small",
            "blurry",
            "occluded",
            "extreme_pose",
            "low_light",
            "partial_face",
            "other",
        ]
    ] = Field(default_factory=list)

    @field_validator("issues")
    @classmethod
    def _issues_unique(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("quality.issues items must be unique")
        return value


class LocationContext(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    zone: str | None = Field(default=None, max_length=128)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    approximate_position: str | None = Field(default=None, max_length=128)
    heading_deg: float | None = Field(default=None, ge=0, lt=360)


class Provenance(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    adapter: str | None = Field(default=None, min_length=1, max_length=128)
    is_stub: bool = False
    data_origin: Literal[
        "development", "consented_test", "target_pilot", "operational", "unknown"
    ] = "unknown"


class ObservationRecord(BaseModel):
    """Observation record mirroring schema 0.1.1.

    Time semantics (D-07): ``timestamp`` is capture time as reported by the
    source clock; effective time = ``timestamp`` + ``source_clock_offset_s``
    (default 0). ``ingested_at`` is the separate central receive time.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    schema_version: Literal["0.1.1"]
    observation_id: Identifier
    source_id: Identifier
    source_type: Literal["camera", "drone", "file", "unknown"]
    timestamp: datetime
    source_clock_offset_s: float = 0.0
    ingested_at: datetime | None = None
    frame_ref: str | None = Field(default=None, max_length=512)
    face_crop_ref: str | None = Field(default=None, max_length=512)
    face_bbox: FaceBBox | None = None
    quality: Quality
    model_version: NonEmptyVersion
    model_versions: dict[str, NonEmptyVersion] | None = None
    location_context: LocationContext | None = None
    provenance: Provenance

    @field_validator("timestamp", "ingested_at", mode="before")
    @classmethod
    def _time_input_must_be_aware(cls, value: Any) -> Any:
        if value is None:
            return value
        if isinstance(value, datetime):
            _require_aware(value)
            return value
        if not isinstance(value, str):
            raise ValueError("must be a timezone-aware RFC 3339 date-time string")
        return value

    @field_validator("timestamp", "ingested_at", mode="after")
    @classmethod
    def _time_must_be_aware(cls, value: datetime | None) -> datetime | None:
        return _require_aware(value)

    @field_validator("model_versions")
    @classmethod
    def _model_versions_non_empty(cls, value: dict[str, str] | None) -> dict[str, str] | None:
        if value is not None and any(not version for version in value.values()):
            raise ValueError("model_versions values must be non-empty")
        return value

    @model_validator(mode="after")
    def _stub_flag_matches_version(self) -> ObservationRecord:
        is_stub_version = self.model_version.startswith("stub-")
        if self.provenance.is_stub != is_stub_version:
            raise ValueError(
                "provenance.is_stub must be true if and only if model_version starts with 'stub-'"
            )
        return self
