"""Pydantic v2 observation record model mirroring schema 0.1.1.

The model must accept and reject the same records as
``schemas/observation.schema.json`` (with ``FormatChecker``). The schema is the
specification; this model is the in-code form used by the pipeline. The model
is deliberately stricter in two documented places: it rejects NaN/inf numbers
and an observation_id with a trailing newline, which the Python schema checker
accepts (see docs/06_observation_schema.md).
"""

from __future__ import annotations

import math
import numbers
import re
from datetime import UTC, datetime, timedelta, timezone
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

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

RFC3339_PATTERN = re.compile(
    r"^(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})[Tt]"
    r"(?P<hour>\d{2}):(?P<minute>\d{2}):(?P<second>\d{2})"
    r"(?:\.(?P<fraction>\d+))?"
    r"(?P<offset>[Zz]|[+-]\d{2}:\d{2})$"
)


def _parse_rfc3339(value: str) -> datetime:
    """Parse an RFC 3339 date-time: T/t separator, Z/z or +hh:mm/-hh:mm offset."""
    match = RFC3339_PATTERN.fullmatch(value)
    if match is None:
        raise ValueError("must be a timezone-aware RFC 3339 date-time string")
    fraction = match.group("fraction") or ""
    microsecond = int(fraction[:6].ljust(6, "0")) if fraction else 0
    offset = match.group("offset")
    if offset in ("Z", "z"):
        tz = UTC
    else:
        sign = 1 if offset[0] == "+" else -1
        offset_hours = int(offset[1:3])
        offset_minutes = int(offset[4:6])
        if offset_hours > 23 or offset_minutes > 59:
            raise ValueError("must be a timezone-aware RFC 3339 date-time string")
        tz = timezone(sign * timedelta(hours=offset_hours, minutes=offset_minutes))
    try:
        return datetime(
            int(match.group("year")),
            int(match.group("month")),
            int(match.group("day")),
            int(match.group("hour")),
            int(match.group("minute")),
            int(match.group("second")),
            microsecond,
            tzinfo=tz,
        )
    except ValueError as exc:
        raise ValueError("must be a valid timezone-aware RFC 3339 date-time") from exc


def _strict_number(value: Any) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError("must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("must be a finite number")
    return number


def _strict_bool(value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError("must be a boolean")
    return value


StrictNumber = Annotated[float, BeforeValidator(_strict_number)]
StrictBool = Annotated[bool, BeforeValidator(_strict_bool)]
Identifier = Annotated[
    str,
    Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$"),
]
NonEmptyVersion = Annotated[str, Field(min_length=1, max_length=128)]
UnitScore = Annotated[StrictNumber, Field(ge=0, le=1)]
NonNegative = Annotated[StrictNumber, Field(ge=0)]


def _require_aware(value: datetime | None) -> datetime | None:
    if value is not None and (value.tzinfo is None or value.utcoffset() is None):
        raise ValueError("must be a timezone-aware RFC 3339 date-time")
    return value


def _reject_explicit_null(data: Any, fields: tuple[str, ...]) -> Any:
    if isinstance(data, dict):
        for field in fields:
            if field in data and data[field] is None:
                raise ValueError(f"{field} must not be null")
    return data


class FaceBBox(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    x: NonNegative
    y: NonNegative
    width: Annotated[StrictNumber, Field(gt=0)]
    height: Annotated[StrictNumber, Field(gt=0)]


class Pose(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    yaw_deg: StrictNumber | None = None
    pitch_deg: StrictNumber | None = None
    roll_deg: StrictNumber | None = None

    @model_validator(mode="before")
    @classmethod
    def _no_explicit_nulls(cls, data: Any) -> Any:
        return _reject_explicit_null(data, ("yaw_deg", "pitch_deg", "roll_deg"))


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

    @model_validator(mode="before")
    @classmethod
    def _no_explicit_nulls(cls, data: Any) -> Any:
        return _reject_explicit_null(data, ("state", "score", "issues"))

    @field_validator("issues")
    @classmethod
    def _issues_unique(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("quality.issues items must be unique")
        return value


class LocationContext(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    zone: str | None = Field(default=None, max_length=128)
    latitude: StrictNumber | None = Field(default=None, ge=-90, le=90)
    longitude: StrictNumber | None = Field(default=None, ge=-180, le=180)
    approximate_position: str | None = Field(default=None, max_length=128)
    heading_deg: StrictNumber | None = Field(default=None, ge=0, lt=360)

    @model_validator(mode="before")
    @classmethod
    def _no_explicit_nulls(cls, data: Any) -> Any:
        return _reject_explicit_null(
            data, ("zone", "latitude", "longitude", "approximate_position", "heading_deg")
        )


class Provenance(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    adapter: str | None = Field(default=None, min_length=1, max_length=128)
    is_stub: StrictBool = False
    data_origin: Literal[
        "development", "consented_test", "target_pilot", "operational", "unknown"
    ] = "unknown"

    @model_validator(mode="before")
    @classmethod
    def _no_explicit_nulls(cls, data: Any) -> Any:
        return _reject_explicit_null(data, ("adapter", "is_stub", "data_origin"))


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
    source_clock_offset_s: StrictNumber = 0.0
    ingested_at: datetime | None = None
    frame_ref: str | None = Field(default=None, max_length=512)
    face_crop_ref: str | None = Field(default=None, max_length=512)
    face_bbox: FaceBBox | None = None
    quality: Quality
    model_version: NonEmptyVersion
    model_versions: dict[str, NonEmptyVersion] | None = None
    location_context: LocationContext | None = None
    provenance: Provenance

    @model_validator(mode="before")
    @classmethod
    def _no_explicit_nulls(cls, data: Any) -> Any:
        return _reject_explicit_null(
            data,
            (
                "timestamp",
                "source_clock_offset_s",
                "ingested_at",
                "quality",
                "model_version",
                "model_versions",
                "provenance",
            ),
        )

    @field_validator("timestamp", "ingested_at", mode="before")
    @classmethod
    def _time_input_must_be_rfc3339(cls, value: Any) -> Any:
        if value is None:
            return value
        if isinstance(value, datetime):
            _require_aware(value)
            return value
        if not isinstance(value, str):
            raise ValueError("must be a timezone-aware RFC 3339 date-time string")
        return _parse_rfc3339(value)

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
