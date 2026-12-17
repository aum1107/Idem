"""Policy configuration for the 1:N decision policy.

No default threshold or margin exists anywhere in ``src/``. Missing or invalid
configuration raises ``ConfigError`` at load time (D-11); it is never a
per-person outcome.
"""

from __future__ import annotations

import json
import math
import numbers
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

CONFIG_MISSING = "config_missing"
CONFIG_INVALID = "config_invalid"
REQUIRED_FIELDS = ("threshold", "margin", "calibration_id", "dataset_hash")


class ConfigError(ValueError):
    """Raised when policy configuration is missing or invalid."""

    def __init__(self, reason_code: str, message: str) -> None:
        if reason_code not in (CONFIG_MISSING, CONFIG_INVALID):
            raise ValueError(f"unknown config error reason code: {reason_code}")
        self.reason_code = reason_code
        self.message = message
        super().__init__(f"{reason_code}: {message}")


class PolicyConfig(BaseModel):
    """Frozen 1:N policy configuration. No defaults for threshold or margin."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    threshold: float
    margin: float
    calibration_id: str
    dataset_hash: str

    @field_validator("threshold", "margin", mode="before")
    @classmethod
    def _must_be_finite_number(cls, value: Any) -> float:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
            raise ValueError("must be a finite number")
        try:
            number = float(value)
        except OverflowError:
            raise ValueError("must be a finite number") from None
        if not math.isfinite(number):
            raise ValueError("must be a finite number")
        return number

    @field_validator("threshold")
    @classmethod
    def _threshold_in_range(cls, value: float) -> float:
        if not -1.0 <= value <= 1.0:
            raise ValueError("threshold must be in [-1, 1]")
        return value

    @field_validator("margin")
    @classmethod
    def _margin_non_negative(cls, value: float) -> float:
        if value < 0.0:
            raise ValueError("margin must be >= 0")
        return value

    @field_validator("calibration_id", "dataset_hash")
    @classmethod
    def _non_empty_string(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("must be a non-empty string")
        return value


def load_policy_config(source: Mapping[str, Any] | str | Path) -> PolicyConfig:
    """Load and validate 1:N policy config from a mapping or a JSON file path.

    Raises ``ConfigError`` with reason code ``config_missing`` when the file or
    a required key is absent, and ``config_invalid`` when a value is invalid.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        try:
            raw_text = path.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise ConfigError(CONFIG_MISSING, f"config file not found: {path}") from exc
        except OSError as exc:
            raise ConfigError(CONFIG_INVALID, f"config file unreadable: {path}") from exc
        try:
            data: Any = json.loads(raw_text)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ConfigError(CONFIG_INVALID, f"config file is not valid JSON: {path}") from exc
    elif isinstance(source, Mapping):
        data = dict(source)
    else:
        raise ConfigError(CONFIG_INVALID, "config source must be a mapping or a file path")

    if not isinstance(data, dict):
        raise ConfigError(CONFIG_INVALID, "config must be a JSON object / mapping")

    missing = [key for key in REQUIRED_FIELDS if key not in data or data[key] is None]
    if missing:
        raise ConfigError(CONFIG_MISSING, f"missing required config fields: {missing}")

    try:
        return PolicyConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(CONFIG_INVALID, f"invalid config values: {exc.errors()}") from exc
