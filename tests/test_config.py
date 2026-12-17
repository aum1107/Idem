"""Policy config tests. Synthetic values only; no real calibration data."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from idem.common.config import (
    CONFIG_INVALID,
    CONFIG_MISSING,
    ConfigError,
    PolicyConfig,
    load_policy_config,
)

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / "tests" / "data" / "policy_cases.json").read_text(encoding="utf-8"))


def valid_dict() -> dict[str, Any]:
    return {
        "threshold": 0.8,
        "margin": 0.1,
        "calibration_id": "synthetic-cal-0001",
        "dataset_hash": "synthetic-hash-0001",
    }


def test_load_from_dict() -> None:
    config = load_policy_config(valid_dict())
    assert isinstance(config, PolicyConfig)
    assert config.threshold == 0.8
    assert config.margin == 0.1
    assert config.calibration_id == "synthetic-cal-0001"
    assert config.dataset_hash == "synthetic-hash-0001"


def test_load_from_json_file(tmp_path: Path) -> None:
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(valid_dict()), encoding="utf-8")
    assert load_policy_config(path) == load_policy_config(valid_dict())
    assert load_policy_config(str(path)) == load_policy_config(valid_dict())


def test_config_is_frozen() -> None:
    config = load_policy_config(valid_dict())
    with pytest.raises(ValidationError):
        config.threshold = 0.5  # type: ignore[misc]


def test_tc14_missing_config_raises_config_error(tmp_path: Path) -> None:
    """TC-14 is a config test: raises ConfigError, never a decision result."""
    tc14 = next(case for case in CASES["config_cases"] if case["id"] == "TC-14")
    assert tc14["expected_outcome"] == "ConfigError"
    assert tc14["expected_reason"] == CONFIG_MISSING

    missing_file = tmp_path / "does_not_exist.json"
    with pytest.raises(ConfigError) as exc_info:
        load_policy_config(missing_file)
    assert exc_info.value.reason_code == tc14["expected_reason"]

    tc14_input = {key: tc14[key] for key in ("threshold", "margin")}
    tc14_input.update({"calibration_id": "synthetic-cal-0001", "dataset_hash": "synthetic-hash"})
    with pytest.raises(ConfigError) as exc_info:
        load_policy_config(tc14_input)
    assert exc_info.value.reason_code == CONFIG_MISSING


@pytest.mark.parametrize("missing_key", ["threshold", "margin", "calibration_id", "dataset_hash"])
def test_missing_required_key_raises_config_missing(missing_key: str) -> None:
    data = valid_dict()
    del data[missing_key]
    with pytest.raises(ConfigError) as exc_info:
        load_policy_config(data)
    assert exc_info.value.reason_code == CONFIG_MISSING


def test_none_required_key_raises_config_missing() -> None:
    data = valid_dict()
    data["threshold"] = None
    with pytest.raises(ConfigError) as exc_info:
        load_policy_config(data)
    assert exc_info.value.reason_code == CONFIG_MISSING


def test_bad_json_file_raises_config_invalid(tmp_path: Path) -> None:
    path = tmp_path / "policy.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError) as exc_info:
        load_policy_config(path)
    assert exc_info.value.reason_code == CONFIG_INVALID


def test_non_object_json_raises_config_invalid(tmp_path: Path) -> None:
    path = tmp_path / "policy.json"
    path.write_text("[0.8, 0.1]", encoding="utf-8")
    with pytest.raises(ConfigError) as exc_info:
        load_policy_config(path)
    assert exc_info.value.reason_code == CONFIG_INVALID


def test_unsupported_source_type_raises_config_invalid() -> None:
    with pytest.raises(ConfigError) as exc_info:
        load_policy_config(42)  # type: ignore[arg-type]
    assert exc_info.value.reason_code == CONFIG_INVALID


INVALID_VALUE_CASES: list[tuple[str, dict[str, Any]]] = [
    ("threshold NaN", {"threshold": math.nan}),
    ("threshold +inf", {"threshold": math.inf}),
    ("threshold -inf", {"threshold": -math.inf}),
    ("threshold too low", {"threshold": -1.01}),
    ("threshold too high", {"threshold": 1.01}),
    ("threshold bool", {"threshold": True}),
    ("threshold string", {"threshold": "0.8"}),
    ("margin NaN", {"margin": math.nan}),
    ("margin inf", {"margin": math.inf}),
    ("margin negative", {"margin": -0.01}),
    ("margin bool", {"margin": False}),
    ("margin string", {"margin": "0.1"}),
    ("empty calibration_id", {"calibration_id": ""}),
    ("whitespace calibration_id", {"calibration_id": "   "}),
    ("empty dataset_hash", {"dataset_hash": ""}),
    ("whitespace dataset_hash", {"dataset_hash": " "}),
    ("unknown extra field", {"extra_field": 1}),
]


@pytest.mark.parametrize(
    "override",
    [case[1] for case in INVALID_VALUE_CASES],
    ids=[case[0] for case in INVALID_VALUE_CASES],
)
def test_invalid_values_raise_config_invalid(override: dict[str, Any]) -> None:
    data = valid_dict()
    data.update(override)
    with pytest.raises(ConfigError) as exc_info:
        load_policy_config(data)
    assert exc_info.value.reason_code == CONFIG_INVALID


def test_json_is_accepted(tmp_path: Path) -> None:
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(valid_dict()), encoding="utf-8")
    assert load_policy_config(path).threshold == 0.8


def test_config_error_rejects_unknown_reason_code() -> None:
    with pytest.raises(ValueError):
        ConfigError("nope", "bad")


def test_config_accepts_int_float_numpy_floats() -> None:
    configs = []
    for threshold, margin in (
        (1, 1),
        (1.0, 1.0),
        (np.float32(1.0), np.float32(1.0)),
        (np.float64(1.0), np.float64(1.0)),
    ):
        data = valid_dict()
        data["threshold"] = threshold
        data["margin"] = margin
        configs.append(load_policy_config(data))
    assert all(config == configs[0] for config in configs)
    assert configs[0].threshold == 1.0
    assert configs[0].margin == 1.0

    data = valid_dict()
    data["threshold"] = np.float32(0.5)
    data["margin"] = np.float64(0.25)
    config = load_policy_config(data)
    assert config.threshold == 0.5
    assert config.margin == 0.25


@pytest.mark.parametrize("bad", [np.bool_(True), np.bool_(False)])
@pytest.mark.parametrize("field", ["threshold", "margin"])
def test_numpy_bool_config_rejected(field: str, bad: Any) -> None:
    data = valid_dict()
    data[field] = bad
    with pytest.raises(ConfigError) as exc_info:
        load_policy_config(data)
    assert exc_info.value.reason_code == CONFIG_INVALID


@pytest.mark.parametrize("bad", [10**400, -(10**400)])
@pytest.mark.parametrize("field", ["threshold", "margin"])
def test_overflowing_integer_config_raises_config_invalid(field: str, bad: Any) -> None:
    data = valid_dict()
    data[field] = bad
    with pytest.raises(ConfigError) as exc_info:
        load_policy_config(data)
    assert exc_info.value.reason_code == CONFIG_INVALID
