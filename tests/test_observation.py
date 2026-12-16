"""ObservationRecord tests: model and JSON Schema must agree. Synthetic records only."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator, FormatChecker
from pydantic import ValidationError

from idem.common.observation import ObservationRecord

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "schemas" / "observation.schema.json"
SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
VALIDATOR = Draft202012Validator(SCHEMA, format_checker=FormatChecker())
PROBE_PATH = ROOT / "tests" / "data" / "schema_model_probe.json"
PROBE_RECORDS: list[dict[str, Any]] = json.loads(PROBE_PATH.read_text(encoding="utf-8"))["records"]


def valid_record() -> dict[str, Any]:
    return {
        "schema_version": "0.1.1",
        "observation_id": "obs-test-000001",
        "source_id": "file-camera-01",
        "source_type": "file",
        "timestamp": "2026-12-15T10:00:00+00:00",
        "ingested_at": "2026-12-15T10:00:01+00:00",
        "source_clock_offset_s": 0,
        "frame_ref": None,
        "face_crop_ref": None,
        "face_bbox": None,
        "quality": {
            "state": "usable",
            "score": 0.9,
            "face_size_px": [64, 64],
            "blur_score": None,
            "occlusion_score": None,
            "pose": None,
            "issues": [],
        },
        "model_version": "model-1.0.0",
        "model_versions": {"detector": "model-1.0.0", "embedder": "model-1.0.0"},
        "location_context": None,
        "provenance": {"adapter": "test-adapter", "is_stub": False, "data_origin": "development"},
    }


def stub_record() -> dict[str, Any]:
    record = valid_record()
    record["model_version"] = "stub-0.0.0"
    record["provenance"]["is_stub"] = True
    return record


def model_accepts(record: dict[str, Any]) -> bool:
    try:
        ObservationRecord.model_validate(record)
    except ValidationError:
        return False
    return True


def schema_accepts(record: dict[str, Any]) -> bool:
    return VALIDATOR.is_valid(record)


def _set(path: tuple[str, ...], value: Any) -> Callable[[dict[str, Any]], None]:
    def mutate(record: dict[str, Any]) -> None:
        target: Any = record
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return mutate


def _delete(*path: str) -> Callable[[dict[str, Any]], None]:
    def mutate(record: dict[str, Any]) -> None:
        target: Any = record
        for key in path[:-1]:
            target = target[key]
        del target[path[-1]]

    return mutate


def _compose(*mutators: Callable[[dict[str, Any]], None]) -> Callable[[dict[str, Any]], None]:
    def mutate(record: dict[str, Any]) -> None:
        for mutator in mutators:
            mutator(record)

    return mutate


VALID_MUTATIONS: list[tuple[str, Callable[[dict[str, Any]], None]]] = [
    ("base record", lambda record: None),
    ("stub record", lambda record: record.update(stub_record())),
    (
        "minimal optional fields",
        _compose(
            _delete("ingested_at"),
            _delete("source_clock_offset_s"),
            _delete("frame_ref"),
            _delete("face_crop_ref"),
            _delete("face_bbox"),
            _delete("model_versions"),
            _delete("location_context"),
        ),
    ),
    (
        "provenance defaults (adapter/data_origin omitted, is_stub false)",
        _set(("provenance",), {"is_stub": False}),
    ),
    (
        "stub version with provenance is_stub true and no adapter",
        _compose(
            _set(("model_version",), "stub-1.0.0"),
            _set(("provenance",), {"is_stub": True}),
        ),
    ),
    (
        "bbox pose location present",
        _compose(
            _set(("face_bbox",), {"x": 0, "y": 0, "width": 10.5, "height": 12}),
            _set(("quality", "pose"), {"yaw_deg": 0, "pitch_deg": -1.5, "roll_deg": 2}),
            _set(("quality", "issues"), ["too_small", "blurry"]),
            _set(("location_context",), {"zone": "zone-a", "heading_deg": 359.9}),
        ),
    ),
    ("negative clock offset", _set(("source_clock_offset_s",), -2.5)),
]

INVALID_MUTATIONS: list[tuple[str, Callable[[dict[str, Any]], None]]] = [
    ("bad timestamp", _set(("timestamp",), "not-a-date")),
    ("naive timestamp without timezone", _set(("timestamp",), "2026-12-15T10:00:00")),
    ("naive ingested_at without timezone", _set(("ingested_at",), "2026-12-15T10:00:01")),
    ("timestamp numeric", _set(("timestamp",), 1700000000)),
    ("missing provenance", _delete("provenance")),
    (
        "stub model_version without provenance",
        _compose(_set(("model_version",), "stub-0.0.0"), _delete("provenance")),
    ),
    (
        "stub model_version with provenance missing is_stub",
        _compose(
            _set(("model_version",), "stub-0.0.0"),
            _set(("provenance",), {"adapter": "test-adapter"}),
        ),
    ),
    (
        "is_stub true with non-stub model_version",
        _set(("provenance", "is_stub"), True),
    ),
    (
        "is_stub false with stub model_version",
        _compose(
            _set(("model_version",), "stub-0.0.0"),
            _set(("provenance", "is_stub"), False),
        ),
    ),
    ("unknown property", _set(("unexpected_field",), "x")),
    ("unknown quality property", _set(("quality", "unexpected_field"), "x")),
    ("quality score above 1", _set(("quality", "score"), 1.5)),
    ("quality score below 0", _set(("quality", "score"), -0.1)),
    ("missing required field", _delete("source_id")),
    ("missing required observation_id", _delete("observation_id")),
    ("missing required quality", _delete("quality")),
    ("missing quality score", _delete("quality", "score")),
    ("wrong schema_version", _set(("schema_version",), "0.1.0")),
    ("invalid source_type", _set(("source_type",), "satellite")),
    ("invalid quality state", _set(("quality", "state"), "bad")),
    ("duplicate quality issues", _set(("quality", "issues"), ["blurry", "blurry"])),
    ("invalid quality issue", _set(("quality", "issues"), ["unknown_issue"])),
    ("bad observation_id pattern", _set(("observation_id",), "obs id with spaces")),
    ("empty model_version", _set(("model_version",), "")),
    ("empty model_versions value", _set(("model_versions",), {"detector": ""})),
    ("face_size_px wrong length", _set(("quality", "face_size_px"), [64])),
    ("bbox width zero", _set(("face_bbox",), {"x": 0, "y": 0, "width": 0, "height": 5})),
    ("latitude out of range", _set(("location_context",), {"latitude": 91})),
    ("heading out of range", _set(("location_context",), {"heading_deg": 360})),
    ("invalid data_origin", _set(("provenance", "data_origin"), "other")),
]

ALL_MUTATIONS = VALID_MUTATIONS + INVALID_MUTATIONS


@pytest.mark.parametrize(
    ("name", "mutate"),
    ALL_MUTATIONS,
    ids=[case[0] for case in ALL_MUTATIONS],
)
def test_model_and_json_schema_agree(name: str, mutate: Callable[[dict[str, Any]], None]) -> None:
    record = valid_record()
    mutate(record)
    assert schema_accepts(record) == model_accepts(record), (
        f"{name}: schema_valid={schema_accepts(record)} model_valid={model_accepts(record)}"
    )


def test_valid_and_invalid_expectations() -> None:
    for name, mutate in VALID_MUTATIONS:
        record = valid_record()
        mutate(record)
        assert model_accepts(record), name
    for name, mutate in INVALID_MUTATIONS:
        record = valid_record()
        mutate(record)
        assert not model_accepts(record), name


@pytest.mark.parametrize(
    ("name", "mutate"),
    INVALID_MUTATIONS,
    ids=[case[0] for case in INVALID_MUTATIONS],
)
def test_invalid_record_rejected_by_model(
    name: str, mutate: Callable[[dict[str, Any]], None]
) -> None:
    record = valid_record()
    mutate(record)
    with pytest.raises(ValidationError):
        ObservationRecord.model_validate(record)


def test_model_roundtrip_validates_under_schema() -> None:
    for record in (valid_record(), stub_record()):
        model = ObservationRecord.model_validate(record)
        dumped = model.model_dump(mode="json")
        assert schema_accepts(dumped), dumped


def test_stub_flags_propagate() -> None:
    model = ObservationRecord.model_validate(stub_record())
    assert model.provenance.is_stub is True
    assert model.model_version == "stub-0.0.0"


def test_model_does_not_mutate_input() -> None:
    record = valid_record()
    original = copy.deepcopy(record)
    ObservationRecord.model_validate(record)
    assert record == original


@pytest.mark.parametrize("entry", PROBE_RECORDS, ids=[entry["id"] for entry in PROBE_RECORDS])
def test_schema_model_probe(entry: dict[str, Any]) -> None:
    record = entry["record"]
    schema_valid = schema_accepts(record)
    model_valid = model_accepts(record)
    if entry["expectation"] == "model_stricter":
        assert schema_valid is True, entry["label"]
        assert model_valid is False, entry["label"]
    else:
        assert schema_valid == model_valid, (
            f"{entry['id']} {entry['label']}: schema_valid={schema_valid} model_valid={model_valid}"
        )
        assert schema_valid is (entry["expectation"] == "accept"), entry["label"]


def test_schema_model_probe_coverage() -> None:
    assert len(PROBE_RECORDS) >= 40
    assert all(entry["label"] for entry in PROBE_RECORDS)
    categories = {entry["category"] for entry in PROBE_RECORDS}
    assert {
        "valid",
        "explicit_null",
        "coercion",
        "timestamp",
        "documented_exception",
    } <= categories
    exceptions = [entry for entry in PROBE_RECORDS if entry["expectation"] == "model_stricter"]
    assert len(exceptions) == 2
