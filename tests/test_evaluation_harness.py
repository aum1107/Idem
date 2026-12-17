"""Evaluation harness tests (Phase 3 Step 5). Synthetic score pairs only."""

from __future__ import annotations

import hashlib
import json
import platform
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import idem
from idem.common.decision import EPS
from idem.evaluation import (
    BANNER,
    DATA_ORIGINS,
    DATASET_REGISTER_IDS,
    evaluate_pairs,
    render_markdown,
    run_evaluation,
    write_report,
)

ROOT = Path(__file__).resolve().parents[1]
CLOCK_TIME = datetime(2026, 12, 17, 12, 0, 0, tzinfo=UTC)
FORBIDDEN_WORDS = ("accurate", "works", "real-time", "recommend")


def pairs_for_basic_rates() -> list[tuple[float, str]]:
    return [
        (0.9, "impostor"),
        (0.5, "impostor"),
        (0.1, "impostor"),
        (0.9, "genuine"),
        (0.5, "genuine"),
        (0.1, "genuine"),
    ]


def test_metrics_known_rates_include_numerator_and_denominator() -> None:
    report = evaluate_pairs(pairs_for_basic_rates(), [0.5], data_origin="synthetic")
    assert report["data_origin"] == "synthetic"
    assert report["pair_counts"] == {"genuine": 3, "impostor": 3}
    assert report["thresholds"] == [0.5]
    assert report["eps"] == EPS
    assert EPS == 1e-9
    digest = report["input_hash"]
    assert isinstance(digest, str)
    assert len(digest) == 64
    assert re.fullmatch(r"[0-9a-f]{64}", digest) is not None

    result = report["results"][0]
    assert result["threshold"] == 0.5
    # impostor accepted: 0.9 and 0.5 (>= 0.5 - EPS); 0.1 rejected -> 2/3.
    assert result["fmr"] == {"numerator": 2, "denominator": 3, "rate": 2 / 3}
    # genuine rejected: 0.1 (< 0.5 - EPS); 0.9 and 0.5 accepted -> 1/3.
    assert result["fnmr"] == {"numerator": 1, "denominator": 3, "rate": 1 / 3}

    assert set(report["versions"]) == {"python", "numpy", "idem"}
    assert report["versions"]["python"] == platform.python_version()
    assert report["versions"]["numpy"] == np.__version__
    assert report["versions"]["idem"] == idem.__version__


def test_threshold_boundary_uses_eps_and_is_inclusive() -> None:
    threshold = 0.5
    offsets = [0.0, -5e-10, -2e-9, 5e-10, 2e-9]
    pairs = [(threshold + offset, "impostor") for offset in offsets]
    pairs += [(threshold + offset, "genuine") for offset in offsets]
    report = evaluate_pairs(pairs, [threshold], data_origin="synthetic")
    result = report["results"][0]
    # Accepted: threshold, threshold - 5e-10, threshold + 5e-10, threshold + 2e-9.
    assert result["fmr"] == {"numerator": 4, "denominator": 5, "rate": 4 / 5}
    # Rejected: only threshold - 2e-9.
    assert result["fnmr"] == {"numerator": 1, "denominator": 5, "rate": 1 / 5}

    # A score exactly at threshold - EPS is accepted (inclusive comparison).
    boundary = evaluate_pairs(
        [(threshold - EPS, "impostor"), (threshold - EPS, "genuine")],
        [threshold],
        data_origin="synthetic",
    )
    boundary_result = boundary["results"][0]
    assert boundary_result["fmr"] == {"numerator": 1, "denominator": 1, "rate": 1.0}
    assert boundary_result["fnmr"] == {"numerator": 0, "denominator": 1, "rate": 0.0}


def test_decimal_representation_boundary_accepts_with_eps() -> None:
    threshold = 0.3
    above = 0.1 + 0.2
    below = 0.7 - 0.4
    assert above >= threshold
    assert below < threshold
    report = evaluate_pairs(
        [(above, "genuine"), (below, "impostor")], [threshold], data_origin="synthetic"
    )
    result = report["results"][0]
    # Both scores count as accepted with EPS: FMR 1/1, FNMR 0/1.
    assert result["fmr"] == {"numerator": 1, "denominator": 1, "rate": 1.0}
    assert result["fnmr"] == {"numerator": 0, "denominator": 1, "rate": 0.0}


def test_empty_classes_give_null_rates_not_zero(tmp_path: Path) -> None:
    only_genuine = evaluate_pairs(
        [(0.9, "genuine"), (0.1, "genuine")], [0.5], data_origin="synthetic"
    )
    result = only_genuine["results"][0]
    assert result["fmr"] == {"numerator": 0, "denominator": 0, "rate": None}
    assert result["fnmr"] == {"numerator": 1, "denominator": 2, "rate": 0.5}

    only_impostor = evaluate_pairs(
        [(0.9, "impostor"), (0.1, "impostor")], [0.5], data_origin="synthetic"
    )
    result = only_impostor["results"][0]
    assert result["fmr"] == {"numerator": 1, "denominator": 2, "rate": 0.5}
    assert result["fnmr"] == {"numerator": 0, "denominator": 0, "rate": None}

    json_path, md_path = write_report(only_genuine, tmp_path / "out")
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["results"][0]["fmr"]["rate"] is None
    raw_json = json_path.read_text(encoding="utf-8")
    assert '"rate": null' in raw_json
    markdown = md_path.read_text(encoding="utf-8")
    assert "null" in markdown


def test_input_hash_is_sha256_of_canonical_sorted_pairs() -> None:
    pairs = [(0.9, "genuine"), (0.5, "impostor"), (0.123456789, "genuine")]
    canonical = sorted((repr(float(score)), label) for score, label in pairs)
    payload = json.dumps(canonical, separators=(",", ":"), ensure_ascii=True)
    expected = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    report = evaluate_pairs(pairs, [0.5], data_origin="synthetic")
    assert report["input_hash"] == expected
    shuffled = evaluate_pairs(list(reversed(pairs)), [0.5], data_origin="synthetic")
    assert shuffled["input_hash"] == expected
    assert shuffled == report


def test_shuffle_invariance_and_byte_identical_reports(tmp_path: Path) -> None:
    pairs = [
        (0.91, "genuine"),
        (0.12, "impostor"),
        (0.53, "genuine"),
        (0.47, "impostor"),
        (0.77, "genuine"),
        (0.68, "impostor"),
        (0.31, "genuine"),
    ]
    thresholds = [0.2, 0.5, 0.8]
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    repeat_dir = tmp_path / "repeat"
    rotated = pairs[3:] + pairs[:3]
    assert rotated != pairs

    run_evaluation(pairs, thresholds, output_dir=first_dir, data_origin="synthetic")
    run_evaluation(
        list(reversed(pairs)), thresholds, output_dir=second_dir, data_origin="synthetic"
    )
    run_evaluation(rotated, thresholds, output_dir=second_dir, data_origin="synthetic")
    run_evaluation(pairs, thresholds, output_dir=repeat_dir, data_origin="synthetic")

    first_json = (first_dir / "report.json").read_bytes()
    second_json = (second_dir / "report.json").read_bytes()
    repeat_json = (repeat_dir / "report.json").read_bytes()
    assert first_json == second_json == repeat_json
    assert (first_dir / "report.md").read_bytes() == (second_dir / "report.md").read_bytes()
    assert (first_dir / "report.md").read_bytes() == (repeat_dir / "report.md").read_bytes()

    parsed = json.loads(first_json.decode("utf-8"))
    assert [result["threshold"] for result in parsed["results"]] == thresholds
    assert "generated_at" not in parsed


@pytest.mark.parametrize(
    "pairs",
    [
        [],
        "not-pairs",
        [(0.5, "Genuine")],
        [(0.5, "impostor ")],
        [(0.5, "unknown")],
        [(0.5, 1)],
        [(0.5,)],
        [(0.5, "genuine", 1)],
        [(float("nan"), "genuine")],
        [(float("inf"), "genuine")],
        [(float("-inf"), "genuine")],
        [(1.5, "genuine")],
        [(-1.5, "genuine")],
        [(True, "genuine")],
        [("0.5", "genuine")],
        [(10**400, "genuine")],
        [(None, "genuine")],
    ],
    ids=[
        "empty",
        "not-a-sequence",
        "label-case",
        "label-trailing-space",
        "label-unknown",
        "label-int",
        "pair-short",
        "pair-long",
        "nan",
        "inf",
        "neg-inf",
        "above-range",
        "below-range",
        "bool-score",
        "string-score",
        "overflow-score",
        "none-score",
    ],
)
def test_invalid_pairs_raise_value_error(pairs: Any) -> None:
    with pytest.raises(ValueError):
        evaluate_pairs(pairs, [0.5], data_origin="synthetic")


@pytest.mark.parametrize(
    "thresholds",
    [
        [],
        "not-thresholds",
        [float("nan")],
        [float("inf")],
        [float("-inf")],
        [1.5],
        [-1.5],
        [True],
        ["0.5"],
        [10**400],
        [None],
    ],
    ids=[
        "empty",
        "not-a-sequence",
        "nan",
        "inf",
        "neg-inf",
        "above-range",
        "below-range",
        "bool-threshold",
        "string-threshold",
        "overflow-threshold",
        "none-threshold",
    ],
)
def test_invalid_thresholds_raise_value_error(thresholds: Any) -> None:
    with pytest.raises(ValueError):
        evaluate_pairs([(0.5, "genuine")], thresholds, data_origin="synthetic")


def test_data_origin_is_required_and_validated() -> None:
    with pytest.raises(TypeError):
        evaluate_pairs([(0.5, "genuine")], [0.5])  # type: ignore[call-arg]
    for bad in ("", "development", "target_pilot", "operational", "unknown", "camera", None, 1):
        with pytest.raises(ValueError):
            evaluate_pairs([(0.5, "genuine")], [0.5], data_origin=bad)  # type: ignore[arg-type]
    assert DATA_ORIGINS == ("synthetic", "stub", "consented_test", "target_domain")


@pytest.mark.parametrize("origin", ["synthetic", "stub"])
def test_banner_present_for_synthetic_and_stub(tmp_path: Path, origin: str) -> None:
    report = evaluate_pairs([(0.5, "genuine")], [0.5], data_origin=origin)
    assert report["banner"] == BANNER
    assert BANNER == "NOT EVIDENCE: stub or synthetic inputs"
    assert "NOT EVIDENCE" in render_markdown(report)
    json_path, md_path = write_report(report, tmp_path / "out")
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["banner"] == BANNER
    assert BANNER in json_path.read_text(encoding="utf-8")
    assert BANNER in md_path.read_text(encoding="utf-8")


@pytest.mark.parametrize("origin", ["consented_test", "target_domain"])
def test_consented_and_target_origin_require_valid_dataset_register_id(
    tmp_path: Path, origin: str
) -> None:
    pairs = [(0.5, "genuine")]
    with pytest.raises(ValueError):
        evaluate_pairs(pairs, [0.5], data_origin=origin)
    for bad in ("DS-99", "DS-1", "G-01", "", "ds-02", 2, "DS-02 "):
        with pytest.raises(ValueError):
            evaluate_pairs(pairs, [0.5], data_origin=origin, dataset_register_id=bad)  # type: ignore[arg-type]
    report = evaluate_pairs(pairs, [0.5], data_origin=origin, dataset_register_id="DS-02")
    assert report["dataset_register_id"] == "DS-02"
    assert "banner" not in report
    json_path, md_path = write_report(report, tmp_path / "out")
    assert BANNER not in json_path.read_text(encoding="utf-8")
    assert BANNER not in md_path.read_text(encoding="utf-8")
    assert "banner" not in json.loads(json_path.read_text(encoding="utf-8"))

    synthetic = evaluate_pairs(pairs, [0.5], data_origin="synthetic", dataset_register_id="DS-02")
    assert synthetic["dataset_register_id"] == "DS-02"
    with pytest.raises(ValueError):
        evaluate_pairs(pairs, [0.5], data_origin="synthetic", dataset_register_id="DS-99")


def test_dataset_register_ids_match_docs_04() -> None:
    text = (ROOT / "docs" / "04_dataset_register.md").read_text(encoding="utf-8")
    ids = set(re.findall(r"^\|\s*(DS-\d{2})\s*\|", text, flags=re.MULTILINE))
    assert ids
    assert set(DATASET_REGISTER_IDS) == ids


def test_report_files_are_utf8_lf_with_sorted_json_keys(tmp_path: Path) -> None:
    out = tmp_path / "out"
    report = evaluate_pairs(
        pairs_for_basic_rates(),
        [0.5],
        data_origin="synthetic",
        config_identifiers={
            "calibration_id": "synthetic-cal-0001",
            "dataset_hash": "synthetic-hash-0001",
        },
    )
    json_path, md_path = write_report(report, out)
    assert json_path == out / "report.json"
    assert md_path == out / "report.md"

    raw_json = json_path.read_bytes()
    raw_md = md_path.read_bytes()
    assert b"\r" not in raw_json
    assert b"\r" not in raw_md
    assert raw_json.endswith(b"\n")
    assert raw_md.endswith(b"\n")
    text = raw_json.decode("utf-8")
    parsed = json.loads(text)
    assert (
        text
        == json.dumps(parsed, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    markdown = raw_md.decode("utf-8")
    assert report["input_hash"] in markdown
    assert "0.5" in markdown
    assert "calibration_id" in markdown
    assert "synthetic-cal-0001" in markdown
    assert "synthetic-hash-0001" in markdown


def test_config_identifiers_are_optional_and_validated() -> None:
    pairs = [(0.5, "genuine")]
    report = evaluate_pairs(pairs, [0.5], data_origin="synthetic")
    assert "config_identifiers" not in report
    supplied = evaluate_pairs(
        pairs,
        [0.5],
        data_origin="synthetic",
        config_identifiers={"calibration_id": "cal-1"},
    )
    assert supplied["config_identifiers"] == {"calibration_id": "cal-1"}
    for bad in ({"": "x"}, {"key": ""}, {"key": 1}, ["calibration_id"], "calibration_id"):
        with pytest.raises(ValueError):
            evaluate_pairs(
                pairs,
                [0.5],
                data_origin="synthetic",
                config_identifiers=bad,  # type: ignore[arg-type]
            )


def test_generated_at_present_only_when_clock_is_injected(tmp_path: Path) -> None:
    pairs = [(0.5, "genuine")]
    without = evaluate_pairs(pairs, [0.5], data_origin="synthetic")
    assert "generated_at" not in without
    json_path, md_path = write_report(without, tmp_path / "without")
    assert "generated_at" not in json_path.read_text(encoding="utf-8")
    assert "generated_at" not in md_path.read_text(encoding="utf-8")

    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    with_clock = run_evaluation(
        pairs, [0.5], output_dir=first_dir, data_origin="synthetic", clock=lambda: CLOCK_TIME
    )
    assert with_clock["generated_at"] == CLOCK_TIME.isoformat()
    assert CLOCK_TIME.isoformat() in (first_dir / "report.json").read_text(encoding="utf-8")
    assert CLOCK_TIME.isoformat() in (first_dir / "report.md").read_text(encoding="utf-8")
    run_evaluation(
        pairs, [0.5], output_dir=second_dir, data_origin="synthetic", clock=lambda: CLOCK_TIME
    )
    assert (first_dir / "report.json").read_bytes() == (second_dir / "report.json").read_bytes()
    assert (first_dir / "report.md").read_bytes() == (second_dir / "report.md").read_bytes()

    with pytest.raises(ValueError):
        evaluate_pairs(pairs, [0.5], data_origin="synthetic", clock=lambda: datetime(2026, 1, 1))
    with pytest.raises(TypeError):
        evaluate_pairs(pairs, [0.5], data_origin="synthetic", clock="not-callable")  # type: ignore[arg-type]


def test_harness_does_not_choose_or_recommend_a_threshold() -> None:
    report = evaluate_pairs(
        pairs_for_basic_rates(), [0.9, 0.1, 0.5], data_origin="synthetic", dataset_register_id=None
    )
    assert report["thresholds"] == [0.9, 0.1, 0.5]
    assert [result["threshold"] for result in report["results"]] == [0.9, 0.1, 0.5]
    expected_keys = {
        "data_origin",
        "banner",
        "eps",
        "input_hash",
        "pair_counts",
        "results",
        "thresholds",
        "versions",
    }
    assert set(report) == expected_keys
    for key in report:
        lowered = key.lower()
        assert "recommend" not in lowered
        assert "best" not in lowered
        assert "chosen" not in lowered
    for result in report["results"]:
        assert set(result) == {"threshold", "fmr", "fnmr"}


@pytest.mark.parametrize(
    ("origin", "register_id"),
    [
        ("synthetic", None),
        ("stub", None),
        ("consented_test", "DS-02"),
        ("target_domain", "DS-03"),
    ],
)
def test_report_text_contains_no_forbidden_words(origin: str, register_id: str | None) -> None:
    pairs = pairs_for_basic_rates()
    report = evaluate_pairs(
        pairs,
        [0.5],
        data_origin=origin,
        dataset_register_id=register_id,
        config_identifiers={"calibration_id": "cal-1"},
        clock=lambda: CLOCK_TIME,
    )
    json_text = json.dumps(report, sort_keys=True, indent=2, ensure_ascii=False).lower()
    markdown_text = render_markdown(report).lower()
    for word in FORBIDDEN_WORDS:
        assert word not in json_text, word
        assert word not in markdown_text, word
