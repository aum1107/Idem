"""Pure decision policy tests, parametrized from tests/data/policy_cases.json.

Synthetic identity IDs and scores only. No face images, no real identities.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from idem.common.config import CONFIG_INVALID, ConfigError, load_policy_config
from idem.common.decision import (
    EPS,
    OUTCOMES,
    REASON_CODES,
    DecisionResult,
    attach_anomaly,
    decide,
)

ROOT = Path(__file__).resolve().parents[1]
CASES_PATH = ROOT / "tests" / "data" / "policy_cases.json"
SOURCE_DIR = ROOT / "src"
CASES_DATA = json.loads(CASES_PATH.read_text(encoding="utf-8"))
CASES: list[dict[str, Any]] = CASES_DATA["cases"]
CONFIG_CASES: list[dict[str, Any]] = CASES_DATA["config_cases"]

ID_BY_RANK = ("anon-id-a", "anon-id-b", "anon-id-c", "anon-id-d")


def parse_score(value: Any) -> float:
    if isinstance(value, str):
        return {"NaN": float("nan"), "+inf": float("inf"), "-inf": float("-inf")}[value]
    return float(value)


def make_candidates(case: dict[str, Any]) -> list[tuple[str, float]]:
    return [(ID_BY_RANK[index], parse_score(score)) for index, score in enumerate(case["scores"])]


def make_config(case: dict[str, Any]):
    return load_policy_config(
        {
            "threshold": case["threshold"],
            "margin": case["margin"],
            "calibration_id": "synthetic-cal-0001",
            "dataset_hash": "synthetic-hash-0001",
        }
    )


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_policy_cases_match_doc07(case: dict[str, Any]) -> None:
    result = decide(
        case["quality_state"],
        make_candidates(case),
        case["conflict"],
        make_config(case),
        observation_id=f"obs-{case['id']}",
        model_version="stub-0.0.0",
    )
    assert result.primary_outcome == case["expected_outcome"]
    assert result.reason_code == case["expected_reason"]
    assert result.quality_warning is ("quality_warning" in case["expected_flags"])
    assert result.review_required is ("review_required" in case["expected_flags"])
    assert result.observation_id == f"obs-{case['id']}"
    assert result.model_version == "stub-0.0.0"
    assert result.quality_state == case["quality_state"]
    assert result.threshold_used == case["threshold"]
    assert result.margin_used == case["margin"]
    assert result.calibration_id == "synthetic-cal-0001"
    assert result.anomaly_event_ids == ()
    if result.primary_outcome == "match":
        assert result.candidate_identity_id == ID_BY_RANK[0]
    else:
        assert result.candidate_identity_id is None


def test_only_four_outcomes_exist() -> None:
    assert OUTCOMES == ("match", "no_match", "uncertain", "insufficient_quality")
    seen = {
        decide(
            case["quality_state"], make_candidates(case), case["conflict"], make_config(case)
        ).primary_outcome
        for case in CASES
    }
    assert seen == set(OUTCOMES)
    for case in CASES:
        assert case["expected_outcome"] in OUTCOMES


def test_every_rule_and_reason_code_is_hit() -> None:
    # Rule -> case coverage from docs/07 section 7:
    # R-1 TC-05/TC-15, R-2 TC-06, R-3 TC-19..TC-21, R-4 TC-02/TC-12,
    # R-5 TC-11, R-6 TC-03/TC-08/TC-18/TC-09, R-7 TC-01/TC-07/TC-13/TC-16/TC-17,
    # R-8 TC-10.
    expected_reasons = set(REASON_CODES)
    seen_reasons = {
        decide(
            case["quality_state"], make_candidates(case), case["conflict"], make_config(case)
        ).reason_code
        for case in CASES
    }
    assert seen_reasons == expected_reasons

    cases_by_id = {case["id"]: case for case in CASES}
    rule_cases = {
        "R-1": "TC-05",
        "R-2": "TC-06",
        "R-3": "TC-19",
        "R-4": "TC-02",
        "R-5": "TC-11",
        "R-6": "TC-03",
        "R-7": "TC-01",
        "R-8": "TC-10",
    }
    for rule, case_id in rule_cases.items():
        case = cases_by_id[case_id]
        result = decide(
            case["quality_state"], make_candidates(case), case["conflict"], make_config(case)
        )
        assert result.reason_code == case["expected_reason"], rule


@pytest.mark.parametrize(
    "case_id",
    ["TC-01", "TC-03", "TC-04", "TC-07", "TC-10", "TC-11", "TC-13", "TC-17"],
)
def test_caller_order_does_not_change_outcome(case_id: str) -> None:
    case = next(item for item in CASES if item["id"] == case_id)
    candidates = make_candidates(case)
    config = make_config(case)
    reference = decide(case["quality_state"], candidates, case["conflict"], config)
    for ordering in (list(reversed(candidates)), candidates[1:] + candidates[:1]):
        assert decide(case["quality_state"], ordering, case["conflict"], config) == reference


def test_tie_is_order_independent_and_never_matches() -> None:
    config = load_policy_config(
        {
            "threshold": 0.8,
            "margin": 0.1,
            "calibration_id": "synthetic-cal-0001",
            "dataset_hash": "synthetic-hash-0001",
        }
    )
    first = decide("usable", [("anon-id-b", 0.85), ("anon-id-a", 0.85)], False, config)
    second = decide("usable", [("anon-id-a", 0.85), ("anon-id-b", 0.85)], False, config)
    assert first == second
    assert first.primary_outcome == "uncertain"
    assert first.reason_code == "close_candidates"
    assert first.candidate_identity_id is None


def test_match_requires_both_threshold_and_margin_and_invalid_inputs_never_match() -> None:
    config = load_policy_config(
        {
            "threshold": 0.8,
            "margin": 0.1,
            "calibration_id": "synthetic-cal-0001",
            "dataset_hash": "synthetic-hash-0001",
        }
    )
    # Above threshold, margin too small.
    assert decide("usable", [("a", 0.95), ("b", 0.90)], False, config).primary_outcome == (
        "uncertain"
    )
    # Above threshold, single candidate.
    single = decide("usable", [("a", 0.99)], False, config)
    assert single.primary_outcome == "uncertain"
    assert single.reason_code == "single_candidate_insufficient_margin"
    # Tie, NaN, +inf, -inf and out-of-range scores never match.
    bad_candidates: list[list[tuple[str, float]]] = [
        [("a", 0.9), ("b", 0.9)],
        [("a", float("nan"))],
        [("a", float("inf"))],
        [("a", float("-inf"))],
        [("a", 1.0001)],
        [("a", -1.0001)],
    ]
    for candidates in bad_candidates:
        result = decide("usable", candidates, False, config)
        assert result.primary_outcome in ("uncertain", "no_match")
        assert result.primary_outcome != "match"
    # Margin boundary is inclusive with EPS (D-11).
    assert decide("usable", [("a", 0.9), ("b", 0.8)], False, config).primary_outcome == "match"
    assert decide("usable", [("a", 0.9), ("b", 0.800001)], False, config).primary_outcome == (
        "uncertain"
    )
    assert EPS == 1e-9
    # s1 == threshold is inclusive.
    assert decide("usable", [("a", 0.8), ("b", 0.5)], False, config).primary_outcome == "match"


def test_quality_checked_before_candidates() -> None:
    config = load_policy_config(
        {
            "threshold": 0.8,
            "margin": 0.1,
            "calibration_id": "synthetic-cal-0001",
            "dataset_hash": "synthetic-hash-0001",
        }
    )
    for candidates in ([], [("a", float("nan"))], [("a", 0.99), ("b", 0.1)]):
        result = decide("insufficient", candidates, True, config)
        assert result.primary_outcome == "insufficient_quality"
        assert result.reason_code == "low_quality_input"
        assert result.top_score is None
        assert result.threshold_used == 0.8


def test_conflict_evaluated_before_match_and_after_below_threshold() -> None:
    config = load_policy_config(
        {
            "threshold": 0.8,
            "margin": 0.1,
            "calibration_id": "synthetic-cal-0001",
            "dataset_hash": "synthetic-hash-0001",
        }
    )
    conflict_match = decide("usable", [("a", 0.9), ("b", 0.6)], True, config)
    assert conflict_match.primary_outcome == "uncertain"
    assert conflict_match.reason_code == "evidence_conflict"
    # R-4 below threshold runs before R-5 conflict.
    below = decide("usable", [("a", 0.79), ("b", 0.3)], True, config)
    assert below.primary_outcome == "no_match"
    assert below.reason_code == "below_threshold"


def test_anomaly_never_changes_primary_outcome() -> None:
    config = load_policy_config(
        {
            "threshold": 0.8,
            "margin": 0.1,
            "calibration_id": "synthetic-cal-0001",
            "dataset_hash": "synthetic-hash-0001",
        }
    )
    base = decide("usable", [("a", 0.9), ("b", 0.6)], False, config)
    assert base.primary_outcome == "match"
    assert base.review_required is False
    flagged = attach_anomaly(base, ["AN-event-0001", "AN-event-0002"])
    assert isinstance(flagged, DecisionResult)
    assert flagged is not base
    assert flagged.primary_outcome == base.primary_outcome
    assert flagged.reason_code == base.reason_code
    assert flagged.candidate_identity_id == base.candidate_identity_id
    assert flagged.anomaly_event_ids == ("AN-event-0001", "AN-event-0002")
    assert flagged.review_required is True
    # Original result is unchanged.
    assert base.anomaly_event_ids == ()
    assert base.review_required is False
    # Also on non-match outcomes.
    insufficient = decide("insufficient", [], False, config)
    assert attach_anomaly(insufficient, ["AN-event-0003"]).primary_outcome == "insufficient_quality"


def test_decide_rejects_bad_config_and_quality_state() -> None:
    with pytest.raises(ConfigError) as exc_info:
        decide("usable", [("a", 0.9), ("b", 0.6)], False, None)  # type: ignore[arg-type]
    assert exc_info.value.reason_code == CONFIG_INVALID
    config = load_policy_config(
        {
            "threshold": 0.8,
            "margin": 0.1,
            "calibration_id": "synthetic-cal-0001",
            "dataset_hash": "synthetic-hash-0001",
        }
    )
    with pytest.raises(ValueError):
        decide("bad_state", [], False, config)


def _is_number(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    )


def test_no_hardcoded_threshold_or_margin_in_src() -> None:
    """Invariant 5: no numeric literal assigned to a name or keyword default
    containing 'threshold' or 'margin' anywhere under src/."""
    offenders: list[str] = []
    for path in sorted(SOURCE_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                targets = [t for t in node.targets if isinstance(t, ast.Name)]
                if _is_number(node.value) and any(
                    "threshold" in t.id.lower() or "margin" in t.id.lower() for t in targets
                ):
                    offenders.append(f"{path}:{node.lineno}")
            elif isinstance(node, ast.AnnAssign):
                if (
                    isinstance(node.target, ast.Name)
                    and _is_number(node.value)
                    and (
                        "threshold" in node.target.id.lower() or "margin" in node.target.id.lower()
                    )
                ):
                    offenders.append(f"{path}:{node.lineno}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = node.args
                positional = args.posonlyargs + args.args
                pairs = list(zip(positional, args.defaults, strict=False))
                pairs += [
                    (arg, default)
                    for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=False)
                    if default is not None
                ]
                for arg, default in pairs:
                    if _is_number(default) and (
                        "threshold" in arg.arg.lower() or "margin" in arg.arg.lower()
                    ):
                        offenders.append(f"{path}:{default.lineno}")
    assert offenders == []
