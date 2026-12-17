"""Pure decision policy tests, parametrized from tests/data/policy_cases.json.

Synthetic identity IDs and scores only. No face images, no real identities.
"""

from __future__ import annotations

import ast
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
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
            case["quality_state"], make_candidates(case), case["conflict"], make_config(case), **OBS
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
            case["quality_state"], make_candidates(case), case["conflict"], make_config(case), **OBS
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
            case["quality_state"], make_candidates(case), case["conflict"], make_config(case), **OBS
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
    reference = decide(case["quality_state"], candidates, case["conflict"], config, **OBS)
    for ordering in (list(reversed(candidates)), candidates[1:] + candidates[:1]):
        assert decide(case["quality_state"], ordering, case["conflict"], config, **OBS) == reference


def test_tie_is_order_independent_and_never_matches() -> None:
    config = load_policy_config(
        {
            "threshold": 0.8,
            "margin": 0.1,
            "calibration_id": "synthetic-cal-0001",
            "dataset_hash": "synthetic-hash-0001",
        }
    )
    first = decide("usable", [("anon-id-b", 0.85), ("anon-id-a", 0.85)], False, config, **OBS)
    second = decide("usable", [("anon-id-a", 0.85), ("anon-id-b", 0.85)], False, config, **OBS)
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
    assert decide("usable", [("a", 0.95), ("b", 0.90)], False, config, **OBS).primary_outcome == (
        "uncertain"
    )
    # Above threshold, single candidate.
    single = decide("usable", [("a", 0.99)], False, config, **OBS)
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
        result = decide("usable", candidates, False, config, **OBS)
        assert result.primary_outcome in ("uncertain", "no_match")
        assert result.primary_outcome != "match"
    # Margin boundary is inclusive with EPS (D-11).
    assert (
        decide("usable", [("a", 0.9), ("b", 0.8)], False, config, **OBS).primary_outcome == "match"
    )
    assert (
        decide("usable", [("a", 0.9), ("b", 0.800001)], False, config, **OBS).primary_outcome
        == "uncertain"
    )
    assert EPS == 1e-9
    # s1 == threshold is inclusive.
    assert (
        decide("usable", [("a", 0.8), ("b", 0.5)], False, config, **OBS).primary_outcome == "match"
    )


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
        result = decide("insufficient", candidates, True, config, **OBS)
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
    conflict_match = decide("usable", [("a", 0.9), ("b", 0.6)], True, config, **OBS)
    assert conflict_match.primary_outcome == "uncertain"
    assert conflict_match.reason_code == "evidence_conflict"
    # R-4 below threshold runs before R-5 conflict.
    below = decide("usable", [("a", 0.79), ("b", 0.3)], True, config, **OBS)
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
    base = decide("usable", [("a", 0.9), ("b", 0.6)], False, config, **OBS)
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
    insufficient = decide("insufficient", [], False, config, **OBS)
    assert attach_anomaly(insufficient, ["AN-event-0003"]).primary_outcome == "insufficient_quality"


def test_decide_rejects_bad_config_and_quality_state() -> None:
    with pytest.raises(ConfigError) as exc_info:
        decide("usable", [("a", 0.9), ("b", 0.6)], False, None, **OBS)  # type: ignore[arg-type]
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
        decide("bad_state", [], False, config, **OBS)


def _mentions_threshold_or_margin(name: str) -> bool:
    lowered = name.lower()
    return "threshold" in lowered or "margin" in lowered


def _is_numeric_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        node = node.operand
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    )


def _has_numeric_literal(node: ast.AST) -> bool:
    if _is_numeric_literal(node):
        return True
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return any(_has_numeric_literal(element) for element in node.elts)
    return False


def _assignment_names(target: ast.AST) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        names: list[str] = []
        for element in target.elts:
            names.extend(_assignment_names(element))
        return names
    return []


def find_hardcoded_literals(source: str, filename: str = "<string>") -> list[int]:
    """Return line numbers of numeric literals tied to a threshold/margin name or key.

    Covers plain, annotated and augmented assignment; tuple/list assignment
    targets; function defaults (positional and keyword-only); call keyword
    arguments; dict literals with string keys; list/tuple/set values assigned
    to such names; and negative literals (UnaryOp on a numeric Constant).
    Inline comparisons such as ``if score < 0.8:`` cannot be found by this AST
    scan; the varied-config cases in doc 07 section 7 and
    tests/data/policy_cases.json cover them.
    """
    tree = ast.parse(source, filename=filename)
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            names = [name for target in node.targets for name in _assignment_names(target)]
            if any(_mentions_threshold_or_margin(name) for name in names) and (
                _has_numeric_literal(node.value)
            ):
                lines.add(node.lineno)
        elif isinstance(node, ast.AnnAssign):
            if (
                isinstance(node.target, ast.Name)
                and _mentions_threshold_or_margin(node.target.id)
                and node.value is not None
                and _has_numeric_literal(node.value)
            ):
                lines.add(node.lineno)
        elif isinstance(node, ast.AugAssign):
            if (
                isinstance(node.target, ast.Name)
                and _mentions_threshold_or_margin(node.target.id)
                and _has_numeric_literal(node.value)
            ):
                lines.add(node.lineno)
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
                if _mentions_threshold_or_margin(arg.arg) and _has_numeric_literal(default):
                    lines.add(default.lineno)
        elif isinstance(node, ast.Call):
            for keyword in node.keywords:
                if (
                    keyword.arg is not None
                    and _mentions_threshold_or_margin(keyword.arg)
                    and _has_numeric_literal(keyword.value)
                ):
                    lines.add(keyword.value.lineno)
        elif isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=False):
                if (
                    isinstance(key, ast.Constant)
                    and isinstance(key.value, str)
                    and _mentions_threshold_or_margin(key.value)
                    and _has_numeric_literal(value)
                ):
                    lines.add(key.lineno or node.lineno)
    return sorted(lines)


HARDCODED_EXAMPLES: list[tuple[str, str]] = [
    ("plain assignment", "threshold = 0.8"),
    ("negative literal", "margin = -0.1"),
    ("annotated assignment", "threshold: float = 0.8"),
    ("augmented assignment", "margin += 0.05"),
    ("augmented negative", "threshold -= -0.05"),
    ("tuple assignment targets", "threshold, other = 0.8, 1"),
    ("list assignment targets", "[threshold, margin] = [0.8, 0.1]"),
    ("positional function default", "def policy(threshold=0.8):\n    return threshold"),
    ("keyword-only function default", "def policy(*, margin=0.1):\n    return margin"),
    ("call keyword argument", "load_policy_config(threshold=0.8)"),
    ("call keyword negative", "load_policy_config(margin=-0.1)"),
    ("dict literal threshold key", "config = {'threshold': 0.8}"),
    ("dict literal margin key", "config = {'min_margin': -0.1}"),
    ("list assigned to threshold name", "thresholds = [0.8, 0.9]"),
    ("tuple assigned to margin name", "margins = (0.1,)"),
    ("set assigned to margin name", "margins = {0.1}"),
    ("nested negative in list", "thresholds = [-0.5]"),
    ("uppercase name", "THRESHOLD = 0.5"),
]

CLEAN_EXAMPLES: list[str] = [
    "threshold = compute_threshold()",
    "margin = config.margin",
    "threshold = threshold - EPS",
    "other = 0.8",
    "config = {'other': 0.8}",
    "def policy(other=0.8):\n    return other",
    "load_policy_config(other=0.8)",
    "thresholds = []",
    "margins = ()",
    "margins = set()",
]


@pytest.mark.parametrize(
    ("name", "source"), HARDCODED_EXAMPLES, ids=[n for n, _ in HARDCODED_EXAMPLES]
)
def test_hardcoded_literal_scanner_reports_offending_forms(name: str, source: str) -> None:
    assert find_hardcoded_literals(source) != [], name


@pytest.mark.parametrize("source", CLEAN_EXAMPLES, ids=CLEAN_EXAMPLES)
def test_hardcoded_literal_scanner_accepts_clean_code(source: str) -> None:
    assert find_hardcoded_literals(source) == [], source


def test_no_hardcoded_threshold_or_margin_in_src() -> None:
    """Invariant 5: no numeric literal tied to a name or key containing
    'threshold' or 'margin' anywhere under src/."""
    offenders: list[str] = []
    for path in sorted(SOURCE_DIR.rglob("*.py")):
        lines = find_hardcoded_literals(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(ROOT).as_posix()
        offenders.extend(f"{rel}:{line}" for line in lines)
    assert offenders == []


OBS = {"observation_id": "obs-test-0001", "model_version": "stub-0.0.0"}


def config_for(threshold: Any = 0.8, margin: Any = 0.1):
    return load_policy_config(
        {
            "threshold": threshold,
            "margin": margin,
            "calibration_id": "synthetic-cal-0001",
            "dataset_hash": "synthetic-hash-0001",
        }
    )


# F1: numeric scores and config values accept any real number, not only int/float.
def test_config_numeric_types_accepted_and_identical() -> None:
    configs = [
        config_for(threshold, margin)
        for threshold, margin in (
            (1, 1),
            (1.0, 1.0),
            (np.float32(1.0), np.float32(1.0)),
            (np.float64(1.0), np.float64(1.0)),
        )
    ]
    assert all(config == configs[0] for config in configs)
    assert configs[0].threshold == 1.0
    assert configs[0].margin == 1.0


def test_score_numeric_types_accepted_and_identical() -> None:
    config = config_for(0.5, 0.25)
    score_pairs = [
        (1, 0),
        (1.0, 0.0),
        (np.float32(1.0), np.float32(0.0)),
        (np.float64(1.0), np.float64(0.0)),
    ]
    results = [
        decide("usable", [("anon-id-a", top), ("anon-id-b", second)], False, config, **OBS)
        for top, second in score_pairs
    ]
    assert all(result == results[0] for result in results)
    assert results[0].primary_outcome == "match"
    assert results[0].top_score == 1.0
    assert results[0].second_score == 0.0


@pytest.mark.parametrize("bad", [True, False, np.bool_(True), np.bool_(False)])
def test_bool_scores_fail_closed(bad: Any) -> None:
    result = decide("usable", [("anon-id-a", bad), ("anon-id-b", 0.1)], False, config_for(), **OBS)
    assert result.primary_outcome == "uncertain"
    assert result.reason_code == "invalid_score"


@pytest.mark.parametrize(
    "bad",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        np.float32("nan"),
        np.float32("inf"),
        1.5,
        -1.5,
        10**400,
        -(10**400),
    ],
)
def test_non_finite_and_out_of_range_scores_fail_closed(bad: Any) -> None:
    result = decide("usable", [("anon-id-a", bad), ("anon-id-b", 0.1)], False, config_for(), **OBS)
    assert result.reason_code == "invalid_score"
    assert result.primary_outcome == "uncertain"
    assert result.review_required is True


# F2: ties never match, even when margin is 0.
def test_exact_tie_never_matches_even_with_margin_zero() -> None:
    config = config_for(0.8, 0.0)
    for scores in ((0.9, 0.9), (0.9, 0.9 - 1e-12), (0.9, 0.9 + 1e-12)):
        result = decide(
            "usable",
            [("anon-id-a", scores[0]), ("anon-id-b", scores[1])],
            False,
            config,
            **OBS,
        )
        assert result.primary_outcome == "uncertain"
        assert result.reason_code == "close_candidates"
        assert result.candidate_identity_id is None


def test_margin_zero_allows_non_tie_match() -> None:
    result = decide(
        "usable", [("anon-id-a", 0.9), ("anon-id-b", 0.89)], False, config_for(0.8, 0.0), **OBS
    )
    assert result.primary_outcome == "match"
    assert result.reason_code == "clears_threshold_and_margin"


# F4: required provenance and DecisionResult invariants.
def test_decide_requires_observation_id_and_model_version() -> None:
    config = config_for()
    candidates = [("anon-id-a", 0.9), ("anon-id-b", 0.6)]
    with pytest.raises(TypeError):
        decide("usable", candidates, False, config)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        decide("usable", candidates, False, config, observation_id="obs-1")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        decide("usable", candidates, False, config, model_version="stub-0.0.0")  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"observation_id": "", "model_version": "stub-0.0.0"},
        {"observation_id": "   ", "model_version": "stub-0.0.0"},
        {"observation_id": "obs-1", "model_version": ""},
        {"observation_id": "obs-1", "model_version": "   "},
        {"observation_id": 123, "model_version": "stub-0.0.0"},
        {"observation_id": "obs-1", "model_version": 123},
    ],
)
def test_decide_rejects_empty_or_non_string_provenance(kwargs: dict[str, Any]) -> None:
    with pytest.raises((TypeError, ValueError)):
        decide("usable", [("anon-id-a", 0.9), ("anon-id-b", 0.6)], False, config_for(), **kwargs)


def test_decision_result_post_init_validation() -> None:
    matched = decide("usable", [("anon-id-a", 0.9), ("anon-id-b", 0.6)], False, config_for(), **OBS)
    uncertain = decide(
        "usable", [("anon-id-a", 0.9), ("anon-id-b", 0.89)], False, config_for(), **OBS
    )
    bad_changes = [
        {"primary_outcome": "anomaly"},
        {"reason_code": "made_up"},
        {"observation_id": ""},
        {"observation_id": "   "},
        {"model_version": ""},
        {"candidate_identity_id": None},
        {"candidate_identity_id": ""},
    ]
    for changes in bad_changes:
        with pytest.raises(ValueError):
            replace(matched, **changes)
    # candidate_identity_id must be None when outcome is not match.
    with pytest.raises(ValueError):
        replace(uncertain, candidate_identity_id="anon-id-a")
    with pytest.raises(ValueError):
        replace(matched, primary_outcome="uncertain")


# F5: attach_anomaly validation and merging.
def test_attach_anomaly_validates_and_merges_event_ids() -> None:
    base = decide("usable", [("anon-id-a", 0.9), ("anon-id-b", 0.6)], False, config_for(), **OBS)
    for bad in ("AN-event-0001", b"AN-event-0001"):
        with pytest.raises(TypeError):
            attach_anomaly(base, bad)  # type: ignore[arg-type]
    for empty in ([], (), set(), (item for item in [])):
        with pytest.raises(ValueError):
            attach_anomaly(base, empty)
    for bad_ids in ([""], ["   "], ["AN-event-0001", ""]):
        with pytest.raises(ValueError):
            attach_anomaly(base, bad_ids)

    first = attach_anomaly(base, ["AN-event-0001", "AN-event-0002"])
    second = attach_anomaly(first, ["AN-event-0002", "AN-event-0003", "AN-event-0001"])
    assert second.anomaly_event_ids == (
        "AN-event-0001",
        "AN-event-0002",
        "AN-event-0003",
    )
    assert second.primary_outcome == base.primary_outcome
    assert second is not first
    assert first.anomaly_event_ids == ("AN-event-0001", "AN-event-0002")
    assert base.anomaly_event_ids == ()


# F6: duplicate identities are rejected.
def test_duplicate_identity_ids_raise_value_error() -> None:
    config = config_for()
    duplicate_sets = [
        [("anon-id-a", 0.9), ("anon-id-a", 0.6)],
        [("anon-id-a", 0.9), ("anon-id-b", 0.5), ("anon-id-a", 0.4)],
    ]
    for candidates in duplicate_sets:
        with pytest.raises(ValueError):
            decide("usable", candidates, False, config, **OBS)
