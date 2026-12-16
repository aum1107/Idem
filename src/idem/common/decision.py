"""Pure 1:N decision policy following docs/07_decision_policy.md.

No I/O, no model knowledge, no randomness, no clock. Rule order and reason
codes follow doc 07: R-1 insufficient, R-2 no candidates, R-3 invalid score,
R-4 below threshold, R-5 evidence conflict, R-6 close/single candidate,
R-7 match, R-8 low-quality match. EPS = 1e-9 per D-11.

The 1:1 hostel verification policy (docs/07a) is NOT implemented here.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from idem.common.config import CONFIG_INVALID, ConfigError, PolicyConfig

EPS = 1e-9

Outcome = Literal["match", "no_match", "uncertain", "insufficient_quality"]
OUTCOMES: tuple[str, ...] = ("match", "no_match", "uncertain", "insufficient_quality")
VALID_QUALITY_STATES: tuple[str, ...] = ("usable", "low_quality", "insufficient")
REASON_CODES: tuple[str, ...] = (
    "low_quality_input",
    "no_candidates",
    "invalid_score",
    "below_threshold",
    "evidence_conflict",
    "close_candidates",
    "single_candidate_insufficient_margin",
    "clears_threshold_and_margin",
    "low_quality_match",
)

Candidate = tuple[str, float]


@dataclass(frozen=True)
class DecisionResult:
    """Result of the 1:N decision policy (doc 07 section 4)."""

    observation_id: str | None
    primary_outcome: Outcome
    reason_code: str
    candidate_identity_id: str | None
    top_score: float | None
    second_score: float | None
    margin_observed: float | None
    threshold_used: float
    margin_used: float
    calibration_id: str
    model_version: str | None
    quality_state: str
    anomaly_event_ids: tuple[str, ...] = ()
    review_required: bool = False
    quality_warning: bool = False


def _is_valid_score(score: object) -> bool:
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return False
    if not math.isfinite(score):
        return False
    return -1.0 <= score <= 1.0


def decide(
    quality_state: str,
    ranked_candidates: Sequence[Candidate],
    conflict: bool,
    config: PolicyConfig,
    *,
    observation_id: str | None = None,
    model_version: str | None = None,
) -> DecisionResult:
    """Apply the doc 07 1:N policy to one observation.

    Candidates are ranked internally, so caller order cannot change the result.
    ``observation_id`` and ``model_version`` are provenance pass-throughs only;
    they never affect the policy outcome.
    """
    if not isinstance(config, PolicyConfig):
        raise ConfigError(CONFIG_INVALID, "decide() requires a validated PolicyConfig")
    if quality_state not in VALID_QUALITY_STATES:
        raise ValueError(f"unknown quality_state: {quality_state!r}")
    if not isinstance(conflict, bool):
        raise TypeError("conflict must be a bool")

    def result(outcome: Outcome, reason_code: str, **fields: object) -> DecisionResult:
        values: dict[str, object] = {
            "observation_id": observation_id,
            "primary_outcome": outcome,
            "reason_code": reason_code,
            "candidate_identity_id": None,
            "top_score": None,
            "second_score": None,
            "margin_observed": None,
            "threshold_used": config.threshold,
            "margin_used": config.margin,
            "calibration_id": config.calibration_id,
            "model_version": model_version,
            "quality_state": quality_state,
            "anomaly_event_ids": (),
            "review_required": False,
            "quality_warning": False,
        }
        values.update(fields)
        return DecisionResult(**values)  # type: ignore[arg-type]

    # R-1: quality gate first, before any candidate or score is inspected.
    if quality_state == "insufficient":
        return result("insufficient_quality", "low_quality_input")

    candidates = list(ranked_candidates)

    # R-2: no candidates.
    if not candidates:
        return result("no_match", "no_candidates")

    # R-3: any score not finite or outside [-1, 1] fails closed.
    if any(not _is_valid_score(score) for _, score in candidates):
        return result("uncertain", "invalid_score", review_required=True)

    # Internal ranking: score descending, identity_id ascending as a deterministic tiebreak.
    ranked = sorted(
        ((str(identity_id), float(score)) for identity_id, score in candidates),
        key=lambda item: (-item[1], item[0]),
    )
    top_identity, top_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else None
    margin_observed = top_score - second_score if second_score is not None else None
    evidence: dict[str, object] = {
        "top_score": top_score,
        "second_score": second_score,
        "margin_observed": margin_observed,
    }

    # R-4: below threshold.
    if top_score < config.threshold - EPS:
        return result("no_match", "below_threshold", **evidence)

    # R-5: own-evidence conflict, evaluated before the match rule.
    if conflict:
        return result("uncertain", "evidence_conflict", review_required=True, **evidence)

    # R-6: close candidates or single candidate without margin.
    if second_score is None:
        return result(
            "uncertain",
            "single_candidate_insufficient_margin",
            review_required=True,
            **evidence,
        )
    if (top_score - second_score) < config.margin - EPS:
        return result("uncertain", "close_candidates", review_required=True, **evidence)

    # R-7 / R-8: match. Low quality keeps match with a warning (A-07).
    if quality_state == "low_quality":
        return result(
            "match",
            "low_quality_match",
            candidate_identity_id=top_identity,
            quality_warning=True,
            review_required=True,
            **evidence,
        )
    return result(
        "match",
        "clears_threshold_and_margin",
        candidate_identity_id=top_identity,
        **evidence,
    )


def attach_anomaly(result: DecisionResult, event_ids: Iterable[str]) -> DecisionResult:
    """Return a copy with anomaly event IDs set and review_required=True.

    Never changes ``primary_outcome`` or any other field (D-09).
    """
    if not isinstance(result, DecisionResult):
        raise TypeError("attach_anomaly() requires a DecisionResult")
    return replace(result, anomaly_event_ids=tuple(event_ids), review_required=True)
