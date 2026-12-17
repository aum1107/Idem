"""Pure 1:N decision policy following docs/07_decision_policy.md.

No I/O, no model knowledge, no randomness, no clock. Rule order and reason
codes follow doc 07: R-1 insufficient, R-2 no candidates, R-3 invalid score,
R-4 below threshold, R-5 evidence conflict, R-6 close/tie/single candidate,
R-7 match, R-8 low-quality match. EPS = 1e-9 per D-11. An exact tie never
matches (D-13).

The 1:1 hostel verification policy (docs/07a) is NOT implemented here.
"""

from __future__ import annotations

import math
import numbers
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

    observation_id: str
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
    quality_state: str
    anomaly_event_ids: tuple[str, ...] = ()
    review_required: bool = False
    quality_warning: bool = False

    def __post_init__(self) -> None:
        if self.primary_outcome not in OUTCOMES:
            raise ValueError(f"unknown primary_outcome: {self.primary_outcome!r}")
        if self.reason_code not in REASON_CODES:
            raise ValueError(f"unknown reason_code: {self.reason_code!r}")
        if not isinstance(self.observation_id, str) or not self.observation_id.strip():
            raise ValueError("observation_id must be a non-empty string")
        if not isinstance(self.model_version, str) or not self.model_version.strip():
            raise ValueError("model_version must be a non-empty string")
        if self.primary_outcome == "match":
            if (
                not isinstance(self.candidate_identity_id, str)
                or not self.candidate_identity_id.strip()
            ):
                raise ValueError("match results require a non-empty candidate_identity_id")
        elif self.candidate_identity_id is not None:
            raise ValueError("candidate_identity_id is allowed only when outcome is match")


def _is_valid_score(score: object) -> bool:
    if isinstance(score, bool) or not isinstance(score, numbers.Real):
        return False
    try:
        value = float(score)
    except OverflowError:
        return False
    if not math.isfinite(value):
        return False
    return -1.0 <= value <= 1.0


def decide(
    quality_state: str,
    ranked_candidates: Sequence[Candidate],
    conflict: bool,
    config: PolicyConfig,
    *,
    observation_id: str,
    model_version: str,
) -> DecisionResult:
    """Apply the doc 07 1:N policy to one observation.

    Candidates are ranked internally, so caller order cannot change the result.
    ``observation_id`` and ``model_version`` are required provenance fields.
    Duplicate identity IDs raise ``ValueError``: the matcher must return one
    score per identity (doc 07 section 2).
    """
    if not isinstance(config, PolicyConfig):
        raise ConfigError(CONFIG_INVALID, "decide() requires a validated PolicyConfig")
    if not isinstance(observation_id, str):
        raise TypeError("observation_id must be a string")
    if not observation_id.strip():
        raise ValueError("observation_id must be a non-empty string")
    if not isinstance(model_version, str):
        raise TypeError("model_version must be a string")
    if not model_version.strip():
        raise ValueError("model_version must be a non-empty string")
    if quality_state not in VALID_QUALITY_STATES:
        raise ValueError(f"unknown quality_state: {quality_state!r}")
    if not isinstance(conflict, bool):
        raise TypeError("conflict must be a bool")

    candidates = list(ranked_candidates)
    identity_ids = [str(identity_id) for identity_id, _ in candidates]
    if len(set(identity_ids)) != len(identity_ids):
        duplicates = sorted(
            {identity_id for identity_id in identity_ids if identity_ids.count(identity_id) > 1}
        )
        raise ValueError(f"duplicate identity_id in candidates: {duplicates}")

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

    # R-5: own-evidence conflict, evaluated before the match and close rules.
    if conflict:
        return result("uncertain", "evidence_conflict", review_required=True, **evidence)

    # R-6: close candidates, exact tie (D-13), or single candidate without margin.
    if second_score is None:
        return result(
            "uncertain",
            "single_candidate_insufficient_margin",
            review_required=True,
            **evidence,
        )
    gap = top_score - second_score
    if gap <= EPS or gap < config.margin - EPS:
        return result("uncertain", "close_candidates", review_required=True, **evidence)

    # R-7 / R-8: match. Low quality keeps match with a warning (Option A, A-07).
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
    """Return a copy with anomaly event IDs merged and review_required=True.

    Merges with existing IDs in order and drops duplicates. Raises TypeError
    for str/bytes input or non-string IDs, ValueError for an empty collection
    or an empty/blank ID. Never changes ``primary_outcome`` or any other field
    (D-09).
    """
    if not isinstance(result, DecisionResult):
        raise TypeError("attach_anomaly() requires a DecisionResult")
    if isinstance(event_ids, (str, bytes)):
        raise TypeError("event_ids must be an iterable of IDs, not str or bytes")
    try:
        new_ids = list(event_ids)
    except TypeError as exc:
        raise TypeError("event_ids must be an iterable of event ID strings") from exc
    if not new_ids:
        raise ValueError("event_ids must not be empty")
    for event_id in new_ids:
        if not isinstance(event_id, str):
            raise TypeError("event IDs must be strings")
        if not event_id.strip():
            raise ValueError("event IDs must be non-empty strings")

    merged = list(result.anomaly_event_ids)
    seen = set(merged)
    for event_id in new_ids:
        if event_id not in seen:
            merged.append(event_id)
            seen.add(event_id)
    return replace(result, anomaly_event_ids=tuple(merged), review_required=True)
