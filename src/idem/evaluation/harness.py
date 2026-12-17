"""Evaluation harness skeleton (Phase 3 Step 5).

Computes FMR and FNMR for caller-supplied thresholds from labeled score pairs.
It never chooses or recommends a threshold, has no randomness, and labels
reports from stub or synthetic inputs "NOT EVIDENCE". Synthetic tests only in
Phase 3; no pipeline runner here (Step 6).
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import platform
import re
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import numpy as np

import idem
from idem.common.decision import EPS

TimestampClock = Callable[[], datetime]

DATA_ORIGINS: tuple[str, ...] = ("synthetic", "stub", "consented_test", "target_domain")
PAIR_LABELS: tuple[str, ...] = ("genuine", "impostor")
BANNER = "NOT EVIDENCE: stub or synthetic inputs"
# DS-nn ids defined in docs/04_dataset_register.md; tests check this list.
DATASET_REGISTER_IDS: tuple[str, ...] = ("DS-01", "DS-02", "DS-03", "DS-04", "DS-05", "DS-06")
REPORT_JSON_NAME = "report.json"
REPORT_MARKDOWN_NAME = "report.md"
_REGISTER_ID_PATTERN = re.compile(r"^DS-\d{2}$")


def _finite_score(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite real number in [-1, 1]")
    try:
        converted = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be a finite real number in [-1, 1]") from None
    if not math.isfinite(converted) or not -1.0 <= converted <= 1.0:
        raise ValueError(f"{name} must be a finite real number in [-1, 1]")
    return converted


def _normalize_pairs(pairs: object) -> list[tuple[float, str]]:
    if isinstance(pairs, (str, bytes, bytearray)) or not isinstance(pairs, Iterable):
        raise ValueError("pairs must be an iterable of (score, label) pairs")
    raw_pairs = list(pairs)
    if not raw_pairs:
        raise ValueError("at least one score pair is required")
    normalized: list[tuple[float, str]] = []
    for index, pair in enumerate(raw_pairs):
        if isinstance(pair, (str, bytes, bytearray)) or not isinstance(pair, (tuple, list)):
            raise ValueError(f"pair {index} must be a (score, label) pair")
        if len(pair) != 2:
            raise ValueError(f"pair {index} must be a (score, label) pair")
        score_raw, label = pair
        score = _finite_score(f"pair {index} score", score_raw)
        if not isinstance(label, str) or label not in PAIR_LABELS:
            raise ValueError(f'pair {index} label must be exactly "genuine" or "impostor"')
        normalized.append((score, label))
    return normalized


def _normalize_thresholds(thresholds: object) -> list[float]:
    if isinstance(thresholds, (str, bytes, bytearray)) or not isinstance(thresholds, Iterable):
        raise ValueError("thresholds must be a non-empty iterable of finite numbers in [-1, 1]")
    raw_thresholds = list(thresholds)
    if not raw_thresholds:
        raise ValueError("at least one threshold is required")
    return [
        _finite_score(f"threshold {index}", value) for index, value in enumerate(raw_thresholds)
    ]


def canonical_input_hash(pairs: Iterable[tuple[float, str]]) -> str:
    """SHA-256 of the canonical, sorted list of ``(repr(score), label)`` pairs."""
    canonical = sorted((repr(float(score)), label) for score, label in pairs)
    payload = json.dumps(canonical, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _is_accepted(score: float, threshold: float) -> bool:
    """Policy comparison: accept iff ``score >= threshold - EPS`` (D-11)."""
    return score >= threshold - EPS


def _metric(numerator: int, denominator: int) -> dict[str, int | float | None]:
    rate: float | None = None if denominator == 0 else numerator / denominator
    return {"numerator": numerator, "denominator": denominator, "rate": rate}


def _validate_register_id(value: object) -> str:
    if (
        not isinstance(value, str)
        or _REGISTER_ID_PATTERN.fullmatch(value) is None
        or value not in DATASET_REGISTER_IDS
    ):
        raise ValueError(
            "dataset_register_id must be a DS-nn id that exists in docs/04_dataset_register.md"
        )
    return value


def _normalize_config_identifiers(config_identifiers: object) -> dict[str, str] | None:
    if config_identifiers is None:
        return None
    if not isinstance(config_identifiers, Mapping):
        raise ValueError("config_identifiers must be a mapping of non-empty strings")
    normalized: dict[str, str] = {}
    for key, value in config_identifiers.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("config_identifiers keys must be non-empty strings")
        if not isinstance(value, str) or not value.strip():
            raise ValueError("config_identifiers values must be non-empty strings")
        normalized[key] = value
    return normalized


def _idem_version() -> str:
    try:
        return importlib_metadata.version("idem")
    except importlib_metadata.PackageNotFoundError:
        return idem.__version__


def evaluate_pairs(
    pairs: Iterable[tuple[float, str]],
    thresholds: Iterable[float],
    *,
    data_origin: str,
    dataset_register_id: str | None = None,
    config_identifiers: Mapping[str, str] | None = None,
    clock: TimestampClock | None = None,
) -> dict[str, Any]:
    """Return a deterministic report dict for labeled score pairs.

    ``data_origin`` is required. Origins ``consented_test`` and
    ``target_domain`` also require a valid ``dataset_register_id`` from
    docs/04. Origins ``synthetic`` and ``stub`` carry the ``BANNER``.
    """
    normalized_pairs = _normalize_pairs(pairs)
    normalized_thresholds = _normalize_thresholds(thresholds)

    if not isinstance(data_origin, str) or data_origin not in DATA_ORIGINS:
        raise ValueError(f"data_origin must be one of {', '.join(DATA_ORIGINS)}")
    if dataset_register_id is not None:
        _validate_register_id(dataset_register_id)
    if data_origin in ("consented_test", "target_domain") and dataset_register_id is None:
        raise ValueError(f"data_origin {data_origin!r} requires a dataset_register_id")

    resolved_config = _normalize_config_identifiers(config_identifiers)

    generated_at: str | None = None
    if clock is not None:
        if not callable(clock):
            raise TypeError("clock must be callable or None")
        stamp = clock()
        if not isinstance(stamp, datetime) or stamp.tzinfo is None or stamp.utcoffset() is None:
            raise ValueError("clock must return a timezone-aware datetime")
        generated_at = stamp.isoformat()

    genuine_scores = [score for score, label in normalized_pairs if label == "genuine"]
    impostor_scores = [score for score, label in normalized_pairs if label == "impostor"]
    results: list[dict[str, Any]] = []
    for threshold in normalized_thresholds:
        impostor_accepted = sum(1 for score in impostor_scores if _is_accepted(score, threshold))
        genuine_rejected = sum(1 for score in genuine_scores if not _is_accepted(score, threshold))
        results.append(
            {
                "threshold": threshold,
                "fmr": _metric(impostor_accepted, len(impostor_scores)),
                "fnmr": _metric(genuine_rejected, len(genuine_scores)),
            }
        )

    report: dict[str, Any] = {
        "data_origin": data_origin,
        "eps": EPS,
        "input_hash": canonical_input_hash(normalized_pairs),
        "pair_counts": {
            "genuine": len(genuine_scores),
            "impostor": len(impostor_scores),
        },
        "results": results,
        "thresholds": normalized_thresholds,
        "versions": {
            "idem": _idem_version(),
            "numpy": np.__version__,
            "python": platform.python_version(),
        },
    }
    if data_origin in ("synthetic", "stub"):
        report["banner"] = BANNER
    if dataset_register_id is not None:
        report["dataset_register_id"] = dataset_register_id
    if resolved_config is not None:
        report["config_identifiers"] = resolved_config
    if generated_at is not None:
        report["generated_at"] = generated_at
    return report


def _format_rate(value: object) -> str:
    if value is None:
        return "null"
    return repr(value)


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render a report dict as deterministic Markdown (LF line endings)."""
    lines: list[str] = ["# Evaluation report", ""]
    banner = report.get("banner")
    if banner is not None:
        lines.extend([str(banner), ""])

    lines.extend(["## Provenance", ""])
    lines.append(f"- data_origin: {report['data_origin']}")
    if "dataset_register_id" in report:
        lines.append(f"- dataset_register_id: {report['dataset_register_id']}")
    lines.append(f"- input_hash: {report['input_hash']}")
    if "generated_at" in report:
        lines.append(f"- generated_at: {report['generated_at']}")
    if "config_identifiers" in report:
        identifiers = report["config_identifiers"]
        rendered = ", ".join(f"{key}={identifiers[key]}" for key in sorted(identifiers))
        lines.append(f"- config_identifiers: {rendered}")
    lines.append("")

    counts = report["pair_counts"]
    lines.extend(["## Pair counts", ""])
    lines.append(f"- genuine: {counts['genuine']}")
    lines.append(f"- impostor: {counts['impostor']}")
    lines.append("")

    lines.extend(
        [
            "## Threshold results",
            "",
            "| threshold | fmr_numerator | fmr_denominator | fmr_rate | fnmr_numerator | "
            "fnmr_denominator | fnmr_rate |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for result in report["results"]:
        fmr = result["fmr"]
        fnmr = result["fnmr"]
        lines.append(
            "| "
            + " | ".join(
                [
                    repr(result["threshold"]),
                    str(fmr["numerator"]),
                    str(fmr["denominator"]),
                    _format_rate(fmr["rate"]),
                    str(fnmr["numerator"]),
                    str(fnmr["denominator"]),
                    _format_rate(fnmr["rate"]),
                ]
            )
            + " |"
        )
    lines.append("")

    versions = report["versions"]
    lines.extend(["## Parameters and versions", ""])
    lines.append(f"- eps: {repr(report['eps'])}")
    lines.append(f"- python: {versions['python']}")
    lines.append(f"- numpy: {versions['numpy']}")
    lines.append(f"- idem: {versions['idem']}")
    return "\n".join(lines) + "\n"


def write_report(report: Mapping[str, Any], output_dir: str | Path) -> tuple[Path, Path]:
    """Write ``report.json`` (sorted keys) and ``report.md`` with UTF-8 and LF."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / REPORT_JSON_NAME
    markdown_path = directory / REPORT_MARKDOWN_NAME
    json_text = (
        json.dumps(dict(report), sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    )
    with json_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json_text)
    with markdown_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(render_markdown(report))
    return json_path, markdown_path


def run_evaluation(
    pairs: Iterable[tuple[float, str]],
    thresholds: Iterable[float],
    *,
    output_dir: str | Path,
    data_origin: str,
    dataset_register_id: str | None = None,
    config_identifiers: Mapping[str, str] | None = None,
    clock: TimestampClock | None = None,
) -> dict[str, Any]:
    """Build the report and write it to ``output_dir``; return the report dict."""
    report = evaluate_pairs(
        pairs,
        thresholds,
        data_origin=data_origin,
        dataset_register_id=dataset_register_id,
        config_identifiers=config_identifiers,
        clock=clock,
    )
    write_report(report, output_dir)
    return report


__all__ = [
    "BANNER",
    "DATASET_REGISTER_IDS",
    "DATA_ORIGINS",
    "PAIR_LABELS",
    "REPORT_JSON_NAME",
    "REPORT_MARKDOWN_NAME",
    "TimestampClock",
    "canonical_input_hash",
    "evaluate_pairs",
    "render_markdown",
    "run_evaluation",
    "write_report",
]
