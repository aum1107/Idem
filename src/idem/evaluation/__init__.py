"""Evaluation harness package (Phase 3 Step 5): FMR/FNMR over score pairs."""

from idem.evaluation.harness import (
    BANNER,
    DATA_ORIGINS,
    DATASET_REGISTER_IDS,
    PAIR_LABELS,
    REPORT_JSON_NAME,
    REPORT_MARKDOWN_NAME,
    TimestampClock,
    canonical_input_hash,
    evaluate_pairs,
    render_markdown,
    run_evaluation,
    write_report,
)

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
