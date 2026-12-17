"""Audit sink contract for the dashboard_audit package (Phase 3 Step 3)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from idem.common.decision import DecisionResult


@runtime_checkable
class AuditSink(Protocol):
    """Contract for an append-only audit sink of decision results.

    Inputs:
        One ``DecisionResult`` per ``write`` call.

    Outputs:
        A durable audit record with the result fields (one JSON line per
        result in the Phase 3 file sink); ``write`` returns None.

    Errors:
        ``TypeError`` for anything that is not a ``DecisionResult``;
        ``OSError`` when the caller-supplied output path cannot be written.

    Must not do:
        Must not modify the result or change its primary outcome, must not
        store raw frames, face crops or embedding vectors, must not decide or
        re-score, and must not merge anomaly logic into the policy. One write
        produces exactly one audit record.
    """

    def write(self, result: DecisionResult) -> None:
        """Append one decision result to the audit log; see the class contract."""
        ...
