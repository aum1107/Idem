# 07 — Decision Policy (1:N Re-identification)

**Scope:** 1:N re-identification only: one observation is matched against a gallery of candidate identities. The 1:1 hostel verification path is separate — see `07a_verification_policy_1to1.md`.
**Traceability:** BP §03, §05, §07. **Design assumptions D-09 and D-11 (approved/recorded).**
**Status:** policy design; thresholds are NOT calibrated yet. No numbers below are performance claims.

## 1. Primary outcome vs anomaly flag

The blueprint's decision model lists match, no-match, uncertain, anomaly. We model them as:

| Layer | Values | Meaning |
|---|---|---|
| **Primary outcome** (per observation, from decision policy) | `match`, `no_match`, `uncertain`, `insufficient_quality` | What the matcher can conclude about this observation |
| **Anomaly flag** (separate detector across observations) | none, or one/more anomaly events | A pattern that needs human review |

**D-09:** Anomaly is a detector working across observations, not a fourth result next to match/no-match/uncertain. One observation can be a clean `match` and still be part of an anomaly event (e.g., same identity in two places at once). An anomaly never changes the primary outcome and is never proof of wrongdoing — it is a review signal.

## 2. Inputs

| Input | Source | Notes |
|---|---|---|
| `quality.state` | Observation | `insufficient` stops matching; `low_quality` may still match if policy allows, but is flagged |
| Ranked candidates `[(identity_id, similarity)]` | Matcher | Similarity only; **not a probability**. After computing cosine similarity in float64, the matcher clamps to `[-1.0, 1.0]` (for example `np.clip`); it never rescales. Every score must be finite and in `[-1, 1]`. The matcher must return **one score per identity** (aggregate templates upstream); duplicate `identity_id` values raise `ValueError` in `decide()`. The matcher raises `ValueError` if any gallery template's `embedding.model_version` differs from the query's, if dimensions differ, or if `gallery.purpose` is not `reid` (D-14). The hostel gallery is docs-only in Phase 3 |
| `threshold` | Calibration config | Calibrated on representative validation data. No default value is claimed |
| `margin` | Calibration config | Minimum gap between best and second-best candidate |
| `min_candidates` / gallery size | Config | Edge case: gallery has 0 or 1 candidate |
| Evidence-conflict flag | Observation's own evidence (quality gate / detector stage) | Internal to one observation only; see R-5 |

Threshold and margin are config values with a `calibration_id` and dataset hash. Hard-coded numbers in code are a defect. Missing or invalid configuration **raises `ConfigError` at config load time** (reason codes `config_missing` / `config_invalid`; D-11). It never becomes a per-person outcome (TC-14).

## 3. Rules (evaluated in order)

The evidence-conflict rule (R-5) is evaluated **before** the match rule (R-7). It covers conflicts inside a single observation's own evidence only. Cross-observation conflicts belong to the anomaly layer (`08_anomaly_rules.md`) and never change a primary outcome (D-09).

| Step | Condition | Primary outcome | Reason code |
|---|---|---|---|
| R-1 | `quality.state == "insufficient"` | `insufficient_quality` | `low_quality_input` |
| R-2 | No candidates (empty gallery / no eligible identity) | `no_match` | `no_candidates` |
| R-3 | Any candidate similarity is not finite or is outside `[-1, 1]` (NaN, ±inf, out of range) | `uncertain` (fail closed) | `invalid_score` |
| R-4 | Best similarity < `threshold − EPS` | `no_match` | `below_threshold` |
| R-5 | The observation's own evidence conflicts (e.g., detector disagreement on the same face, contradictory metadata in the record) | `uncertain` | `evidence_conflict` |
| R-6 | Best similarity ≥ `threshold − EPS` AND (no second candidate OR `s1 − s2 ≤ EPS` OR `s1 − s2 < margin − EPS`) | `uncertain` | `close_candidates` (or `single_candidate_insufficient_margin` when the gallery has one candidate — **TO CONFIRM** whether a lone candidate needs a margin at all; default: still require margin, so a lone candidate is `uncertain`). An exact tie (`|s1 − s2| ≤ EPS`) never matches, even when `margin` is 0 (D-13) |
| R-7 | Best similarity ≥ `threshold − EPS` AND `s1 − s2 > EPS` AND `s1 − s2 ≥ margin − EPS` | `match` | `clears_threshold_and_margin` |
| R-8 | `quality.state == "low_quality"` and R-1..R-7 would give `match` | Option A only in Phase 3: keep `match` with `quality_warning` flag. Option B (downgrade to `uncertain`) and the config switch are deferred (**TO CONFIRM**, G-10; **ASSUMPTION A-07**) | `low_quality_match` |

**Never:** pick a winner just because one score is marginally higher (R-6), and never match on an exact tie (`|s1 − s2| ≤ EPS`) even when `margin` is 0 (D-13). Never output a match without both threshold and margin. Never let a cross-observation signal change the primary outcome (D-09).

## 4. Output shape (planned)

| Field | Description |
|---|---|
| `observation_id` | Links to observation |
| `primary_outcome` | One of the four values |
| `reason_code` | Machine-readable rule code: `low_quality_input`, `no_candidates`, `invalid_score`, `below_threshold`, `evidence_conflict`, `close_candidates`, `single_candidate_insufficient_margin`, `clears_threshold_and_margin`, `low_quality_match`. `config_missing` and `config_invalid` belong to `ConfigError` at load time, not to a `DecisionResult` |
| `candidate_identity_id`, `top_score`, `second_score`, `margin_observed` | Evidence (null where not applicable) |
| `threshold_used`, `margin_used`, `calibration_id` | Reproducibility |
| `model_version` | Propagated from observation |
| `quality_state` | Propagated |
| `quality_warning` | true when R-8 keeps a low-quality `match` |
| `anomaly_event_ids` | Filled by anomaly layer, not decision policy |
| `review_required` | true for `uncertain`, anomalies, and configured low-quality matches |

**Audit record (D-15):** `AuditSink.write` takes a frozen `AuditEvent`, not a bare `DecisionResult`; it raises `TypeError` for any other object. `AuditEvent` carries `observation_id`, `source_id`, `source_type`, `timestamp`, `ingested_at`, quality state and score, per-component versions (`detector_version`, `quality_gate_version`, `embedder_version`), `is_stub`, the `DecisionResult` fields above, and `not_evidence`. `not_evidence` must be true whenever `is_stub` is true. `is_stub` must equal whether any component or model version starts with `stub-`, and `model_version` must equal `embedder_version` (D-15, H1). It must not contain raw frames, face crops, embedding vectors or `frame_ref`. In Phase 3, the JSONL file sink accepts synthetic stub events only and raises `ValueError` for `is_stub` False (D-16).

## 5. Margin logic and boundary comparisons

- Let `s1 ≥ s2 ≥ …` be candidate similarities. Every score must be **finite and in `[-1, 1]`**. A NaN, infinite or out-of-range score fails closed (R-3: `uncertain`, `invalid_score`). Config values (`threshold`, `margin`) must be finite; `threshold ∈ [-1, 1]`; `margin ≥ 0`; `calibration_id` and `dataset_hash` must be non-empty. A missing or invalid config raises `ConfigError` at load time (reason code `config_missing` or `config_invalid`), never a decision result (D-11, TC-14).
- `margin_observed = s1 − s2` (if only one candidate: **TO CONFIRM**, default `s2` is undefined and the case goes to `uncertain` unless a calibrated background/impostor floor is used; A-08, 1:N only).
- Comparing with a documented tolerance **EPS = 1e-9** (D-11):
  - threshold check: `s1 >= threshold - EPS`
  - tie check: `(s1 - s2) <= EPS` → `uncertain` / `close_candidates` (an exact tie never matches, even when `margin` is 0; D-13)
  - margin check: `(s1 - s2) > EPS` AND `(s1 - s2) >= margin - EPS`
  - below threshold: `s1 < threshold - EPS`
  - under margin (or tie): `(s1 - s2) <= EPS` OR `(s1 - s2) < margin - EPS`
- **Why EPS (D-11, ASSUMPTION):** binary floating-point subtraction is not exact. For example `0.90 - 0.80`, `0.85 - 0.75` and `0.70 - 0.60` all evaluate to slightly below `0.10`. A value equal to the boundary must count as passing. EPS = 1e-9 is far below any meaningful score resolution and only absorbs float representation error. Alternatives considered: fixed-decimal rounding, or `decimal.Decimal` arithmetic (rejected for now: slower, and scores come from float embeddings). The Phase 3 policy implements these comparisons with EPS as a named constant.
- Both `threshold` and `margin` are calibrated together on validation pairs: choose the operating point that meets the required error target for the path (targets **TBD after baseline**, D-05).

## 6. Calibration procedure

1. Use **representative validation data** (consented test images, target-domain when available). Never calibrate on training identities or the test split.
2. Compute similarity distributions for genuine pairs (same identity) and impostor pairs (different identities).
3. Generate ROC/DET; pick `threshold` for the path's false-match target once targets exist. Before targets exist, record the curve only.
4. Sweep `margin` on close-candidate cases; pick the value that reduces forced matches without excessive `uncertain` volume. Record trade-off table.
5. Record `calibration_id`, dataset hashes, split, model_version, selected values, and date.
6. Re-calibrate whenever model, normalizer, dataset domain or quality gate changes.
7. Any run using `stub-*` model versions cannot calibrate anything; its reports say **"not evidence"** (D-08).

## 7. Test-case table (for Phase 3 unit tests)

All tests are pure logic with synthetic similarity scores; they verify rules, not accuracy. EPS = 1e-9 per D-11. The table below is mirrored in `tests/data/policy_cases.json`; `scripts/check_docs.py` fails if ids, expected outcomes or expected reasons drift from this file (A-11).

| ID | Quality | Scores (best first) | Threshold | Margin | Expected outcome | Reason code |
|---|---|---|---|---|---|---|
| TC-01 | usable | 0.90, 0.60 | 0.80 | 0.10 | `match` | clears_threshold_and_margin |
| TC-02 | usable | 0.70, 0.61 | 0.80 | 0.10 | `no_match` | below_threshold |
| TC-03 | usable | 0.85, 0.82 | 0.80 | 0.10 | `uncertain` | close_candidates |
| TC-04 | usable | 0.85, 0.85 (tie) | 0.80 | 0.10 | `uncertain` | close_candidates |
| TC-05 | insufficient | 0.99, 0.10 | 0.80 | 0.10 | `insufficient_quality` | low_quality_input (scores ignored) |
| TC-06 | usable | [] (no candidates) | 0.80 | 0.10 | `no_match` | no_candidates |
| TC-07 | usable | 0.90, 0.80 (margin exactly 0.10) | 0.80 | 0.10 | `match` (exact margin boundary; float `0.90 - 0.80 < 0.10` needs EPS) | clears_threshold_and_margin |
| TC-08 | usable | 0.85, 0.751 | 0.80 | 0.10 | `uncertain` (just under margin) | close_candidates |
| TC-09 | usable | 0.95 (single candidate) | 0.80 | 0.10 | `uncertain` (1:N default; TO CONFIRM) | single_candidate_insufficient_margin |
| TC-10 | low_quality | 0.90, 0.60 | 0.80 | 0.10 | `match` + quality warning (default Option A) | low_quality_match |
| TC-11 | usable | 0.90, 0.60 + evidence-conflict flag within this observation (e.g., detector disagreement or contradictory metadata) | 0.80 | 0.10 | `uncertain` (conflict rule R-5 runs before the match rule R-7) | evidence_conflict |
| TC-12 | usable | 0.79, 0.30 | 0.80 | 0.10 | `no_match` | below_threshold |
| TC-13 | usable | 0.90, 0.60, 0.59 (3 candidates) | 0.80 | 0.10 | `match` (margin vs 2nd) | clears_threshold_and_margin |
| TC-14 | n/a (config test; usable input) | any | missing | — | raises `ConfigError` at config load; no decision result | config_missing |
| TC-15 | insufficient | [] | 0.80 | 0.10 | `insufficient_quality` (quality checked before candidates) | low_quality_input |
| TC-16 | usable | 0.80, 0.50 (s1 == threshold) | 0.80 | 0.10 | `match` | clears_threshold_and_margin |
| TC-17 | usable | 0.70, 0.60 (s1 == threshold, margin exactly 0.10) | 0.70 | 0.10 | `match` (float `0.70 - 0.60 < 0.10` needs EPS) | clears_threshold_and_margin |
| TC-18 | usable | 0.80, 0.700001 (margin just under 0.10) | 0.80 | 0.10 | `uncertain` | close_candidates |
| TC-19 | usable | NaN, 0.10 | 0.80 | 0.10 | `uncertain` (fail closed) | invalid_score |
| TC-20 | usable | +inf, 0.10 | 0.80 | 0.10 | `uncertain` (fail closed) | invalid_score |
| TC-21 | usable | 1.5, 0.10 (outside `[-1, 1]`) | 0.80 | 0.10 | `uncertain` (fail closed) | invalid_score |
| TC-22 | usable | 0.90, 0.90 (tie) | 0.80 | 0.0 | `uncertain` (exact tie never matches; D-13) | close_candidates |
| TC-23 | usable | 0.90, 0.89 | 0.80 | 0.0 | `match` (margin 0.0, non-tie gap) | clears_threshold_and_margin |
| TC-24 | usable | 0.85, 0.82 + evidence-conflict flag | 0.80 | 0.10 | `uncertain` (conflict with close candidates; R-5 before R-6) | evidence_conflict |
| TC-25 | usable | 0.95 (single candidate) + evidence-conflict flag | 0.80 | 0.10 | `uncertain` (conflict with single candidate; R-5 before R-6) | evidence_conflict |
| TC-26 | usable | 0.90, 0.88, 0.50 (3 candidates; second close, third far) | 0.80 | 0.10 | `uncertain` (margin is measured against the second candidate) | close_candidates |
| TC-27 | usable | 0.79, 0.60 | 0.80 | 0.0 | `no_match` (below threshold with margin 0.0) | below_threshold |
| TC-28 | usable | 0.80, 0.60 | 0.80 | 0.0 | `match` (threshold boundary with margin 0.0) | clears_threshold_and_margin |
| TC-29 | usable | 0.95, 0.60 | 0.95 | 0.10 | `match` (threshold 0.95 boundary) | clears_threshold_and_margin |
| TC-30 | usable | 0.949, 0.60 | 0.95 | 0.10 | `no_match` (just below threshold 0.95) | below_threshold |
| TC-31 | usable | 0.99, 0.89 | 0.95 | 0.10 | `match` (exact margin boundary at threshold 0.95) | clears_threshold_and_margin |
| TC-32 | usable | 0.99, 0.900001 | 0.95 | 0.10 | `uncertain` (just under margin at threshold 0.95) | close_candidates |
| TC-33 | usable | 0.20, -0.50 | 0.20 | 0.20 | `match` (low threshold 0.20 boundary) | clears_threshold_and_margin |
| TC-34 | usable | 0.199, -0.50 | 0.20 | 0.20 | `no_match` (just below low threshold 0.20) | below_threshold |
| TC-35 | usable | 0.40, 0.20 | 0.20 | 0.20 | `match` (exact margin 0.20 boundary) | clears_threshold_and_margin |
| TC-36 | usable | 0.40, 0.200001 | 0.20 | 0.20 | `uncertain` (just under margin 0.20) | close_candidates |
| TC-37 | usable | 0.30, 0.00 (threshold `0.1 + 0.2` = 0.30000000000000004 in float) | 0.30000000000000004 | 0.10 | `match` (threshold boundary needs EPS) | clears_threshold_and_margin |
| TC-38 | usable | 0.80 - 5e-10, 0.00 (within EPS below threshold) | 0.80 | 0.10 | `match` (score is 5e-10 below threshold, inside EPS = 1e-9) | clears_threshold_and_margin |
| TC-39 | usable | 0.80 - 2e-9, 0.00 (beyond EPS below threshold) | 0.80 | 0.10 | `no_match` (score is 2e-9 below threshold, outside EPS = 1e-9) | below_threshold |

Additional tests:
- Config tests (not decision results): missing config raises `ConfigError` with reason `config_missing`; invalid config (threshold/margin not finite, threshold outside `[-1, 1]`, margin < 0, empty `calibration_id` or `dataset_hash`) raises `ConfigError` with reason `config_invalid` (D-11).
- Cross-observation conflict test: same identity at two sources at the same time arrives with a clean `match` -> primary outcome stays `match`; the conflict is an anomaly event only (D-09, AN-01).
- `match` outcome plus separate anomaly event → primary outcome unchanged, anomaly carries the review flag (D-09).

## 8. Edge cases and open points

| Point | Status |
|---|---|
| Scope of this document | 1:N re-identification only (A-08). 1:1 hostel verification is in `07a_verification_policy_1to1.md` (D-12) |
| Single-candidate gallery margin | 1:N only. TO CONFIRM (default: `uncertain`, R-6; A-08) |
| Low-quality match handling (Option A vs B) | ASSUMPTION: Option A only in Phase 3 with flag; config switch to Option B deferred (TO CONFIRM, G-10; A-07, R-8) |
| Exact tie (equal top scores) | ASSUMPTION: never matches, even when margin is 0 (`|s1 - s2| <= EPS` → `uncertain` / `close_candidates`; R-6, D-13) |
| Float boundary comparisons | ASSUMPTION: EPS = 1e-9 tolerance on threshold and margin checks; scores must be finite and in `[-1, 1]`, else fail closed (D-11) |
| Gallery size normalization (open-set vs closed-set) | TO CONFIRM before multi-source stage |
| Threshold values | TBD after baseline calibration |
| Evidence-conflict signal source | Inside one observation's own evidence only: detector disagreement on the same face, or contradictory metadata in the record. Produced by the quality gate / detector stage for that observation. Not supplied by the anomaly service. A missing or unavailable conflict flag counts as "no conflict". Cross-observation conflicts are anomaly rules AN-01/AN-02/AN-05 and never change the primary outcome (D-09) |
