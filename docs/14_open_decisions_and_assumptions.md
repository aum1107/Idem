# 14 — Open Decisions and Assumptions (Living Log)

Last updated: 2026-12-16. Update this file when a decision is made. Status values: `OPEN`, `CONFIRMED`, `ASSUMPTION (default in use)`, `TO CONFIRM`, `DEFERRED`.

## A. Blueprint open decisions (BP §10)

| ID | Decision | Status | Current assumption / answer | Owner / approver | Review point |
|---|---|---|---|---|---|
| D-01 | Target hardware | ASSUMPTION (confirmed in review) | CPU-first. Name **one reference machine** and record its specs (CPU, cores, RAM, OS, runtime) with every benchmark so numbers are comparable | TBD | M3 benchmark start |
| D-02 | Recorded vs live demo | ASSUMPTION (confirmed in review) | Recorded files for MVP and demo. Live cameras later. CelebA is stills, not video; the 5–6 source simulation uses consented team-recorded clips or images | TBD | M4 |
| D-03 | Detector and embedding model | OPEN (deferred) | No winner without data. Add a **license screen as a gate** before any accuracy benchmark. Stubs write placeholder `model_version` (`stub-*`); reports from stubs are labelled "not evidence" | TBD | M3 ADR |
| D-04 | Identity gallery governance | ASSUMPTION (split) | **Two galleries.** Hostel gallery: consented residents only, stored and keyed separately, never reachable from camera/drone path. Re-ID path: consented test participants + dev data only; "recent observations" in a short-lived store with a TTL (not a persistent watchlist). Roles for enroll/view/update/delete are TO CONFIRM | TBD | M2/M4, M7 |
| D-05 | Latency and error targets | TO CONFIRM (TBD after baseline) | No numbers now. Log as "TBD after baseline" with a **named approver** and a **review point**, so requirements keep acceptance criteria. Targets differ per path: hostel false-accept must be much stricter than review-assist Re-ID | TBD | First evaluation report |

## B. Additional decisions from review

| ID | Decision | Status | Current assumption / answer | Owner | Review point |
|---|---|---|---|---|---|
| D-06 | Where does inference run: on the source node or centrally? | TO CONFIRM | Matters most for drones (link quality, latency). Interface should allow either; default for MVP is central on recorded files | TBD | M4/M5 |
| D-07 | Multi-source time handling | ASSUMPTION | Each source is a file adapter with its own `source_id` and offset timestamps. `timestamp` = capture time as reported by the source clock (timezone-aware RFC 3339). Effective time = `timestamp` + `source_clock_offset_s` (default 0; positive offset = source clock is behind). `ingested_at` is separate (central receive time) | TBD | M4 |
| D-08 | Stub/placeholder outputs | ASSUMPTION | Stub detectors/embedders return clearly marked placeholder data with `model_version = "stub-0.0.0"`, `provenance.is_stub = true`; any report from them says "not evidence". Schema 0.1.1 enforces `is_stub` ⇔ `model_version` starts with `stub-` | TBD | M2 |
| D-09 | Anomaly is not a fourth primary outcome | ASSUMPTION (confirmed in review, recorded in `07_decision_policy.md`) | Primary outcome = `match` / `no_match` / `uncertain` / `insufficient_quality`. Anomaly = separate detector across observations. One observation can be a clean match and still be part of an anomaly event (e.g., same identity in two places at once). Anomaly never changes the primary outcome and is never proof of wrongdoing | TBD | M6 |
| D-10 | Governance: jurisdiction, reviewers, sponsors, authorized footage | TO CONFIRM | See section D below | TBD | M1 close |
| D-11 | Float boundary comparisons and config errors in decision rules | ASSUMPTION | Scores must be finite and in `[-1, 1]`; NaN, ±inf or out-of-range fails closed (`uncertain`, `invalid_score`). Compare with documented tolerance `EPS = 1e-9`: `s1 >= threshold - EPS` and `(s1 - s2) >= margin - EPS`. Rationale: `0.90 - 0.80`, `0.85 - 0.75`, `0.70 - 0.60` evaluate below `0.10` in float. Alternatives: fixed-decimal rounding, or `Decimal` arithmetic. **Config errors (2026-12-16):** a missing or invalid policy config raises `ConfigError` at load time for both the 1:N and 1:1 policies (reason codes `config_missing` / `config_invalid`). A broken config is never a per-person outcome. Applies to `07_decision_policy.md` and `07a_verification_policy_1to1.md` | TBD | Phase 3 unit tests / first calibration |
| D-12 | 1:1 hostel verification policy is separate from 1:N Re-ID | ASSUMPTION (recorded in `07a_verification_policy_1to1.md`) | Hostel flow compares one observation with one selected resident record, so it uses a **threshold-only** rule calibrated against impostor FMR. Outcomes: `verified` / `not_verified` / `uncertain` / `insufficient_quality`. Quality gate first; a missing or invalid config raises `ConfigError` at load time (D-11); denial is staff-confirmed by default. **Low-quality sample (2026-12-16):** a `low_quality` (not `insufficient`) sample is downgraded to `uncertain` (reason code `low_quality_sample`) and routed to retry or non-biometric fallback; it never yields `verified` with a warning. This code is separate from the 1:N `low_quality_input` code that maps to `insufficient_quality`. How the resident selects their record (card or ID) is TO CONFIRM. `07_decision_policy.md` is 1:N only. **This 1:1 policy is NOT implemented in Phase 3** (docs only) | TBD | M7 |
| D-13 | Exact ties in 1:N matching | ASSUMPTION | An exact tie (`|s1 - s2| <= EPS`) never matches: `uncertain` / `close_candidates` even when `margin` is 0. A non-tie gap with `margin = 0` may match. `07_decision_policy.md` R-6 and section 5 updated (2026-12-16) | TBD | Phase 3 unit tests |
| D-14 | Matcher contract (Phase 3 Step 3) | ASSUMPTION | `Matcher.match(query, gallery)` returns ranked candidate pairs `(identity_id, similarity)` only: similarities are IEEE 754 binary64 (`float`) finite values in `[-1, 1]`, with exactly one score per identity (multiple templates per identity are aggregated upstream in the gallery). It is similarity only and never produces a decision or outcome; threshold and margin stay in the pure policy. Logged 2026-12-16 | TBD | Phase 3 interface tests / Step 4 matcher stub |

## C. Working assumptions (defaults in use until changed)

| ID | Assumption | Where it is used | Status |
|---|---|---|---|
| A-01 | Python 3.11+ runtime; ONNX Runtime first, PyTorch optional behind the same interface | Repo, NFR-016, ADR | ASSUMPTION |
| A-02 | pytest for tests; ruff for lint/format; pre-commit hooks; GitHub Actions CI | Repo skeleton | ASSUMPTION |
| A-03 | Pydantic v2 for the observation model (validated against JSON Schema) | Phase 3 plan | ASSUMPTION |
| A-04 | Package name `idem` under `src/` (src layout). **Accepted risk:** `idem` collides with an unrelated PyPI package of the same name; the team chose to keep the name (2026-12-16). The package is not intended for PyPI publication; do not `pip install idem` from PyPI in this project | Repo skeleton | ASSUMPTION (accepted risk) |
| A-05 | MVP scope: single stream, pure decision policy, file adapter, stub models, eval harness skeleton | Phase 3 | ASSUMPTION |
| A-06 | Similarity = cosine similarity on embeddings (metric to confirm with model choice) | Matcher interface | ASSUMPTION |
| A-07 | Low-quality (not insufficient) observation that clears threshold+margin stays `match` with a `quality_warning` flag. **Option A only in Phase 3**; the config switch to Option B is deferred (TO CONFIRM, G-10; 2026-12-16) | `07_decision_policy.md` R-8 | ASSUMPTION; TO CONFIRM (switch deferred) |
| A-08 | Single-candidate gallery (no second score) defaults to `uncertain` — **1:N only** (`07_decision_policy.md` R-6). The 1:1 hostel path is threshold-only and has no margin (`07a_verification_policy_1to1.md`) | `07_decision_policy.md` R-6 | ASSUMPTION; TO CONFIRM (1:N only) |
| A-09 | Default retention for recent-observations store is a TTL, exact period TO CONFIRM | Gallery design | TO CONFIRM |
| A-10 | Quality score heuristics (blur/occlusion/pose methods) TO CONFIRM | Quality gate | TO CONFIRM |
| A-11 | Single source of truth for doc 07 tests is `tests/data/policy_cases.json` (TC-01..TC-39; `config_cases` holds TC-14). Non-finite scores are encoded as strings `"NaN"`, `"+inf"`, `"-inf"`. `scripts/check_docs.py` fails if the doc 07 table ids, expected outcomes or expected reasons drift from this file (2026-12-16, extended with TC-22..TC-39) | `tests/data/policy_cases.json`, `scripts/check_docs.py`, `tests/test_decision.py` | ASSUMPTION |
| A-12 | `decide()` requires non-empty keyword-only `observation_id` and `model_version` (they never affect the policy outcome). `DecisionResult` validates outcome, reason code, non-empty provenance and that `candidate_identity_id` is set if and only if the outcome is `match`. Revised 2026-12-16 | `src/idem/common/decision.py` | ASSUMPTION |
| A-13 | Policy config loader reads a Python mapping or a JSON file only (no YAML; no new dependency). Required keys: `threshold`, `margin`, `calibration_id`, `dataset_hash`. Missing file, missing key or null key value → `ConfigError` `config_missing`; invalid value or non-object JSON → `config_invalid` (2026-12-16) | `src/idem/common/config.py` | ASSUMPTION |
| A-14 | Score and config numeric inputs accept any real number (`numbers.Real`) except `bool` and `numpy.bool_` (which is not `numbers.Real`), converted with `float()`; NaN/inf, out-of-`[-1, 1]` and `OverflowError` from `float()` (for example `10**400`) still fail closed: score → `uncertain` / `invalid_score`, config → `ConfigError` `config_invalid` (revised 2026-12-16) | `src/idem/common/decision.py`, `src/idem/common/config.py` | ASSUMPTION |
| A-15 | `ObservationRecord` mirrors schema 0.1.1 strictly: explicit null on a non-nullable field is rejected; numeric/boolean strings and booleans as numbers are rejected (no coercion); timestamps accept only RFC 3339 with T/t separator and Z/z or ±hh:mm offset. Two documented model-stricter exceptions: `observation_id` with a trailing newline and NaN numbers are rejected by the model though the Python schema checker accepts them. Probe: `tests/data/schema_model_probe.json` (2026-12-16) | `src/idem/common/observation.py`, `tests/test_observation.py` | ASSUMPTION |
| A-16 | `attach_anomaly()` raises TypeError for str/bytes or non-string IDs, ValueError for an empty collection or an empty/blank ID, and merges with existing `anomaly_event_ids` in order without duplicates; it never changes the primary outcome (2026-12-16) | `src/idem/common/decision.py` | ASSUMPTION |
| A-17 | Duplicate `identity_id` values in candidates raise ValueError in `decide()`; the matcher contract requires one score per identity (aggregate templates upstream) (2026-12-16) | `src/idem/common/decision.py`, `docs/07_decision_policy.md` | ASSUMPTION |
| A-18 | Phase 3 Step 3 module contracts use `typing.Protocol` in one interfaces module per pipeline package (ingestion, detection_quality, embedding, gallery, matching, dashboard_audit); data carriers `SourceItem`, `Detection`, `QualityAssessment`, `Embedding`, `Template`. Contract docstrings state inputs, outputs, errors and must-not-do; contract tests use trivial fakes only (2026-12-16) | `docs/05_architecture.md`, `tests/test_interfaces.py` | ASSUMPTION |
| A-19 | Runner/pipeline wiring passes `observation_id` and `model_version` from the `ObservationRecord` into `decide()` as keyword-only arguments; the policy never invents provenance (2026-12-16) | `docs/05_architecture.md`, `src/idem/common/decision.py` | ASSUMPTION |

## D. Additional open items from review

| ID | Item | Status | Notes |
|---|---|---|---|
| G-01 | Which jurisdiction and institutional policies apply, and who performs the legal/privacy review | TO CONFIRM | Gates the hostel path and any live capture (J-01/J-02) |
| G-02 | Project sponsor or approver names | TO CONFIRM | Needed for D-05 targets and milestone sign-off |
| G-03 | Definition of "authorized footage": who can authorize it and how it is documented | TO CONFIRM | Record template in `02_lawful_use_privacy_plan.md` §5; authorizer role undecided |
| G-04 | Roles for enroll/view/update/delete on galleries | TO CONFIRM | D-04; table in `12_hostel_biometric_design.md` §4 |
| G-05 | Exact retention period(s) for test clips, templates, events, recent-observation store | TO CONFIRM | D-04, NFR-004 |
| G-06 | CelebA license/terms check | TO CONFIRM | Before any download/use (DS-01) |
| G-07 | Spoof-test acceptance thresholds and whether access denial is automated or staff-confirmed | TO CONFIRM | Default: staff-confirmed |
| G-08 | Threshold calibration in MVP: harness computes metrics; values only after real data | ASSUMPTION | Stub runs never calibrate; "not evidence" |
| G-09 | Should Python 3.11 support be dropped? | TO CONFIRM | Python 3.11 stays supported for now. It currently holds `numpy` back: `numpy` 2.5.x requires Python >= 3.12, so the pin stays at `2.4.6`. Decide before the next dependency refresh |
| G-10 | Should R-8 low-quality handling become config-switchable (Option A vs B)? | TO CONFIRM | Phase 3 implements Option A only (keep `match` with `quality_warning`); the config switch is deferred; no config field added (A-07, R-8) |

## E. Decision log (append-only)

| Date | ID | Change | By |
|---|---|---|---|
| 2026-12-15 | D-01..D-05 | Initial assumptions from Phase 0; revised after team review | Team |
| 2026-12-15 | D-06..D-10 | Added from review: inference location, clock offsets, stub marking, anomaly separation, governance items | Team |
| 2026-12-16 | A-04 | Package name `idem` kept after review noted the PyPI name collision; recorded as accepted risk | Team |
| 2026-12-16 | A2 | Dependency pins refreshed (pytest 9.2.0 for PYSEC-2026-1845, ruff 0.17.7 synced with pre-commit, pre-commit 4.7.0, pydantic 2.14.4, jsonschema[format-nongpl] 4.26.0, onnxruntime 1.32.0, pip-audit 2.10.1, build 1.6.1). numpy pinned to 2.4.6, not 2.5.x, because numpy 2.5.x requires Python >= 3.12 and this project supports 3.11; verified on 3.11, 3.12 and 3.13 | Team |
| 2026-12-16 | A3 | License metadata changed to SPDX string `MIT` + `license-files`; build-system requires `setuptools>=77` | Team |
| 2026-12-16 | A4 | Repo guards: face-data and local-tool patterns in `.gitignore`; pre-commit large-file and private-key hooks; CI matrix 3.11–3.13 with format check and pip-audit; push only to main plus pull_request | Team |
| 2026-12-16 | B1 | `07_decision_policy.md`: evidence-conflict rule moved before the match rule and scoped to one observation's own evidence; output reason codes updated; TC-11 updated | Team |
| 2026-12-16 | D-11 | Float boundary tolerance EPS = 1e-9; scores finite in `[-1, 1]` else fail closed; TC-07 fixed; boundary, NaN, inf, out-of-range and tie cases added | Team |
| 2026-12-16 | D-12 | `07a_verification_policy_1to1.md` added (threshold-only 1:1 hostel policy); `07_decision_policy.md` scoped to 1:N; A-08 scoped to 1:N; `12_hostel_biometric_design.md` references 07a | Team |
| 2026-12-16 | B4 | `08_anomaly_rules.md`: exclusion gate step 3 excludes only from AN-01/AN-02 and retains counts for AN-03; step 4 preserves duplicates and conflicting IDs for AN-05; AT-09 aligned | Team |
| 2026-12-16 | B5 | D-07 timestamp semantics clarified (timestamp + source_clock_offset_s = effective time); new decisions D-11, D-12 logged | Team |
| 2026-12-16 | C1, C2 | Observation schema bumped to 0.1.1: `provenance` required; `is_stub` ⇔ `model_version` starts with `stub-`; timezone-aware RFC 3339 timestamp; format checking via `jsonschema[format-nongpl]`; doc 06 updated | Team |
| 2026-12-16 | C3 | `tests/test_schema.py` added (synthetic records only, format checker enabled) | Team |
| 2026-12-16 | D1 | Dataset gap IDs in `04_dataset_register.md` renamed G-01..G-05 → DG-01..DG-05 to avoid collision with this file | Team |
| 2026-12-16 | D-11 | Config errors: missing or invalid policy config raises `ConfigError` at load time for both policies (`config_missing` / `config_invalid`), never a per-person outcome; TC-14 is now a config test; `07_decision_policy.md` and `07a_verification_policy_1to1.md` updated | Team |
| 2026-12-16 | D-12 | 1:1 hostel policy: low-quality sample downgraded to `uncertain`, routed to retry/fallback, never `verified` with a warning; 1:1 policy is docs-only in Phase 3 | Team |
| 2026-12-16 | G-09 | "Drop Python 3.11?" logged as TO CONFIRM; it currently holds numpy at 2.4.6 | Team |
| 2026-12-16 | D-12 | 1:1 low-quality reason code renamed `low_quality_input` → `low_quality_sample` to avoid collision with the 1:N `low_quality_input` code; `07a_verification_policy_1to1.md` updated | Team |
| 2026-12-16 | A-11 | Phase 3 Step 1: `tests/data/policy_cases.json` added as single source for TC-01..TC-21; `scripts/check_docs.py` now fails on drift between the doc 07 table and the JSON file | Team |
| 2026-12-16 | A-12, A-13 | Phase 3 Step 2: `src/idem/common/observation.py`, `src/idem/common/config.py`, `src/idem/common/decision.py` added; observation model mirrors schema 0.1.1; policy config is mapping/JSON only; `decide()` takes optional provenance pass-through keywords | Team |
| 2026-12-16 | D-13 | Review fix: exact tie never matches (`|s1 - s2| <= EPS` → `uncertain` / `close_candidates`) even when `margin` is 0; `07_decision_policy.md` R-6 and section 5 updated; TC-22 and TC-23 added | Team |
| 2026-12-16 | A-07, G-10 | Review fix: R-8 low-quality Option A only in Phase 3; the config switch to Option B is deferred as TO CONFIRM G-10; no config field added | Team |
| 2026-12-16 | A-12 | Review fix: `decide()` requires non-empty `observation_id` and `model_version`; `DecisionResult` validates outcome, reason code, provenance and candidate identity rule | Team |
| 2026-12-16 | A-14 | Review fix: numeric scores/config values accept `numbers.Real` except `bool` and `numpy.bool_`, converted with `float()` | Team |
| 2026-12-16 | A-15 | Review fix: `ObservationRecord` rejects explicit nulls on non-nullable fields, coercions and non-RFC 3339 timestamps; `tests/data/schema_model_probe.json` added with 60 records and two documented model-stricter exceptions | Team |
| 2026-12-16 | A-16 | Review fix: `attach_anomaly()` validates str/bytes, empty collections and empty IDs; merges with existing anomaly event IDs in order without duplicates | Team |
| 2026-12-16 | A-17, A-11 | Review fix: duplicate `identity_id` raises ValueError; matcher contract requires one score per identity; TC-24..TC-36 added to doc 07 and `tests/data/policy_cases.json`; AST scan expanded for hard-coded threshold/margin literals | Team |
| 2026-12-16 | A-14 | Pre-Step-3 cleanup (2b-1, 2b-2): `OverflowError` from `float()` now fails closed (score → `uncertain` / `invalid_score`, config → `ConfigError` `config_invalid`); removed dead `numpy.bool_` check and numpy import from `src/idem/common/decision.py`; bool rejection kept | Team |
| 2026-12-16 | A-11 | Pre-Step-3 cleanup (2b-3): threshold-side EPS cases TC-37..TC-39 added to `07_decision_policy.md` and `tests/data/policy_cases.json` (TC-37 fails if threshold EPS is removed) | Team |
| 2026-12-16 | D-14, A-18, A-19 | Phase 3 Step 3: module contracts via `typing.Protocol` in one interfaces module per pipeline package; matcher contract (float64 similarity, one score per identity, similarity only, never a decision) logged as D-14; runner/pipeline wiring passes `observation_id` and `model_version` from `ObservationRecord` into `decide()`; `docs/05_architecture.md` contracts and wiring table updated | Team |
