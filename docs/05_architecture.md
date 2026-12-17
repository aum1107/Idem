# 05 — Architecture

Source: BP §02, §03, §04, §09. This is a design target; Phase 2 creates only the skeleton.

## 7-stage pipeline

```mermaid
flowchart LR
    subgraph Sources["Source nodes (5-6 cameras / 5-6 drones)"]
        S1["Camera / drone node<br/>source_id, clock"]
        S2["File adapter<br/>recorded clips, offset clock"]
    end

    S1 --> ING["1. Ingestion adapter<br/>normalize source metadata, sample frames"]
    S2 --> ING
    ING --> GATE["2. Detection & quality gate<br/>detect face, check size/blur/occlusion → quality state"]
    GATE --> NORM["3. Face normalization<br/>align, crop, scale"]
    NORM --> EMB["4. Embedding service<br/>versioned feature vector"]
    EMB --> MATCH["5. Cross-source matching<br/>candidate search, similarity, ranking"]
    MATCH --> DEC["6. Decision & anomaly layer<br/>primary outcome + separate anomaly flag"]
    DEC --> OUT["7. Output & audit<br/>dashboard, event log, human review"]
    GAL[("Identity gallery<br/>permitted templates, separate per path")] --> MATCH
    DEC -. "human review" .-> REVIEW["Reviewer"]
```

**Separate paths:** A (multi-camera) and B (multi-drone) use the shared pipeline. Path C (hostel) reuses validated verification components but has its own enrollment, gallery, store and decision thresholds (`12_hostel_biometric_design.md`). No cross-access.

## Module responsibilities

| Module (package) | Responsibility | Input → Output | Swappable behind | BP |
|---|---|---|---|---|
| `ingestion` | Read image/video from file or stream; attach `source_id`, offset clock; sample frames | Source → raw frame + source metadata | `SourceAdapter` | §09 |
| `detection_quality` | Detect face; reject too small/unreliable; compute quality score + state | Frame → face box/crop + quality metadata | `Detector`, `QualityGate` | §02, §03, §06 |
| `embedding` | Normalize face; run selected model; return vector + `model_version` | Face crop → embedding | `Embedder` | §02, §06 |
| `gallery` | Store permitted templates (enroll/update/delete); separate stores per path; recent-observation TTL store | Embedding + ID → stored template | `Gallery` | §05, §08, §09 |
| `matching` | Candidate search, similarity metric, top-k ranking | Embedding + gallery → ranked candidates | `Matcher` | §03, §05 |
| `anomaly` | Rules across observations: conflict, implausible transition, repeated low confidence | Observation/outcome stream → anomaly events | `AnomalyDetector` | §03, §05 |
| `common` | Observation schema, config, versions, pure decision policy | — | — | §02, §04 |
| `dashboard_audit` | Event log, audit trail, review status, source health view | Events → audit records/view | `AuditSink` | §03, §09 |
| `evaluation` | Compute per-threshold FMR and FNMR from labeled score pairs; never chooses or recommends a threshold | Score pairs + thresholds → JSON and Markdown report | Harness functions | §05, §06, §07 |

## Module contracts (Phase 3 Steps 3 and 3b)

Each pipeline package has one contract module with `typing.Protocol` interfaces (A-18).
Docstrings in each protocol state its inputs, outputs, errors and must-not-do rules.
Contract tests use trivial fakes only (`tests/test_interfaces.py`).

| Package | Contract module | Protocols and data carriers |
|---|---|---|
| `ingestion` | `src/idem/ingestion/interfaces.py` | `SourceAdapter`, `SourceItem` |
| `detection_quality` | `src/idem/detection_quality/interfaces.py` | `Detector`, `QualityGate`, `Detection`, `QualityAssessment` |
| `embedding` | `src/idem/embedding/interfaces.py` | `Embedder`, `Embedding` |
| `gallery` | `src/idem/gallery/interfaces.py` | `Gallery`, `Template` |
| `matching` | `src/idem/matching/interfaces.py` | `Matcher`, `Candidate` (imported from `src/idem/common/decision.py`) |
| `dashboard_audit` | `src/idem/dashboard_audit/interfaces.py` | `AuditSink`, `AuditEvent` |

The `common` package has no protocol module: `decide()` is the pure policy API.
`Candidate` is defined once in `src/idem/common/decision.py` and imported by the matcher contract.

Step 3b contract rules (A-20, A-21, D-14, D-15):

- Data carriers validate themselves: `SourceItem`, `Detection`, `QualityAssessment`, `Embedding` and `AuditEvent` reject invalid values in `__post_init__`. `Embedding` stores a read-only copy of the vector and does not change the caller's array flags.
- The quality gate raises `ValueError` when `detection.observation_id` differs from `item.observation_id`; when `detection.found` is false the gate returns quality state `insufficient`. The pipeline never calls the embedder without a crop.
- The matcher clamps float64 cosine similarity to `[-1.0, 1.0]` with `np.clip` and never rescales. It raises `ValueError` when any gallery template's `embedding.model_version` differs from the query's, when dimensions differ, or when `gallery.purpose` is not `reid`.
- `Gallery` has a read-only `purpose` attribute (`reid` or `hostel`). The hostel gallery is docs-only in Phase 3; the 1:N matcher accepts only a `reid` gallery.
- The matcher contract has executable checks in `tests/contract_helpers.py` (`assert_matcher_contract`). A small test-only reference matcher lives in `tests/reference_matcher.py`. The Step 4 stub matcher must pass the same helper.

## Module wiring (Phase 3)

| Stage | Contract | Planned Phase 3 implementation | Wiring notes |
|---|---|---|---|
| 1. Ingestion | `SourceAdapter` in `src/idem/ingestion/interfaces.py` | `FileAdapter` in `src/idem/ingestion/file_adapter.py` | `source_id`, `source_type="file"` (validated against the schema ID pattern with room for `:000000`, max 121 characters; A-27), optional `source_clock_offset_s`; capture `timestamp` = required aware `base_time` + `index * interval_s` in filename order (never file mtime or the system clock); `ingested_at` from an injectable clock callable, default current UTC; separate times per D-07 and A-23. Files are sorted by plain filename (zero-pad numbered names: `frame10` sorts before `frame2`). Skipped files are hidden files (name starts with `.`), Thumbs.db and desktop.ini (case-insensitive), symlinks, and zero-byte files; each is recorded read-only as `(name, reason)` in `skipped` after iteration and nothing raises for it. Subfolders stay ignored. Checks run in order hidden, system_file, symlink, empty (A-26) |
| 2. Detection & quality | `Detector`, `QualityGate` in `src/idem/detection_quality/interfaces.py` | `StubDetector`, `StubQualityGate` in `src/idem/detection_quality/stubs.py` | deterministic SHA-256 stubs, no image decoding; quality state feeds the decision policy; stub provenance is `is_stub=true`, version `stub-0.0.0` (D-08, A-24); the pipeline never calls the embedder without a crop; `found=false` gives quality state `insufficient`; placeholder quality bands are not decision policy |
| 3. Embedding | `Embedder` in `src/idem/embedding/interfaces.py` | `StubEmbedder` in `src/idem/embedding/stub.py` | deterministic SHA-256 seeded float64 unit-vector stub (512-d default, no image decoding); returns versioned `Embedding` + `model_version="stub-0.0.0"`; stub versions start with `stub-` (D-08, A-24) |
| 4. Gallery | `Gallery` in `src/idem/gallery/interfaces.py` | `InMemoryGallery` in `src/idem/gallery/in_memory.py` | validated read-only `purpose="reid"` (hostel rejected; docs-only in Phase 3); one template per identity; separate per path; no persistence or encryption in Phase 3 (A-25) |
| 5. Matching | `Matcher` in `src/idem/matching/interfaces.py` | `CosineMatcher` in `src/idem/matching/cosine.py` | ranked candidates only: float64 cosine similarity clamped to `[-1, 1]` with `np.clip` (never rescaled), exactly one score per identity (templates aggregated upstream), model_version and dimensions must match, `gallery.purpose` must be `reid`, similarity only, never a decision; passes `assert_matcher_contract` (D-14, A-21) |
| 6. Decision | `decide()` in `src/idem/common/decision.py` | implemented (Step 2) | runner/pipeline passes `observation_id` and `model_version` from the `ObservationRecord` into `decide()` (A-19) |
| 7. Output & audit | `AuditSink` in `src/idem/dashboard_audit/interfaces.py` | `JsonlAuditSink` in `src/idem/dashboard_audit/jsonl_sink.py` | `write` takes an `AuditEvent` and raises `TypeError` otherwise; one JSON line per event; UTF-8 with `newline="\n"` so files contain no CR bytes (A-28); no raw frames, crops, embeddings or `frame_ref`; `not_evidence` is true whenever `is_stub` is true; `is_stub` equals whether any component or model version starts with `stub-`, and `model_version == embedder_version` (D-15). An audit event carries `source_id`, timestamps and `candidate_identity_id`; these are personal data under `docs/02_lawful_use_privacy_plan.md`. The Phase 3 file sink is for synthetic stub data only, has no retention or access control, and refuses `is_stub` False events with `ValueError` until a later phase defines retention and access control (D-16) |

## Evaluation harness (Phase 3 Step 5)

The `evaluation` package lives in `src/idem/evaluation/harness.py` and is re-exported by `src/idem/evaluation/__init__.py` (A-29). It reads labeled score pairs `(score, label)` with label exactly `genuine` or `impostor`, finite scores in `[-1, 1]`, and an explicit list of finite thresholds in `[-1, 1]`. Invalid input raises `ValueError`. The harness never chooses or recommends a threshold. Metric definitions and the report rules are in `docs/09_evaluation_plan.md`; this package computes the Step 5 skeleton only and does not run inference or the pipeline.

## Step 6 runner requirements (to implement in Step 6)

- The runner refuses an audit output path inside the input folder.
- The runner builds `AuditEvent` and `ObservationRecord` through helper functions that derive `is_stub`, `not_evidence` and versions instead of copying every field by hand (A-30).

## Source-node contract (BP §04, §02)

Each node publishes a standard observation record (full spec in `06_observation_schema.md`):

| Field | Required | Notes |
|---|---|---|
| `source_id` | yes | Camera/drone ID |
| `observation_id` | yes | Unique per observation |
| `timestamp` | yes | Capture time, ISO-8601 with timezone |
| `frame_ref` | optional | Frame reference or secure stream pointer (may expire; absent if raw video dropped) |
| `quality` | yes | Quality metadata + state (`usable` / `low_quality` / `insufficient`) |
| `model_version` | yes | Pipeline model set version (stub uses `stub-*`) |
| `location_context` | optional | Permitted zone / approximate position / heading |
| `provenance` | optional | Adapter, stub flag, data origin |

**Rule:** the central system must not depend on vendor-specific camera/drone code. Each source is an adapter behind one interface (BP §04, §09).

## Camera vs drone differences

| Concern | 5–6 cameras | 5–6 drones | Design impact |
|---|---|---|---|
| Viewpoint | Mostly fixed; stable location | Mobile; changing altitude/angle/context | Quality gate stricter for drones; source-aware confidence |
| Metadata | Camera ID, timestamp, zone/coverage | Drone ID, timestamp, approx. position/heading if lawfully available | Same schema; optional `location_context` |
| Conditions | Lighting, occlusion, placement, resolution | Motion blur, distance, vibration, scale/angle change | Quality issues list includes blur/size/pose |
| Connectivity | Stable local network | Variable link; edge buffering, delayed sync | Offset timestamps; out-of-order tolerance; ingestion queue |
| Pipeline | Shared | Same, stricter quality gate | No rewrite; adapter + config only |
| Inference location | Central likely | Node vs central **TO CONFIRM** (D-06) | Embedding interface must allow edge or central |
| Legal | Notice/consent per plan | Aviation/privacy rules; architecture only | No pursuit/interception/enforcement outputs |

## Data stores

| Store | Contents | Path | Retention |
|---|---|---|---|
| Template gallery (hostel) | Encrypted resident templates + minimal record | C only | **TO CONFIRM** |
| Template gallery (Re-ID) | Consented test participants + dev embeddings | A/B only | **TO CONFIRM** |
| Recent-observations store | Short-lived embeddings + provenance for cross-source comparison | A/B | TTL **TO CONFIRM** |
| Event/audit log | Outcome metadata, scores, versions, review status | Shared; role-controlled | **TO CONFIRM** |

## Decision flow (summary; full rules in `07_decision_policy.md`)

1. Quality gate marks `insufficient` / `low_quality` → primary outcome is `insufficient_quality`; not forced into match.
2. Matcher returns ranked candidates with similarity scores.
3. Decision policy (pure, model-independent) returns `match` / `no_match` / `uncertain` using calibrated threshold + margin.
4. Anomaly detector runs separately across observations and raises a review flag; it does not change the primary outcome (D-09).

## Non-goals in architecture

No actuation/control channel for drones. No automatic disciplinary/access consequence from a match alone. No shared gallery between Re-ID and hostel paths.
