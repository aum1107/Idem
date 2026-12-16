# 06 — Observation Schema

**Schema file:** `schemas/observation.schema.json` (JSON Schema 2020-12, version `0.1.1`)
**Traceability:** BP §02, §03, §04, §05; decisions D-02, D-07, D-08, D-11.

## Why it exists

A feature vector without provenance is not enough for system-level reasoning (BP §02). Each source node publishes one standard record so cameras, drones and file adapters share the same downstream interface (BP §04).

## Required fields

| Field | Type | Rule | BP |
|---|---|---|---|
| `schema_version` | string | Fixed `"0.1.1"` | §02 |
| `observation_id` | string | Unique; `[A-Za-z0-9._:-]+`, max 128 | §04 |
| `source_id` | string | Camera/drone/adapter ID; same pattern | §02, §04 |
| `source_type` | enum | `camera`, `drone`, `file`, `unknown` | §04 |
| `timestamp` | date-time | Capture time as reported by the source clock; timezone-aware RFC 3339 (offset required, e.g. `Z` or `+HH:MM`) | §02, §04, D-07 |
| `model_version` | string | Model-set version; stubs use `stub-…` | §02, §04, D-03 |
| `quality` | object | `state` + `score` required (see below) | §02, §03 |
| `provenance` | object | Required. See below; `is_stub` ⇔ `model_version` starts with `stub-` | §02, D-08 |

## Quality object

| Field | Type | Notes |
|---|---|---|
| `state` | `usable` / `low_quality` / `insufficient` | `insufficient` must not be matched |
| `score` | 0–1 | Quality heuristic. **Not** a match probability; not calibrated |
| `face_size_px` | [w, h] or null | Detected face size |
| `blur_score`, `occlusion_score` | 0–1 or null | Higher = worse. Methods **TO CONFIRM** |
| `pose` | `{yaw_deg, pitch_deg, roll_deg}` or null | If available |
| `issues` | enum array | `too_small`, `blurry`, `occluded`, `extreme_pose`, `low_light`, `partial_face`, `other` |

## Provenance object (required)

| Field | Type | Notes |
|---|---|---|
| `adapter` | string | Adapter or stage that produced the record |
| `is_stub` | boolean | `true` = placeholder pipeline output. Must be `true` **if and only if** `model_version` starts with `stub-` |
| `data_origin` | enum | `development`, `consented_test`, `target_pilot`, `operational`, `unknown` |

The rule `is_stub` ⇔ `model_version` starts with `stub-` is enforced in both directions by JSON Schema `allOf` with `if`/`then`.

## Optional fields

| Field | Purpose |
|---|---|
| `source_clock_offset_s` | Clock correction in seconds added to the source timestamp: **effective time = `timestamp` + `source_clock_offset_s`** (default 0). Positive value = source clock is behind. Used by file adapters with offset timestamps (D-07) |
| `ingested_at` | Central receive time (timezone-aware RFC 3339). Separate from `timestamp` and from effective time |
| `frame_ref`, `face_crop_ref` | Frame/crop reference or secure stream pointer; null when raw data is not retained (privacy default) |
| `face_bbox` | Face box in source pixels |
| `model_versions` | Per-component versions: detector, normalizer, embedder, quality_gate |
| `location_context` | Permitted zone / approximate position / heading only |

## Time semantics (D-07)

| Name | Definition |
|---|---|
| `timestamp` | Capture time as reported by the source clock. Timezone-aware RFC 3339; naive timestamps are rejected |
| `source_clock_offset_s` | Correction added to `timestamp`; default 0 when absent |
| Effective time | `timestamp + source_clock_offset_s`. Used for cross-source correlation and anomaly windows |
| `ingested_at` | Time the central system received the observation. Never used as capture time |

Embeddings are **not** part of the raw observation. The embedding service produces a separate record keyed by `observation_id`, with the same `model_version` and provenance.

## Example (placeholder stub)

```json
{
  "schema_version": "0.1.1",
  "observation_id": "obs-file01-000001",
  "source_id": "file-camera-01",
  "source_type": "file",
  "timestamp": "2026-12-15T10:00:00+00:00",
  "ingested_at": "2026-12-15T10:00:01+00:00",
  "source_clock_offset_s": 0,
  "frame_ref": null,
  "face_crop_ref": null,
  "face_bbox": null,
  "quality": {
    "state": "insufficient",
    "score": 0.0,
    "face_size_px": null,
    "blur_score": null,
    "occlusion_score": null,
    "pose": null,
    "issues": ["other"]
  },
  "model_version": "stub-0.0.0",
  "model_versions": {"detector": "stub-0.0.0", "embedder": "stub-0.0.0"},
  "location_context": null,
  "provenance": {"adapter": "stub-file-adapter", "is_stub": true, "data_origin": "development"}
}
```

## Validation rules beyond JSON Schema

1. `timestamp` and `ingested_at` (when present) must include a timezone offset (`Z` or `±HH:MM`) and use the RFC 3339 `T`/`t` separator; other forms (for example a space separator or `+0000`) are rejected. Validation must run with a **format checker** (`jsonschema` with the `format-nongpl` extra); format assertions are not checked by default.
2. `observation_id` is unique system-wide; duplicate ID → reject or dedupe (ingestion rule **TO CONFIRM**; anomaly evidence rule AN-05).
3. `is_stub` is `true` if and only if `model_version` starts with `stub-` (enforced by the schema in both directions).
4. If `quality.state == "insufficient"`, matching must not run; primary outcome is `insufficient_quality`.
5. Any report built from records with `is_stub: true` is labelled **"not evidence"**.
6. Unknown extra fields are rejected (`additionalProperties: false`) to keep provenance strict; extend the schema version to add fields.
7. `provenance` is required.
8. The in-code model (`src/idem/common/observation.py`) mirrors the schema strictly: it rejects explicit null on non-nullable fields, type coercions (for example `"0.5"` or `true` as a number, or `"false"` as a boolean) and non-RFC 3339 timestamps. It is deliberately stricter in two documented places: NaN/infinite numbers and an `observation_id` with a trailing newline are rejected by the model even though the Python JSON Schema checker accepts them (A-15).

## Change control

Bump `schema_version` for breaking changes. Additive optional fields may bump minor version. Record changes in `14_open_decisions_and_assumptions.md`.

| Version | Change |
|---|---|
| 0.1.0 | Initial schema |
| 0.1.1 | `provenance` required; `is_stub` ⇔ `model_version` starts with `stub-`; timezone-aware RFC 3339 time semantics documented (D-07, D-11) |
