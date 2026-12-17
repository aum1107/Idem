# 09 — Evaluation Plan

**Traceability:** BP §05, §06, §07, §10; D-01, D-02, D-03, D-05, D-08.
No metric has been measured. Every number in a later report must come from a recorded run.

## 1. Metrics

| ID | Metric | Definition (at a stated threshold) | Notes |
|---|---|---|---|
| M-01 | FMR (false match rate) | impostor pairs scored at/above accept threshold ÷ total impostor pairs | Report with CI; per path target **TBD** |
| M-02 | FNMR (false non-match rate) | genuine pairs below accept threshold ÷ total genuine pairs | Report with CI |
| M-03 | ROC | FMR vs 1−FNMR across thresholds | Not a single number |
| M-04 | DET | FMR vs FNMR across thresholds | Log axes optional |
| M-05 | Rank-k retrieval | share of probes with a genuine identity in top-k (k = 1, 5) | For open-set candidate search |
| M-06 | Threshold behaviour | FMR/FNMR and `uncertain` volume vs threshold and margin | Shows calibration trade-off |
| M-07 | Accuracy / precision / recall | Only where a closed-set classification task is defined | Do not report as "identification accuracy" alone |
| M-08 | Latency | frame-to-result, matching time, end-to-end event latency (median + tail) under stated load | Report rig specs |
| M-09 | Resources | RAM, model size on disk, CPU/GPU use, throughput per source, energy where measurable | Report rig specs |
| M-10 | Robustness slices | FMR/FNMR and margin by lighting, pose, blur, distance, occlusion, camera type, drone condition | Small N → wide CIs |
| M-11 | Fairness slices | Error rates across demographic and capture groups | Before any real deployment; slice definitions **TO CONFIRM** |
| M-12 | Multi-source stability | Consistency across sources, delayed frames, dropped streams, duplicates, reconnects | Later milestone |
| M-13 | Anomaly quality | True conflicts vs ordinary low-quality cases handled correctly; flag volume per source/slice | From test-case set + pilot |

## 2. Pair construction

- A **pair** is two observations. **Genuine** = same identity; **impostor** = different identities.
- **Identity-disjoint splits:** probe identities in the test split do not appear in training/calibration.
- Report pair counts and identity counts with every metric.
- **Pair list format:** CSV/JSONL with `id_a`, `id_b`, `label` (1 genuine / 0 impostor), `dataset`, `split`. Scores come from a run output keyed by `(id_a, id_b)`; similarity is **not** a probability, so thresholds must be fitted on validation pairs only.
- With stub outputs, a pair run is **"not evidence"** and is labelled so in the report header (D-08).

## 3. Four-stage dataset progression (BP §06)

| Stage | Data | What it proves | Gate to next stage |
|---|---|---|---|
| 1. Pipeline baseline | CelebA stills within its terms (DS-01) | Code path works; initial identity matching measurable | License screen done; reproducible splits; report template works |
| 2. Condition testing | Consented test images/clips (DS-02) | Sensitivity to lighting, angle, distance, occlusion | Consent records; 5–6 file-adapter sources simulated |
| 3. Target-domain pilot | Consented camera/drone-like footage (DS-03) | Whether the model transfers to intended environment | Legal/privacy review; authorization records; drone rules confirmed |
| 4. Operational validation | Representative multi-source sequences + independent test set (DS-04) | System-level reliability, latency, failure behaviour | Approval of error/latency targets; security review |

Performance on celebrity photos does **not** establish performance on hostel entrances, CCTV or drone imagery (BP §06).

## 4. Reproducible splits and reports

- Every run writes a report bundle: `run.json` (config, seed, code commit, dataset hashes, split file hash, model_versions, machine specs, timestamp) + `metrics.json` + optionally pair scores.
- Machine specs required for every timing/memory benchmark: reference machine name, CPU, RAM, OS, runtime version (D-01).
- Split policy: deterministic hash by identity ID into train/val/test (e.g., 70/15/15 — **ASSUMPTION**; adjust for dataset size). Store the split file and its hash.
- Threshold calibration uses **validation** pairs only; the **test** split is opened only for final reporting.
- Reruns with the same config and inputs must give identical outputs (stub runs included).
- Report header must include a "Paired with stub models: yes/no (not evidence if yes)" line.

## 5. Per-path targets (placeholders — not numbers yet)

Targets must differ per path (D-05). For each path and metric, record: metric, target, approver name, approval date, review point.

| Path | Primary concern | Target value | Approver | Review point |
|---|---|---|---|---|
| A Multi-camera (review-assist) | Useful recall at reviewable false-match load | TBD after baseline | **TO CONFIRM** | First evaluation report |
| B Multi-drone (review-assist) | Robustness under motion/quality; false flags | TBD after baseline | **TO CONFIRM** | Drone adapter milestone |
| C Hostel access | False accept rate must be much stricter than review-assist Re-ID | TBD after baseline; stricter than A/B | **TO CONFIRM** | Before live pilot gate |

**ASSUMPTION:** targets are set after stage-1/stage-2 baseline numbers exist. No target is agreed until an approver is named.

## 6. Claims we may NOT make until measured

Do not write any of these in docs, slides or reports until a reproducible run on representative data and target hardware supports it:

- "Perfect", "nearly perfect", "100% accurate", "works for anyone".
- "Real-time at scale", "low latency", "lightweight" (without measured resource numbers).
- Any FMR/FNMR/precision/recall/ROC number from a different dataset, condition or hardware.
- Performance on hostel, CCTV or drone footage inferred from CelebA results.
- Any claim that the system is "robust to lighting/pose/occlusion" before slice results exist.
- Any fairness claim before demographic slice results exist.
- Any claim that anomaly flags detect wrongdoing; they are review signals only.
- Any claim from stub-model runs; those are marked **"not evidence"**.
- Any claim that deployment is lawful or compliant; legal review is external and separate.

## 7. Reporting checklist

- [ ] Dataset(s) + hashes + license status
- [ ] Split file + hash; statement of identity-disjointness
- [ ] Pair counts (genuine/impostor) and identity counts
- [ ] Model versions + whether stub (if stub → "not evidence")
- [ ] Threshold/margin + calibration_id or "uncalibrated"
- [ ] Machine specs
- [ ] Metrics + confidence intervals
- [ ] Slice results and sample sizes
- [ ] Claims section checked against §6

## 8. Evaluation harness (Phase 3 Step 5)

This section defines the skeleton only; it contains no results. The harness lives in `src/idem/evaluation/harness.py` (package `idem.evaluation`; A-29).

**Inputs.** Labeled score pairs `(score, label)` with `label` exactly `genuine` or `impostor`; every score finite and in `[-1, 1]`; at least one pair; an explicit non-empty list of thresholds, each finite and in `[-1, 1]`. Invalid input raises `ValueError`. The harness never chooses or recommends a threshold.

**Metric definitions per threshold.** Comparisons use the same rule as the decision policy (D-11): a score is accepted iff `score >= threshold - EPS`, where `EPS = 1e-9` is imported from `idem.common.decision`. Then:

- **FMR (M-01)** = impostor pairs accepted ÷ impostor pairs.
- **FNMR (M-02)** = genuine pairs rejected ÷ genuine pairs.

Each rate is reported together with its numerator and denominator. A zero denominator gives `null` for the rate (never `0.0`).

**Data origin and banner.** `data_origin` is a required argument and is one of `synthetic`, `stub`, `consented_test` or `target_domain`. A report with origin `synthetic` or `stub` carries the banner `NOT EVIDENCE: stub or synthetic inputs` in both JSON and Markdown. A report with origin `consented_test` or `target_domain` requires a `dataset_register_id` (a DS-nn id that exists in `docs/04_dataset_register.md`); otherwise the harness raises `ValueError`.

**Report text.** Report text must not say "accurate", "works" or "real-time", and must not give any recommendation.

**Reproducibility.** The harness uses no randomness and no seed. The input hash is the SHA-256 of the canonical, sorted list of `(repr(score), label)` pairs; shuffling the input pairs gives a byte-identical report. Reports are written to a caller-supplied directory as `report.json` (sorted keys) and `report.md`, both UTF-8 with LF line endings. `generated_at` is present only when the caller injects a clock; by default it is omitted.

**Report content.** `data_origin`, `banner` (if any), input hash, pair counts per label, thresholds, per-threshold results, `EPS`, package versions (python, numpy, idem), and config identifiers if supplied.
