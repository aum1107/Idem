# 02 — Lawful Use and Privacy Plan

**Status:** planning document, not legal advice. This file gives no legal conclusions. Every legal point must be confirmed by qualified legal/privacy review (BP scope note; BP §08).

## 1. Principles (from blueprint)

| Area | Plan | BP |
|---|---|---|
| Lawful basis | Identify and document a basis for each processing purpose before collecting data. No processing starts on an undetermined basis. | §08 |
| Consent | Voluntary, informed, documented enrollment for the hostel path and for consented test/pilot data. Consent record kept with dataset entry. | §08, §06 |
| Non-biometric alternative | Hostel path must offer a practical fallback (e.g., staffed check or card — mechanism **TO CONFIRM**) so access never depends on biometrics alone. | §08 |
| Data minimization | Store minimum event metadata and templates only. Raw video/frames not retained by default. Frame references expire with the TTL store. | §03, §08 |
| Retention & deletion | Every data store has an explicit retention period and deletion procedure. Recent-observation store uses TTL. **Periods TO CONFIRM.** | §05, §08 |
| Access control | Role-based access to galleries, templates and logs. Admin access restricted. Hostel and Re-ID stores keyed separately, no cross-read. | §03, §08, D-04 |
| Encryption | Templates and sensitive records encrypted in transit and at rest. Key management **TO CONFIRM**. | §08 |
| Human review | Anomaly and uncertain outcomes go to a person. No disciplinary or high-impact decision from an automated face match alone. | §03, §05, §08 |
| Transparency | Dashboard/audit shows source, timestamp, confidence, uncertainty, model version, review status. | §10 |
| Fairness | Measure error-rate differences across demographic and capture groups before any real deployment. | §07, §08 |

## 2. Per-path data flows and minimisation

| Path | Data collected | Default retention | Who can access | Notes |
|---|---|---|---|---|
| A/B Re-ID (development) | Dev stills (CelebA within terms); consented test images/clips | Per dataset register; **TO CONFIRM** | Team roles **TO CONFIRM** | CelebA never in an operational gallery |
| A/B Re-ID (recent observations) | Embeddings + provenance metadata in short-lived store | TTL; **period TO CONFIRM** | **TO CONFIRM** | Not a persistent watchlist (D-04) |
| C Hostel enrollment | Consent record + encrypted template + minimal resident record | Until withdrawal or retention limit; **TO CONFIRM** | Restricted admin roles **TO CONFIRM** | Separate store and key from A/B |
| C Hostel access events | Minimal event metadata (time, outcome, template ID — not raw video by default) | **TO CONFIRM** | Restricted | Manual fallback path logged |

**Phase 3 audit sink (temporary, D-16):** the Phase 3 JSONL file audit sink is for synthetic stub data only. It has no retention or access control. An audit event carries `source_id`, timestamps and `candidate_identity_id`, which are personal data under this plan. The file sink refuses any event with `is_stub` False (`ValueError`) until a later phase defines retention and access control and replaces this temporary sink.

## 3. Consent content checklist (for legal review)

- [ ] Purpose stated in plain language (access verification, not surveillance).
- [ ] What is collected (face template, enrollment data) and what is not (no raw video by default).
- [ ] Voluntary; access works without biometrics via the alternative.
- [ ] Retention period and deletion/withdrawal process.
- [ ] Who can view or update the record; how to request deletion.
- [ ] Anomaly/review use and limits (no disciplinary decision from a match alone).
- [ ] Versioned consent text; record of consent stored.

## 4. Jurisdiction-specific items to confirm with legal/privacy review

Mark each as **TO CONFIRM**; do not assume an answer.

| # | Item | Why it matters |
|---|---|---|
| J-01 | Which jurisdiction(s) and institutional policies apply (campus, city, state, country) | Defines the whole legal baseline |
| J-02 | Who performs the legal/privacy review and signs off | Gates any live pilot |
| J-03 | Legal basis for camera/drone research capture and for hostel access verification | Different bases may apply per path |
| J-04 | Biometric-data classification and special-category rules in each jurisdiction | May increase consent/security duties |
| J-05 | Rules on drone imagery, flight, and recording in public/semi-public spaces | Drone path is architecture-only until confirmed |
| J-06 | Rules for minors or vulnerable persons in captured footage | May affect consent and retention |
| J-07 | Consent form validity, withdrawal rights, and record-keeping duties | Required before enrollment |
| J-08 | Retention limits, data-subject rights (access, deletion, correction), and breach notification duties | Required before storing real templates |
| J-09 | Cross-border storage/processing restrictions and cloud use | Affects deployment design |
| J-10 | Hostel access as a potentially significant/automated decision; human-review duty | Blueprint bars high-impact decisions from a match alone |
| J-11 | Whether signage/notice is required for consented camera/drone test capture | Affects test-capture protocol |
| J-12 | Rules for using the public dataset (CelebA) and any derived models | License/terms review before use |

## 5. "Authorized footage" definition (to be completed with legal/sponsor)

Authorization requires a written record before capture is used. Minimum fields of the record:

| Field | Content |
|---|---|
| Footage ID / location | What, where, when |
| Authorizer | Name, role, signature/date |
| Owner / participants | Who appears; consent status |
| Purpose and permitted use | Dev / test / pilot; which paths |
| Storage location and retention | Encrypted store; deletion date |
| Restrictions | e.g., no public release, no gallery enrollment |

Who may authorize, and the approval process, are **TO CONFIRM** (D-10).

## 6. Hard stops

- No live camera or drone operation without legal/privacy sign-off (J-01/J-02/J-05).
- No resident enrollment before consent text approval and fallback access are ready.
- No raw video retention by default anywhere.
- No use of the hostel gallery by the camera/drone path, and no use of CelebA as an identity gallery.
