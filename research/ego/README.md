# EGO R1.1 — DORMAMMU PROTOCOL

Founding review: https://github.com/Hawkar-usls/janus-meta-registry/blob/6f879cf8d792045c77acb1c50e7769185dcf1aff/data/EGO.json
Exact founding blob: 05490689e07e0d8bbc9f396816050dda0142ff13.
The historical 3.6/10 is subjective and never recalculated by the shadow critic.

- Main-only push observation and 30-minute catch-up (needed because GitHub token pushes may not emit new workflows); each newly reachable commit gets a separate sealed record. Other repositories are not yet covered.
- Hash-sealed journal records preserve exact commit ancestry; local catch-up updates use an expected-seal compare-and-swap, file lock, atomic replace and readback. This is not durable NIMB or remote Git CAS, branch protection, rollback protection or adversary-proof storage.
- Full-chain structural validation and duplicate rejection; hash seals are not signatures. A privileged writer could replace and reseal evidence without an independently pinned root.
- Receipt diagnostics are reported training-loss comparisons, not independent semantic tests or proof of regression in deployed abilities. All eight independent exam lanes remain UNKNOWN.
- First-parent checkpointed catch-up processes at most 256 new commits per batch, including each checkpoint's complete merge ancestry. Batches that cannot fit to an ancestor-closed boundary fail HOLD. The journal remains bounded at 10,000 records and 16 MiB; capacity exhaustion is HOLD, not deletion.
- No promotion authority, no paid model API, no owner PC, no self-issued new score or EGO_TEARS.
- Independent custodian, preregistered thresholds, signed exam receipts and matching held-out item-level retention, full federation, branch protections and organ wiring are separate gates.
- PR CI is read-only. Production persistence and scheduled catch-up require reviewed merge and separate live proof.
