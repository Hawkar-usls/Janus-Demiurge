# JANUS legacy membrane → living organism integration audit R1

Status: READ_ONLY_DESIGN_AUDIT / NO_PROMOTION / NO_NEW_ORGANISM.

## Historical reference (requires independent source-byte verification)
- Archived `ai_engine(8).py`: asynchronous `run(core)` module entrypoint, task lifecycle and error accounting.
- Archived `ai_engine(6).py`, `ai_engine(2).py`: module compile/recovery logic; **never** copy automatic code rewriting into production without review.
- Historical registry: `JANUS-LEGACY-CORE-MODULE-RELATIONSHIP-GRAPH-2026-11-01-v1.0.json`.
- Historical dream-bus: `JANUS_SPIRAL_PASS3_DREAM_BUS_MODULES_LIVE_ADDENDUM_2026-08-25.json`.

These are architectural references, **not** proof that old interfaces run in current main.

## Main code paths inspected
| Edge | Main implementation | Status | Missing evidence |
|---|---|---|---|
| Real GitHub run → provenance-bound intake | `tools/conductor_live_experience_intake_r1.py` | PARTIAL | One source-bound intake receipt and downstream lineage |
| Meta Registry → verified source | `tools/meta_registry_experience_intake_r1.py` | PARTIAL | Source-bytes attestation to admitted training sample |
| Intake → inherited candidate | `tools/conductor_live_experience_train_r1.py` | PARTIAL | Same-run parent/child/optimizer/RNG receipts |
| TACHYON forecast → observed result | `tools/tachyon_organic_forecast_r37.py`, `tools/tachyon_terminal_attention_intake_r40.py` | PARTIAL | One precommitted forecast paired to independent later observation |
| TACHYON independently scored error → shared experience | No verified end-to-end binding | UNVERIFIED | Signed source identity, time ordering, exam isolation, training admission |
| Candidate → SURVIVE → independent MAAT | `tools/maat_g67_candidate_entry_r1.py` | PARTIAL | Complete independent five-exam evidence; code explicitly says `full_independent_maat_complete: false` |
| MAAT → successor promotion | No verified end-to-end binding | UNVERIFIED | Sealed exam result + approved descendant receipt |
| Cortex → main organism | PR #1325 draft, not merged | MISSING_ON_MAIN | Advisory-only contract, no authority to label, train, or promote |

## Contract restoration proposal — existing organism only
1. Preserve existing CONDUCTOR/DEMIURGE as orchestration authority; do not install a second kernel or scheduler.
2. Treat historical `run(core)` as a **compatibility pattern**, not a mandate to execute untrusted Python dynamically. Explicitly registered adapters only.
3. Define per-organ input/output schema, provenance hash, parent SHA, authority flags and failure isolation. Keep receipts append-only.
4. For TACHYON: only independently observed, post-forecast outcomes may be *proposed* for intake; no training admission without provenance, temporal ordering, derivation-level sealed-exam isolation and independent approval.
5. For Cortex: `SHADOW_ADVISORY` only; never turn question suggestions into utility labels.
6. For SURVIVE and MAAT: maintain independent fail-closed gates; no inherited-state reset or exam reuse.
7. Verify each connection on current `main` with one real source-bound receipt and explicit `CONNECTED / PARTIAL / MISSING / UNVERIFIED` status. File presence or green CI alone is not CONNECTED.

## Next executable gate
Read historical source bytes and current producer/consumer contracts; identify **one exact broken edge** and write an isolated adapter/test in the existing pipeline. Run CI on PR, inspect actual JSON artifacts and compare SHA lineage. Keep G66 CHAMPION and G67 HOLD until independent MAAT passes.
