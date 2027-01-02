# CONDUCTOR R2 — existing route map (STATUS_FIRST)

Canonical base for this change: `0115c3a414b9f80f763daf8e4bb9c28abc60a586`.

| Existing route | Trigger / implementation | Existing authority | R2 integration requirement |
|---|---|---|---|
| CONDUCTOR v1 | `.github/workflows/janus-demiurge-conductor.yml`: workflow_dispatch, pull_request, push, schedules 13/43 hourly | Existing `conduct` job and bounded successor relay | Preserve workflow; introduce R2 event receipt and examiner boundary without duplicate schedules |
| BELL renewal | `tools/conductor_bell_renewal.py` | Checks active runs, cooldown, predecessor receipt, create-only git ref claim, single dispatch | Reuse claim and fail-closed HOLD; never turn failed child into automatic idle renewal |
| BELL witness | `tools/conductor_bell_r12.py` | Verifies historical cycle receipt and lineage, no recovery authority | Use as source-bound witness, not SURVIVE/MAAT substitute |
| Closed learning | `tools/conductor_closed_learning.py` | SHA256 sealed feedback with `authority=False` and promotion disabled | Link evidence only; no implicit PASS |
| Meta Registry | `Hawkar-usls/janus-meta-registry` | External durable record store; protection currently requires separate verification | Publish through existing custody mechanism only after independent examiner; compare remote readback |
| R2 transition | `tools/conductor_r2_transition.py` | Pure transition contract, no GitHub write/dispatch/promotion | Integrate only after independent contract CI and replay/race tests |

## Safety and integration gates

1. No new timer or independent renewal daemon. One source of wake authority.
2. Existing BELL atomic claim remains authoritative for BELL continuation. R2 claim is deterministic identity, **not** a distributed lock. Until durable atomic claim is connected, dispatch must remain disabled.
3. Trusted exam must be a separate GitHub Actions job/runner with source SHA and independent SURVIVE × MAAT evidence; R2's receipt-field validation alone is **not** an independent scientific exam.
4. Registry writes must use existing custody/readback, bind exact main SHA and run ID, and fail HOLD on ambiguity.
5. Keep CHAMPION promotion in its existing atomic protected-main gate. R2 does not write CHAMPION.
6. Negative CI cases: duplicate event, stale head, missing exam, failed exam, repair budget, lost runner, uncertain dispatch, failed registry readback.
7. Do not count unit-test recovery as a real end-to-end learning cycle.
