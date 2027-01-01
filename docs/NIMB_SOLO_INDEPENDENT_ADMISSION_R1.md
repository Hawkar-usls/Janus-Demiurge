# NIMB solo-maintainer independent admission R1 — fail-closed contract

Status: historical research-spine design. This document is not an approval,
a merge gate, or a training authorization.

## Conductor automated evidence admission

The conductor lane uses a separate protected CI path without mandatory human
review. Staging still produces `HOLD_PENDING_REVIEW`; after the source run
finishes, the admission workflow opens an evidence PR and requests hereditary
CI. The same trusted-main job waits for the exact PR-linked hereditary check
(including an action_required rerun when necessary), then verifies source
receipt, tree, scope, freshness, check identity, PR association and head,
respects requested changes, and requests an ordinary protected squash merge.
A workflow_dispatch check is not a substitute for a protected PR check.
The existing Conductor schedule handles subsequent wakes; no extra scheduler
or second training dispatch is added. It then verifies the merged bytes on main.
Any missing proof, stale state, failed check, or denied merge remains a hold.
The producer commit must have the current main commit as its only parent, so
the candidate CI executes the same contract that is trusted on main.
This does not promote candidate weights or grant training authority. Other
lanes retain their existing admission rules. A stale proposal that cannot pass
protected merge still requires a separately verified recovery path.

## YOLO evidence
- Baseline main: `7f6b36dc15ff6c519f754d565a4fe8bd27eace99`.
- Research Spine source: run `52637617517`, attempt 1; exact proposal `3d3e399f3053c5a70190f406d5ae9a0719663adc`; PR #1529 (draft); five JSON paths under `research-spine` scope.
- Conductor source: run `52637103613`, attempt 1; proposal `f460fa918a14117b2930cde3e90c433694dd3969`; PR #1528; includes binary checkpoint candidates. DO NOT use the data-only path for this lane.
- Existing `tools/nimb_review_staging.py` explicitly produces `HOLD_PENDING_REVIEW`, `main_admitted=false`, `promotion_authority=false` and exit 3.
- Existing `tools/nimb_review_admission.py:approved()` requires another authorized human review on the exact head; the post-merge readback enforces this. Successful checks alone do not satisfy it.

## Historical research-spine proposal
This design considered only `research-spine` data-only evidence; it does not
define the separate conductor policy above or authorize native training or
model promotion.

A **trusted main-owned** verifier, never PR-supplied code, must independently:
1. Recover the original run/attempt's NIMB receipt from immutable Actions evidence and verify source SHA, proposal SHA, tree, lane, attempt and create-only ref.
2. Re-evaluate `validate`, `freshness`, exact five-path allowlist and all unchanged authority ceilings, on the exact PR head; reject any executable, symlink, submodule, LFS indirection, new path or stale main.
3. Verify independent required CI check identities, conclusions and exact head SHA; reject skipped, cancelled, pending, missing, ambiguous or rerun-substituted checks. Never trust status text supplied by the PR.
4. Record an immutable, separately signed or GitHub-attested decision bound to PR number, head SHA, base SHA, source run/attempt and verifier code SHA. A green check is not itself this decision.
5. Re-read branch protection and main before merge, refuse if main or head moved. Merge through the ordinary protected GitHub route only, without bypass permissions.
6. After merge, verify the exact merged tree and source payload using existing `merged_readback` and independent readback; no implicit model wake, training or promotion.
7. On any missing proof, leave `HOLD`; preserve original negative receipts and all history.

## Required independent negative tests before enabling
- Human review absent, stale, self-authored, bot, dismissed, or CHANGES_REQUESTED.
- Missing/failing/skipped checks, check tied to another SHA, spoofed check name or untrusted app.
- Moved PR head, moved main, changed source ref, invalid receipt, stale evidence.
- Extra or executable file, binary checkpoint, tampered JSON, changed semantic authority ceiling.
- Replay, concurrent merge, old HOLD receipt reused as authorization, missing post-merge readback.
- Ensure `conductor` remains HOLD even if `research-spine` has green checks.

No branch-protection changes, no NIMB bypass, no synthetic training, no SURVIVE/MAAT relaxation. Do not merge #1529 based solely on its current green CI.
