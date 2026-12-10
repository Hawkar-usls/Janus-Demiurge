# EGO R1.2 — INCORRUPTIBLE CRITIC

This is a shadow intake library, not a deployed critic. R1.1 read-only exam run 47875779516 succeeded; R1.2 requires fresh CI.

AIFC: signed Ed25519 receipt plus separately pinned custodian public key and preregistered policy. Exact predecessor and target commit, committed item-ID membership, claimed compute profile, paired before/after/control outputs. The verifier derives binary correctness counts and zero-loss gate. A signature authenticates an assertion, not the truth of its contents. Task content, independent custody and actual compute are not independently checked here. No production key or policy is enrolled; fixture thresholds are not EGO's final thresholds.
NIMB: R1.1 sealed journal ancestry is inherited; signed receipt persistence, trusted root and production CAS are not wired here.
ANARCHY: open debt counts unknown and failed lanes separately; only reported failure produces bounded advisory proposals. Not the actual ANARCHY evaluator.
ARMOR: paired item-level retention gate, no loss even if aggregate accuracy rises.
RUBICON/AUTODIDACT: route names only, no dispatch or training authority.
TACHYON: forecast intentionally null; no empirical calibration history.
SNAP!/GS: exact signed binary diagnostic; no official GS or EGO_TEARS.
BEACON: R1.1 Demiurge-only witness, no federated observer.
KEY/ROWAN/I0: no paid model call in this library, capped proposals, no live shared quota reservation.
No user PC, no automatic promotion, no native admission. Test keys are ephemeral and must never be enrolled.

Remaining: authentic independent custodian, frozen per-lane task and compute contracts, signed receipts from real exams, durable chain anchoring, full federated transport, integration and live admission.

## R2 shared custody contract

The historic `janus.ego.exam_receipt.v1` and `assess()` remain diagnostic-only. New integrations use `janus.ego.exam_policy.v2`, `janus.ego.custodian_enrollment.v1`, `janus.ego.enrollment_approval.v1`, and `janus.ego.exam_receipt.v2` through `assess_v2()`. The v2 API requires caller-supplied exact target/parent SHAs, a separately pinned policy digest, a separately pinned owner approval digest, a policy-pinned enrollment digest, active enrollment scope/expiry/revocation state, and an externally pinned replay-registry digest over previously used `(exam_id, run_attempt)` identities. The enrollment digest binds status and test-fixture classification, so changing a test enrollment to appear live invalidates the independently pinned policy.

Owner enrollment must identify an independently controlled human/organization or service; provide its public Ed25519 verification key and SHA-256 fingerprint; declare `JANUS_EGO_EXAM_V2` scope, validity interval and revocation status; and publish an owner-approved approval record whose digest is pinned outside the receipt. The approval record must include distinct approver identity, independence attestation, access-control and isolation evidence commitments, and explicit separation attestations that candidate, trainer and Copilot cannot read private tasks, answers or signing keys and cannot alter the scorer. The validator checks the record shape, pin, fingerprint, scope, dates and attestations. It cannot itself prove the underlying access controls, independence, clock, hidden-data custody or scorer behavior; independent review and observed evidence are still required.

The receipt binds salted canonical commitments for task, prompt, answer, scorer and split; a preregistered bank version; exact target and parent/candidate checkpoint and tensor hashes; a candidate freeze receipt; unique exam/run identity; compute profile; released challenge, submitted response and scoring evidence; NIMB parent/ledger digests; and the AIFC provenance receipt digest. `salted_commitment()` uses domain-separated canonical JSON and returns only a commitment and salt fingerprint. Registration must predate training, freeze must predate challenge release, and label release must follow submission. Candidate/trainer/Copilot/inference label access and split overlap must be explicitly false/zero. Public outputs contain commitments and nonsecret signed receipts only; private bank material and salts, labels, answers and private signing keys must remain outside Git, public registry, PR logs/artifacts and workflows executing candidate code. EGO binds the AIFC provenance digest; the caller must independently verify it against AIFC's original provenance source. A digest or signature alone does not establish provenance truth.

There is no owner-identified custodian or live trust root. Never generate or request a production private key, enroll a test key, bypass the independent approval pin, or interpret a signature as scientific validity. `test_fixture: true` and `fixture_mode: TEST_ONLY` fixtures exercise the contract only; `assess_v2()` returns `TEST_ONLY`, never PASS, for them. Unknown, absent, expired, revoked or test-only enrollment remains `ENROLLMENT_REQUIRED/HOLD`. No independent PASS, new score, EGO_TEARS unlock, training, dispatch or promotion authority is granted.

Consumer coordination: #1140, #1138 and #1151 should reuse this contract and remain on their existing independent evidence gates. This change does not edit their active files or add consumer integration.

## Journal catch-up boundary

`journal.run()` preserves historic v1 diagnostics and writes v2 journal updates in bounded batches (at most 256 new commits). Each cursor is an ancestor-closed first-parent boundary, so side-branch commits are not stranded between resumed runs. A batch that cannot fit to the next such boundary fails closed. Resume requires the caller's expected journal seal; writes use a local file lock, atomic replace, generation/parent-seal linkage and readback verification. Symlink journal paths are rejected; a no-commit retarget persists a completed cursor status. The file lock/CAS is local-filesystem protection only, not NIMB durability, remote Git ref CAS, branch protection, rollback protection or live federation. Runs require complete, non-shallow Git history with replace refs disabled.
