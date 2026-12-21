# JANUS HEREDITARY LEARNING — protocol v1.1 (pre-registration draft)

Status: **DRAFT / NOT SEALED**. This document defines controls; it is NOT evidence of an executed or sealed examination. No native training, champion promotion, or G67 admission is authorized by this PR.

## Immutable-by-hash protocol and experiment identity
Each experiment records `experiment_id`, `protocol_version=1.1`, SHA256 of the exact UTF-8 bytes of this file (`protocol_sha256`), canonical repository commit SHA, dependency lock SHA256, Python/Torch/CUDA/cuDNN versions, device, deterministic settings, and a signed, timestamped pre-training exam seal commit. Git does not make this file immutable: mismatch against the pinned hash is **INVALID**. Amending thresholds, exam or protocol requires a **new experiment_id**, with `amends` pointing to the old experiment; never rewrite a previous result.

## Mandatory architectural boundary (P0.0)
**Optimization proxy:** `adaptive_test` or equivalent supplies feedback to `ask/tell/mutate/pbest/gbest`; synthetic data permitted, but proxy outcomes are never MAAT/BENEFIT evidence.

**Sealed exam:** a separate runner/process, separate access credentials and dataset path, real historical failures only, no synthetic proxy substitution. Optimizers and proxy code must not import the exam module, read exam datasets, consume per-example exam results or receive exam aggregates before the registered series ends. MAAT only returns a withheld admission aggregate after the series, never an optimizer reward. Test import direction using AST and enforce dataset access boundaries in CI.

Seal the exam manifest, split IDs, scoring rubric, budget, significance family and thresholds **before** the first training update. Any later mutation or leakage => INVALID; retain the incident and original lineage.

Isolation requires canonical per-example hashes (sorted unique list, hashed as a set), zero exact intersection, non-overlapping provenance/source groups, checks for transformed/near-duplicate examples and temporal leakage, and `transformations_from_exam_to_proxy=[]` unless independently reviewed. Different filenames, seeds or file hashes alone do not prove isolation. Unverified isolation => HOLD; proven violation => INVALID.

## Reproducibility and inheritance
Manifest records canonical tensor-content hash (sorted tensor names + dtype + shape + raw canonical bytes), file hash and format/keys separately; optimizer, scheduler, Python/NumPy/Torch/CUDA RNG states; dataset splits; and an operation manifest linking G66 input to candidate output. A chain hash commits to canonical serialized input, output and operation hashes with explicit separators/length-prefixing; never rely on ambiguous string concatenation. Preserve rejected candidates and negative runs. A valid provenance chain proves derivation, **not** bitwise reproducibility. `BITWISE_REPLAY PASS` requires an actual replay matching final tensor, optimizer and RNG hashes in a pinned environment. `STATISTICAL_REPLICATION` is a separate claim. CUDA determinism flags are necessary when applicable but do not alone guarantee cross-platform bitwise identity.

## Counterfactuals (pre-registered, separate)
1. **AutoEvolution**: same G66 parent fingerprint, frozen snapshot of ledger entries filtered by matching `parent_key` versus empty ledger; pin `ledger_state_sha256`. Freeze common proposal/evaluation RNG streams and budgets. Reading memory must not consume proposal RNG.
2. **Swarm**: record full initial particle positions, velocities, pbest/gbest, turn indices, pending state and RNG; compare memory-preserving branch to predeclared cold-start control using identical initialization seed and equal evaluation budget. A separate pbest ablation is a different hypothesis. Compare the **next ask decision** under controlled preceding feedback, not merely changed positions after tell.

For each mechanism log structured `DecisionRecord`: optimizer, parent_key, proposal/config hash, action (where applicable), state-transition hash (where applicable), `basis.ledger_entries_consulted`, active constraint IDs, rule version, and RNG state before ask. Free text does not count as causal evidence. `READ PASS` requires instrumented ledger API read count >0 for the matching parent. `INFLUENCE PASS` requires behaviorally different proposals/decisions with controlled RNG; differences only in read logs/basis text are READ, not INFLUENCE. Unexpected RNG divergence => INVALID_RNG_DIVERGENCE (experiment INVALID). `BENEFIT` uses sealed real exam only.

## Budgets, statistics, status
Predeclare equal training steps, tell/evaluate calls, wall-clock cap, seed pairs, `min_seeds`, direction, median paired difference `Δ=score(memory)-score(control)`, confidence interval construction, Wilcoxon signed-rank handling of zero/tied differences, effect threshold and pilot evidence hash. Specify interval coverage and multiple-testing correction *before* observing outcomes. Register two hypotheses (AutoEvolution, Swarm) as one Holm family with family size 2. INVALID comparisons remain non-rejections for conservative multiplicity accounting; no alpha recycling. If >50% pairs have zero differences, mark benefit INCONCLUSIVE (not proof of improvement). `min_seeds` is entry to analysis, not proof of power.

Apply the following mutually exclusive regions in order to a **pre-specified, multiplicity-compatible CI** [lo, hi] for the paired median difference, with δ>0:
- **PASS**: lo > δ.
- **FAIL**: hi < 0 (supported harm).
- **NO_BENEFIT**: lo > -δ AND hi < δ (equivalence band, absent prior PASS/FAIL).
- **INCONCLUSIVE**: all other valid outcomes, including insufficient power.
- **INVALID** overrides all regions for any breach of seal, isolation, protocol, RNG, budget or data custody.

These are *decision rules*, not claims that a Wilcoxon p-value alone supplies a valid median CI. The chosen CI estimator, assumptions, Holm-compatible confidence level and minimum power/precision criterion must be pre-registered. Positive but sub-threshold effects are not PASS. Every non-PASS blocks admission. `NO_BENEFIT` is a valid non-improvement outcome, not evidence of harm. INVALID incidents go to an infrastructure incident ledger, not the mechanism's learning lessons; the derivation lineage remains append-only but admission is blocked.

## Admission
G66 remains frozen. G67 is HOLD unless exam SEALED, ISOLATED, INDEPENDENT; provenance validated; independent real-failure BENEFIT PASS; SURVIVE retention PASS; independent MAAT PASS; no protocol violation. Never infer neural learning or generational promotion from a synthetic proxy or local RL simulation.

## P0.0 acceptance checks for follow-up implementation
- Unit tests for decision regions: [0.06,0.10] PASS; [-0.02,0.03] NO_BENEFIT; [-0.05,0.01] INCONCLUSIVE; [-0.10,-0.06] FAIL at δ=0.05.
- Manifest negative tests: wrong protocol SHA, exam seal missing, overlap>0, source overlap, incorrect family size, budget overrun => INVALID.
- AST import-direction test: exam imports forbidden from adaptive_test, swarm_optimizer, bayes_optimizer and auto_evolution.
- RNG-contract test: read-only ledger access does not consume proposal RNG; divergent pre-ask states invalidate.
- End-to-end isolation test: proxy cannot open exam path, even through config/fallback.
- No actual exam data, exam seal, experiment results, CI success, or G67 promotion is asserted by this document.
