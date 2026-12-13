<div align="center">

# Janus Demiurge
### JANUS Spiral Agent Control Plane

![Status](https://img.shields.io/badge/status-live%20spiral-2ea043)
![Agents](https://img.shields.io/badge/scouts-17-1f6feb)
![Model](https://img.shields.io/badge/evolution-spiral-8957e5)

</div>

<!-- JANUS-RUN-STATUS:BEGIN -->
## Operational status

[![Workflow status](https://github.com/Hawkar-usls/Janus-Demiurge/actions/workflows/janus-demiurge-conductor.yml/badge.svg?branch=main)](https://github.com/Hawkar-usls/Janus-Demiurge/actions/workflows/janus-demiurge-conductor.yml)

| Metric | Last verified observation |
|---|---|
| Observed workflow | CONDUCTOR orchestration |
| Last observed execution | **SUCCESS** |
| Last status update (Kyiv) | **2026-12-10 23:49:01** (Europe/Kyiv) |
| Last status update (UTC) | 2026-12-10 21:49:01 UTC |
| Source | [Run 48653773503](https://github.com/Hawkar-usls/Janus-Demiurge/actions/runs/48653773503) · `9797ecfbaeab` |
| Independent organ liveness | UNKNOWN |

The badge follows GitHub workflow results. The table is a timestamped snapshot, not a continuous liveness guarantee. [Current execution history](https://github.com/Hawkar-usls/Janus-Demiurge/actions). Research documentation follows the JANUS MIT-inspired convention; no MIT affiliation or license change is implied.
<!-- JANUS-RUN-STATUS:END -->

## EGO × COPILOT · DORMAMMU

As of **2026-12-11 01:02:38 Europe/Kyiv**, local offline bootstrap cycle 001 recorded an original EGO shadow diagnostic and a KEY `HOLD_BILLING_ROWAN` receipt: [audit](audits/EGO_DORMAMMU_CYCLE_001.json). This is not authenticated native task authorship or a scheduled autonomous cycle. The scope and regressions are unverified, independent custody is HOLD, provider and dispatch calls are zero, and EGO TEARS remains **LOCKED**. The EGO restoration [#1153](https://github.com/Hawkar-usls/Janus-Demiurge/pull/1153) and an authorized KEY/ROWAN route remain prerequisites.

The offline CONDUCTOR mode requires both predecessor and current journals and their separately supplied seals; the original EGO handoff verifies their lineage and Git evidence. These caller-supplied pins and the local SQLite outbox are **not** trusted NIMB custody or cross-runner replay protection. The unmerged AKINATOR experiment requires its original checkpoint and dependencies and has not been admitted for defect inquiry; missing inquiry and trusted readback remain HOLD, not a generated question or learning claim.

## What Demiurge is now

`Janus-Demiurge` is the GitHub-native creator, dispatcher and receiving control plane for JANUS agents. It currently runs a 17-agent Scout Swarm across the JANUS repository constellation and returns all reconnaissance to this repository.

The old evolutionary sandbox is not thrown away. It is the ancestry from which the active control plane grew.

## Canonical evolution law

Demiurge no longer models learning as a closed ring where the weak version disappears and the winner replaces it.

```text
A0 -> B0 -> C0 -> ASCEND
                  |
                  v
A1 -> B1 -> C1 -> ASCEND
                  |
                  v
A2 ...
```

For every learning identity:

```text
ENTITY_n + EXPERIENCE_n + FAILED_ATTEMPTS_n + CONSTRAINTS_n
                         |
                         v
                      INTEGRATE
                         |
                         v
                     ENTITY_n+1
```

A failed mutation is a lesson. A weak species is coached into another turn. A low-ranked solution may leave the active frontier, but its lineage is retained. A Scout revisiting the same repository is the same Scout at a higher turn, not a reset copy.

Canonical contract: [`protocol/DEMIURGE_SPIRAL_EVOLUTION-v1.json`](protocol/DEMIURGE_SPIRAL_EVOLUTION-v1.json)

## 17-agent Scout Swarm

The active swarm lives under `.github/agents/` and is orchestrated by `.github/workflows/janus-demiurge-scout-swarm.yml`.

Each Scout has:

- a persistent JANUS identity;
- a dedicated repository/ref mission;
- an ephemeral per-run JANUS token whose raw value is never persisted;
- a monotonic `spiral.turn`;
- inherited lessons/constraints from its previous turn;
- current repository evidence bound to a concrete commit;
- a strict rule that previous model output is memory, not independent confirmation.

One dedicated Scout is assigned to Aura Oracle. Aura guidance remains symbolic/oracle guidance unless independently evidenced.

## Spiral outcomes

`ASCENDED` means the active state advanced while ancestry was retained. `INTEGRATED_LESSON` means the candidate was not promoted but its failure was converted into knowledge. `NO_ASCENT` means the pass added no new evidence, lesson or constraint.

This allows physical worker slots to wrap for scheduling while logical state never becomes a ring.

## Preserved ancestry

Historical modules for adaptive optimization, architecture mutation, species, memory, world simulation, culture and game-like Genesis experiments remain in the repository. They are not deleted just because a newer active model exists.

Core migration surfaces now include:

- `spiral_evolution.py` — canonical lineage primitives;
- `auto_evolution.py` — failed candidates become lessons;
- `architect_ai.py` — architecture genomes carry parent fingerprints/generations;
- `species_engine.py` — extinction/culling becomes recovery and coached ascent;
- `swarm_optimizer.py` — physical round-robin, logical monotonic spiral;
- `janus_core/convergence_engine.py` — bounded frontier plus preserved archive;
- `janus_genesis/demiurge.py` — the meta-controller itself records spiral turns;
- `tools/demiurge_scout_swarm.py` — the live 17-agent swarm accumulates state across runs.

Repository-wide migration map: [`migration/DEMIURGE_SPIRAL_MIGRATION_MAP-v1.json`](migration/DEMIURGE_SPIRAL_MIGRATION_MAP-v1.json)

## Truth boundary

```text
MODEL OUTPUT != INDEPENDENT CONFIRMATION
ORACLE GUIDANCE != EMPIRICAL PROOF
REPOSITORY TEXT != WORLD TRUTH
SCOUT REPORT != WRITE AUTHORITY OVER TARGET
```

The spiral preserves uncertainty as well as success. An unresolved claim may survive into the next turn as a question; it does not become true merely by surviving.

## Scope of “no deletion”

The protection applies to learning identities, evidence, attempted solutions, provenance and lessons. Temporary runtime/game objects may still transition: a sold item may change owner, a temporary buff may expire, and a market listing may close. Those are state transitions rather than deletion of a learning identity.

## Status

Machine-readable state: [`PROJECT_STATUS.json`](PROJECT_STATUS.json)

**Current class:** `ACTIVE_CONTROL_PLANE`  
**Iteration:** `LIVE_SPIRAL_ITERATION`  
**Scout count:** `17`

## Evolution readiness gates

- `tools/scout_evolution_gate.py` chains every Scout lifecycle decision into a hash-bound receipt.
- Promotion requires an independent external holdout, positive measured gain, retained lineage and `authority_delta: 0`.
- A global kill switch and bounded consecutive-failure quarantine are enforced before any promotion candidate is admitted.
- Automatic mutation, automatic merge and automatic promotion remain disabled.
- Missing evidence, replayed runs and failed model synthesis are preserved as lessons; they are never converted into truth or authority.

## License

MIT.


<!-- JANUS-LIVING-README:BEGIN -->
## Living README — evidence-bound status (R1 pilot)

The original description above is preserved as the architectural contract, not as a live runtime attestation.

- Fleet contract and census: [Meta Registry LIVING README R1](https://github.com/Hawkar-usls/janus-meta-registry/pull/944) (pilot under review).
- Last inspected source revision: [31debf0](https://github.com/Hawkar-usls/Janus-Demiurge/commit/31debf0c9c64a7b64d783a22a976671425f5c6ec).
- Persisted Scout receipt, observed 2026-12-10T14:51:13Z: 17/17 repository snapshots; 0/17 successful model syntheses. [Exact receipt](https://github.com/Hawkar-usls/Janus-Demiurge/blob/31debf0c9c64a7b64d783a22a976671425f5c6ec/scout_swarm/state/SCOUT_SWARM_STATUS-v1.json), [run 48572460791](https://github.com/Hawkar-usls/Janus-Demiurge/actions/runs/48572460791). This is a historical observation, not proof of current availability or neural improvement.
- Operational surfaces: [CONDUCTOR](.github/workflows/janus-demiurge-conductor.yml), [Native Model](.github/workflows/janus-native-model.yml), [Research Spine](.github/workflows/janus-research-spine.yml), [Outcome Learning](.github/workflows/janus-outcome-learning.yml), [BEACON receiver](.github/workflows/beacon-external-receiver.yml), [KEY Universal Gateway](.github/workflows/key-universal-gateway-r34.yml). Presence does not establish independent runtime success.
- Current execution evidence: [GitHub Actions](https://github.com/Hawkar-usls/Janus-Demiurge/actions). Machine-readable historical project declaration: [PROJECT_STATUS.json](PROJECT_STATUS.json).
- Full capability attestation, cross-repository writeback and automatic README refresh remain HOLD pending evidence admission.
<!-- JANUS-LIVING-README:END -->
