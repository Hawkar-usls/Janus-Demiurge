# JANUS Ennead Lattice R0 — isolated research prototype

Status: **EXPERIMENTAL / NOT INTEGRATED INTO LIVE ROUTING**.

This branch translates the visual proposal into deterministic, falsifiable primitives. It does not encode claims about biological DNA, physical resonance, consciousness, or hidden physical effects.

## Hypotheses kept separate

1. **142857 cyclic core** — the six rotations of the repetend of 1/7 are a finite phase-label set. The code checks arithmetic/cyclic invariants; it does not assume they improve task solving.
2. **Ennead** — nine states form a directed ring. This is a graph topology, not a claim that nine is universally privileged.
3. **Pillars 7 and 12** — each state is represented by residues modulo 7 and 12. Since the moduli are coprime, the pair is injective over any interval shorter than 84. This is a coordinate encoding, not a biological 12-strand-DNA claim.
4. **Combined route** — combines the three labels without assigning a winner.

## API

- `baseline_route`: identity/control route.
- `cyclic_route`: phase label from the 142857 rotations.
- `ennead_route`: next state on the nine-node ring.
- `dual_pillar_route`: residue pair modulo 7 and 12.
- `combined_route`: returns all component outputs side by side.

## Falsification / test boundary

Unit tests establish only arithmetic and implementation invariants. They are not a benchmark of JANUS capability. A later controlled experiment must compare all arms on the same frozen task set, data, compute budget, seeds, and scoring code, including an unmodified baseline and negative controls. Promotion requires measured improvement plus retention of prior abilities; otherwise keep the result negative or inconclusive.

No model weights, production routes, workflows, schedules, or active memory are modified by this prototype.
