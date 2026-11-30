# R2.7B.6 — Transactional sensory proof (research only)

The pause experiment uses a fixture-only control file on the same Git ref as memory. A pause commit and a prepared memory commit compete as siblings; no force pushes. A pause+resume advances the epoch, so stale proposals cannot be restored. This is a design experiment, not an administrative live interlock: GitHub variables are still snapshots and production branch protection and operator path would need a separate admission.

The receipt verifier reads only an explicitly supplied history ref. It checks immediate first-parent ancestry, exact four-file hashes, path scope, full trace reconstruction, exact event/context and the existing CAS/causal validation. It cannot authenticate externally supplied event metadata; independent platform retrieval is required. It fails closed if a proof is absent or inconsistent. No automatic write or replay; no external attestation claim.

CI is PR-only, network-isolated, with no credentials persisted and contents read. No main receiver, state branch, automation, schedule, token, or permission changes. No live autonomous exam credit. Do not merge before independent review.
