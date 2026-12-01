# BEACON R2.8G.2 native provenance verifier

Research only; no integration into Receiver or CAS. Issue #824 is the qualification contract.
The independent registry and challenge are supplied as external trust inputs: canonical JSON SHA-256 pins must be obtained by an independent reviewer, not from an untrusted package. This CLI cannot verify their external ratification or trusted clock. No production registry or real operator keys are enrolled.

Registry schema: graph maps each declared dependency ID to parent IDs; keys map key ID to operator, graph node, raw 32-byte Ed25519 public key (canonical base64), integer UTC epoch validity bounds, revoked flag. used_nonces is a pinned external consumed-nonce list; the verifier is read-only and cannot append to it. Unknown parents and cycles reject. Self-declared disjoint graphs do not establish real independence. Separate keys and operators and disjoint transitive declared dependencies are necessary structural tests only. No automatic release from a previous conflict is implemented.

Challenge schema: nonce, issued_at, expires_at (maximum 24h), input_sha256, code_sha256, kind DETERMINISTIC_CANARY_REPRODUCTION. Receipt payload binds registry/challenge hashes, key ID, observed_at, output digest. Sign exactly ASCII domain JANUS-BEACON-ANCHOR-RECEIPT-V1 followed by a zero byte and canonical JSON (Python json.dumps sort_keys=True, separators comma/colon, ensure_ascii=True, no NaN). Receipt envelope adds canonical base64 signature and bounded output bytes. This typed scheme is distinct from SNAP/AIFC; do not reinterpret old signatures. Output hash is checked, not proof that code was executed or retained outside GitHub. For comparable valid receipts with unequal output digest, CONFLICT_HOLD. No prior-conflict ledger or external time proof implemented.

Run: python3 -m tools.beacon_native_provenance_verifier --registry registry.json --registry-sha256 PIN --challenge challenge.json --challenge-sha256 PIN --receipts receipts.json --as-of UTC_EPOCH

Test keys are generated only inside ephemeral test directories. No real keys, resources, external calls or enrollment. The isolated PR-only CI has no write permissions or shared BEACON Receiver concurrency group. Success can establish software behavior only, never independence, trusted chronology, execution attestation or durable replay protection.
