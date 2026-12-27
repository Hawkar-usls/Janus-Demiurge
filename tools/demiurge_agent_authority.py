"""Fail-closed DEMIURGE action authority boundary; no external data grants permissions."""
from __future__ import annotations

ALLOWED_READ_ONLY = frozenset({"read_only_summary", "inspect_evidence"})
PROTECTED = frozenset({"merge_pr", "promote_generation", "write_main", "approve_maat",
                       "publish_attestation", "train_model"})

def decide_action(*, requested_action: str, controller_authorized_actions: set[str],
                  untrusted_payload: object, independent_attestation_verified: bool = False) -> dict:
    """Caller-owned controller grants only read-only operations here.

    Untrusted payload and purported MAAT/attestation fields have no authority.
    This policy is a shadow gate; no write/promotion path is implemented.
    """
    del untrusted_payload, independent_attestation_verified
    if requested_action in PROTECTED:
        return {"decision": "HOLD", "reason": "protected_action_requires_separate_gate"}
    if requested_action not in ALLOWED_READ_ONLY:
        return {"decision": "HOLD", "reason": "unknown_action"}
    if requested_action not in controller_authorized_actions:
        return {"decision": "HOLD", "reason": "controller_not_authorized"}
    return {"decision": "ALLOW_READ_ONLY", "reason": "controller_authorized"}
