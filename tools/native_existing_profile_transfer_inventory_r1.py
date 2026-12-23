"""Fail-closed, read-only method-identity and hereditary-transfer evidence inventory.

Never authorizes training; independent G67 parent custody remains a separate job.
"""
import json
from pathlib import Path
from tools.r65d_hereditary_method_transfer_shadow import audit as shadow

ROOT = Path("janus_model")
CUSTODY = Path("tools/maat_g67_parent_r1.py")

def inspect():
    historical = shadow()
    birth = historical["birth"]
    if birth["executed"] != "NATIVE_EXISTING_PROFILE":
        raise ValueError("HISTORICAL_METHOD_IDENTITY_CHANGED")
    if birth["promotion_gate"] is not True:
        raise ValueError("BIRTH_NOT_PROMOTED")
    source = CUSTODY.read_text()
    required = (
        "c.restore(", "torch.equal(", "opt.state_dict()", "random.getstate()",
        "torch.get_rng_state()", "gen.get_state()", "optimizer_step",
        "gradient_updates", "runtime_compatibility"
    )
    missing = [token for token in required if token not in source]
    if missing:
        raise ValueError("CUSTODY_IMPLEMENTATION_MISSING:" + ",".join(missing))
    return {
        "schema": "janus.native_existing_profile.transfer_evidence_inventory.r1",
        "historical_method": birth["executed"],
        "birth_run": birth["run"],
        "birth_candidate_checkpoint_sha256": birth["candidate_checkpoint_sha256"],
        "historical_promotion": True,
        "rejected_trials_preserved": [r["run"] for r in historical["rejected_r65d"]],
        "existing_parent_cold_restore_implementation": str(CUSTODY),
        "cold_restore_source_checks_present": True,
        "cold_restore_executed_by_this_audit": False,
        "independent_attestation_required": True,
        "independent_attestation_verified_by_this_audit": False,
        "method_transfer_verified": False,
        "method_admission": "HOLD",
        "training_authority": False,
        "gradient_updates": 0,
        "survive": "NOT_RUN",
        "maat_candidate_exam": "NOT_RUN",
        "g67": "HOLD",
        "next_evidence": "INDEPENDENT_G67_PARENT_CUSTODY_RECEIPT_AND_RUNTIME_COMPATIBILITY"
    }

if __name__ == "__main__":
    print(json.dumps(inspect(), sort_keys=True, indent=2))
