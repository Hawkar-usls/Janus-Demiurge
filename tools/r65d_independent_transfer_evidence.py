"""Independent, read-only R65D method-transfer evidence gate.

Historical receipt hashes establish provenance, NOT optimizer/RNG continuity.
No training, no budget mutation, no promotion, and no implicit admission.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tools.r65d_hereditary_method_transfer_shadow import audit

def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def assess():
    historical = audit()
    birth = historical["birth"]
    if birth["executed"] != "NATIVE_EXISTING_PROFILE":
        raise ValueError("BIRTH_METHOD_IDENTITY_CHANGED")
    if historical["transfer_probe_birth_method_eligible"]:
        raise ValueError("UNEXPECTED_LEGACY_METHOD_ELIGIBILITY")
    receipt = json.loads((Path("janus_model/receipts") / ("training-" + birth["run"] + ".json")).read_text())
    continuity = receipt.get("continuity", {})
    inherited_receipt = continuity.get("receipt", {})
    # A continuity receipt hash is NOT evidence that all optimizer moments and RNG
    # streams can be restored and compared against the parent state.
    required = {
        "parent_weights_sha256": False,
        "parent_adamw_moments_sha256": False,
        "parent_adamw_step": False,
        "parent_python_rng_sha256": False,
        "parent_torch_rng_sha256": False,
        "parent_batch_rng_sha256": False,
        "independent_replay_comparison": False,
        "survive_retention_attestation": False,
        "independent_maat_attestation": False,
    }
    return {
        "schema": "janus.r65d.method-transfer.independent-evidence.v1",
        "status": "METHOD_ADMISSION_HOLD",
        "birth_method": birth["executed"],
        "birth_run": birth["run"],
        "g66_checkpoint_sha256": historical["parent_checkpoint_sha256"],
        "historical_receipt_sha256": birth["receipt_sha256"],
        "continuity_receipt_present": bool(inherited_receipt.get("sha256")),
        "continuity_receipt_is_full_optimizer_rng_proof": False,
        "required_independent_evidence_verified": required,
        "missing_evidence": sorted(k for k, verified in required.items() if not verified),
        "independent_transfer_proven": False,
        "grants_training_authority": False,
        "grants_promotion_authority": False,
        "modifies_training_budget": False,
        "gradient_updates_executed": 0,
    }

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    args = p.parse_args()
    result = assess()
    output = Path(args.output).resolve()
    protected = [Path("janus_model/state").resolve(), Path("janus_model/receipts").resolve()]
    if any(output == root or root in output.parents for root in protected):
        raise ValueError("PROTECTED_OUTPUT_PATH")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

if __name__ == "__main__":
    main()
