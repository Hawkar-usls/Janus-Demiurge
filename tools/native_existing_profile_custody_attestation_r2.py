"""Independent fail-closed attestation of the archived G66 parent custody receipt.

This validates historical method provenance and an actual independent readback.
It never grants method admission, candidate inheritance or training authority.
"""
import argparse
import json
from pathlib import Path
from tools.r65d_hereditary_method_transfer_shadow import audit as historical_audit

EXPECTED_RUN = "51441566524"
EXPECTED_COMMIT = "2c4a5fdf9ea59c4393eb62ff85c0bb24b53c505a"
EXPECTED_SOURCE_RUN = "49035906207"
RUNTIME_FIELDS = ("python", "torch", "machine", "threads", "interop_threads", "deterministic", "mkldnn")

def attest(receipt):
    history = historical_audit()
    birth = history["birth"]
    checks = {
        "historical_method_identity": birth["executed"] == "NATIVE_EXISTING_PROFILE",
        "historical_promotion": birth["promotion_gate"] is True,
        "historical_birth_run": birth["run"] == EXPECTED_SOURCE_RUN,
        "receipt_schema": receipt.get("schema") == "janus.maat.g67.parent_custody_readback.r1",
        "receipt_run": str(receipt.get("run")) == EXPECTED_RUN,
        "receipt_commit": receipt.get("evaluator_commit") == EXPECTED_COMMIT,
        "receipt_source_run": str(receipt.get("source_run")) == EXPECTED_SOURCE_RUN,
        "exact_parent_cold_restore": receipt.get("status") == "PARENT_EXACT_COLD_RESTORE_PASS__CANDIDATE_HEREDITY_HOLD",
        "optimizer_step": receipt.get("optimizer_step") == 24,
        "optimizer_state_present": isinstance(receipt.get("optimizer_parameter_states"), int) and receipt["optimizer_parameter_states"] > 0,
        "optimizer_digest_present": isinstance(receipt.get("optimizer_sha256"), str) and len(receipt["optimizer_sha256"]) == 64,
        "weights_digest_present": isinstance(receipt.get("weights_sha256"), str) and len(receipt["weights_sha256"]) == 64,
        "rng_all_restored": all(receipt.get("rng_restored", {}).get(k) is True for k in ("python", "torch", "sampler")),
        "runtime_all_compatible": all(receipt.get("runtime_compatibility", {}).get(k) is True for k in RUNTIME_FIELDS),
        "zero_gradient_updates": type(receipt.get("gradient_updates")) is int and receipt["gradient_updates"] == 0,
        "no_production_authority": receipt.get("production_authority") is False,
        "no_candidate_claim": receipt.get("candidate_inheritance_verified") is False,
        "full_exam_still_hold": receipt.get("full_heredity_exam") == "HOLD",
    }
    return {
        "schema": "janus.native_existing_profile.independent_custody_attestation.r2",
        "source_run": EXPECTED_RUN,
        "historical_method": birth["executed"],
        "checks": checks,
        "status": "PARENT_CUSTODY_EVIDENCE_PASS_METHOD_ADMISSION_HOLD" if all(checks.values()) else "INVALID_EVIDENCE_HOLD",
        "method_transfer_proven": False,
        "method_admission": "HOLD",
        "training_authority": False,
        "candidate_inheritance_verified": False,
        "g67": "HOLD",
        "next_evidence": "INDEPENDENT_TRAINER_METHOD_COMPATIBILITY_AND_R8_CORPUS_ADMISSION",
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = attest(json.loads(Path(args.receipt).read_text()))
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(json.dumps(result, sort_keys=True))
    if result["status"] != "PARENT_CUSTODY_EVIDENCE_PASS_METHOD_ADMISSION_HOLD":
        raise SystemExit(1)

if __name__ == "__main__":
    main()
