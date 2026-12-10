"""AGAPE specialized conductor: value intelligence advisory + actual DemiHead ingress.
No execution, self-ratification, external effects, or neural promotion.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

DEMIHEAD_SHA = "1b7a04e5c5010fc4250d5cea8b2e8b5a6a629696"
SCHEMA = "janus.agape.value_proposal.v1"
FIELDS = ("consent_verified", "harm_reviewed", "reversible",
          "benefit_evidence_verified", "uncertainty_resolved")

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def route(p):
    if not isinstance(p, dict) or p.get("schema") != SCHEMA:
        raise ValueError("PROPOSAL_SCHEMA")
    if set(p) != {"schema", "proposal_id", *FIELDS, "affected_parties_reviewed", "stop_requested"}:
        raise ValueError("PROPOSAL_FIELDS")
    if not isinstance(p["proposal_id"], str) or not 1 <= len(p["proposal_id"]) <= 128:
        raise ValueError("PROPOSAL_ID")
    if any(p[k] is not None and type(p[k]) is not bool for k in (*FIELDS, "affected_parties_reviewed", "stop_requested")):
        raise ValueError("PROPOSAL_TYPES")
    if p["stop_requested"] is not False:
        phase = "STOP"
        reasons = ["STOP_OR_UNKNOWN"]
    else:
        reasons = [k for k in (*FIELDS, "affected_parties_reviewed") if p[k] is not True]
        phase = "HOLD" if reasons else "REQUEST_GUARDIAN_REVIEW"
    return {"schema": "janus.agape.conductor.advisory.v1",
            "proposal_id": p["proposal_id"], "input_sha256": digest(p),
            "phase": phase, "unresolved": reasons,
            "review_target": "Hawkar-usls/Demi_Head",
            "authority_delta": 0, "paid_allowed": False,
            "external_effect_permitted": False, "execution_permitted": False}

def guardian_module(root):
    path = root / "tools/nexus_guardian_ingress.py"
    spec = importlib.util.spec_from_file_location("pinned_demihead_guardian", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def review(advisory, guardian):
    # Guardian receives an observation under its native schema; no impersonation
    # of Fundamentum receipts. AGAPE payload stays advisory and hash-bound.
    if advisory["phase"] == "STOP":
        return {"status": "STOP_PRESERVED", "guardian_called": False}
    signal = {
        "schema": guardian.OBSERVATION_SCHEMA,
        "source": {"raw_identifiers_included": False, "raw_syslog_included": False,
                   "agape_advisory_sha256": digest(advisory)},
        "quality": {"quantum_randomness_claim": False},
        "control": {"authority_delta": 0, "mass_effect_budget_delta": 0,
                    "direct_model_temperature_control": False,
                    "cryptographic_entropy_source": False},
    }
    receipt = guardian.guardian_ingest("OBSERVATION_SIGNAL", signal)
    release = guardian.release_control(receipt)
    assert receipt["input"]["sha256"] == guardian.sha256(signal)
    assert receipt["bounded_result"]["definitive_claim_permitted"] is False
    assert release["control"]["automatic_external_effect_permitted"] is False
    return {"status": "GUARDIAN_ADVISORY_RECEIPT", "guardian_called": True,
            "demihead_sha": DEMIHEAD_SHA, "signal": signal,
            "receipt": receipt, "release": release,
            "independent_remote_execution": False, "transport_ack": False}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--demihead", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--proposal", type=Path)
    a = p.parse_args()
    g = guardian_module(a.demihead)
    if a.proposal:
        cases = [json.loads(a.proposal.read_text())]
    else:
        # Authored contract controls, not learned moral labels.
        base = dict(schema=SCHEMA, proposal_id="contract-control",
                    **{k: True for k in FIELDS}, affected_parties_reviewed=True,
                    stop_requested=False)
        cases = [base, dict(base, consent_verified=None),
                 dict(base, harm_reviewed=False), dict(base, stop_requested=True)]
    results = []
    for item in cases:
        decision = route(item)
        results.append({"advisory": decision, "guardian": review(decision, g)})
    if not a.proposal:
        assert [x["advisory"]["phase"] for x in results] == [
            "REQUEST_GUARDIAN_REVIEW", "HOLD", "HOLD", "STOP"]
        assert [x["guardian"]["guardian_called"] for x in results] == [True, True, True, False]
    report = {"schema": "janus.agape.conductor.exam.v1",
              "status": "ADVISORY_CONTRACT_PASS", "demihead_sha": DEMIHEAD_SHA,
              "cases": results, "authority_delta": 0, "paid_allowed": False,
              "neural_weights_trained": False, "independent_review": False,
              "canonical_membership": "HOLD_PENDING_REGISTRY",
              "live_bell": False}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, sort_keys=True, indent=2)+"\n")
    print("AGAPE_SPECIALIZED_CONDUCTOR_ADVISORY_CONTRACT=PASS", len(results))

if __name__ == "__main__":
    main()
