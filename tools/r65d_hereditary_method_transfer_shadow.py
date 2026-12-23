"""Read-only R65D hereditary-method provenance audit. Never grants training authority."""
import argparse
import json
from pathlib import Path
from janus_model.extensions import temporal_address as t

STATE = Path("janus_model/state/JANUS_MODEL_STATE.json")
HISTORY = Path("janus_model/state/TEMPORAL_ALLOCATION_R32.json")
RECEIPTS = Path("janus_model/receipts")
SOURCE_RUN = "49035906207"
REJECTED_RUNS = ("49078977940", "49603465657")

def audit(state_path=STATE, history_path=HISTORY, receipts=RECEIPTS):
    state = json.loads(Path(state_path).read_text())
    prior = json.loads(Path(history_path).read_text())
    if prior.get("seal") != t.digest({k:v for k,v in prior.items() if k != "seal"}):
        raise ValueError("PHYLOGENESIS_HISTORY_SEAL_INVALID")
    entries = prior["history"]
    if len({e["run"] for e in entries}) != len(entries):
        raise ValueError("DUPLICATE_RUN")
    source = next((e for e in entries if e["run"] == SOURCE_RUN), None)
    if source is None:
        raise ValueError("SOURCE_HISTORY_MISSING")
    def verify_receipt(entry):
        path = Path(receipts) / ("training-" + entry["run"] + ".json")
        raw = json.loads(path.read_text())
        if (t.digest(raw) != entry["receipt_sha256"]
            or raw["parent_checkpoint_sha256"] != entry["parent"]
            or raw["status"] != entry["candidate_status"]
            or raw["steps"] != entry["steps"]):
            raise ValueError("RECEIPT_HISTORY_MISMATCH:" + entry["run"])
        return raw
    birth = verify_receipt(source)
    parent = state["checkpoint_sha256"]
    if (birth["status"] != "PROMOTED" or birth["promotion_gate"]["promote"] is not True
        or birth["candidate_checkpoint_sha256"] != parent
        or source["candidate_status"] != "PROMOTED"):
        raise ValueError("BIRTH_PROVENANCE_INVALID")
    rejected = []
    for run in REJECTED_RUNS:
        entry = next((e for e in entries if e["run"] == run), None)
        if entry is None or entry["parent"] != parent or entry["candidate_status"] != "REJECTED":
            raise ValueError("REJECTED_TRIAL_MISSING:" + run)
        receipt = verify_receipt(entry)
        rejected.append({"run":run,"steps":entry["steps"],"executed":entry["executed"],
                         "executed_lr":entry.get("executed_lr"),
                         "receipt_sha256":entry["receipt_sha256"],
                         "promotion_reason":receipt.get("promotion_reason"),
                         "gate_reason":receipt.get("promotion_gate",{}).get("reason")})
    target = [e for e in entries if e["parent"] == parent]
    bounded = [e for e in target if e["executed"] in ("ACQUIRE","REFLECT") and e["steps"] == 24]
    valid_source_method = (source["executed"] in ("ACQUIRE","REFLECT")
                           and source.get("executed_lr") in (.00003,.000015))
    return {
        "schema":"janus.r65d.hereditary.method.transfer.shadow.v1",
        "status":"SHADOW_ONLY_NO_TRAINING_AUTHORITY",
        "parent_checkpoint_sha256":parent,
        "birth":{"run":SOURCE_RUN,"parent_checkpoint_sha256":source["parent"],
                 "candidate_checkpoint_sha256":birth["candidate_checkpoint_sha256"],
                 "receipt_sha256":source["receipt_sha256"],
                 "executed":source["executed"],"executed_lr":source.get("executed_lr"),
                 "steps":source["steps"],"promotion_gate":True},
        "transfer_probe_birth_method_eligible":valid_source_method,
        "target_bounded_24_step_observations":len(bounded),
        "rejected_r65d":rejected,
        "required_next_evidence":"INDEPENDENT_METHOD_TRANSFER_VALIDATION",
        "grants_training_authority":False,
        "grants_promotion_authority":False,
        "modifies_training_budget":False,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", help="Optional JSON report; no model or registry writes")
    args = parser.parse_args()
    result = audit()
    rendered = json.dumps(result,sort_keys=True,indent=2)+"\n"
    if args.output:
        path=Path(args.output)
        if path.resolve() in (STATE.resolve(),HISTORY.resolve()):
            raise ValueError("READ_ONLY_PROTECTED_PATH")
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(rendered)
    else:
        print(rendered,end="")

if __name__ == "__main__":
    main()
