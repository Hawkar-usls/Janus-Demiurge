"""Audit historical R32/R35 evidence without training or new workflow runs.

Runs on existing local checkout and any already restored historical receipts.
Never treats selected questions or model scores as utility labels.
"""
import argparse
import json
from pathlib import Path
from tools import temporal_epistemic_economy_r38 as economy
from janus_model.extensions import temporal_address as temporal

def audit(state_path: Path, inquiry_dir: Path):
    state = json.loads(state_path.read_bytes())
    if state.get("seal") != temporal.digest({k:v for k,v in state.items() if k!="seal"}):
        raise ValueError("historical state seal mismatch")
    verified = []
    missing = []
    seen = set()
    for event in state["history"]:
        run, attempt = str(event["run"]), str(event["attempt"])
        path = inquiry_dir / (run + "-" + attempt + ".json")
        if not path.exists():
            missing.append({"run":run,"attempt":attempt})
            continue
        q = json.loads(path.read_bytes())
        if not temporal.verified(q) or q.get("authority") is not False:
            raise ValueError("unverified R32 receipt: "+run)
        if q.get("run") != run or q.get("attempt") != attempt:
            raise ValueError("run identity mismatch: "+run)
        if q.get("feedback_sha256") != temporal.digest(event) or q.get("plan_sha256") != event.get("plan_sha256"):
            raise ValueError("historical event mismatch: "+run)
        if q["sha256"] in seen:
            continue
        seen.add(q["sha256"])
        resource = q.get("resource_accounting")
        cost_ns = None
        if resource is not None:
            if not temporal.verified(resource) or resource.get("paid_calls") != 0:
                raise ValueError("unverified cost receipt: "+run)
            if resource.get("scope") == "CHECKOUT_TO_ANSWER_SAME_RUNNER" and resource.get("permutations") == 6:
                cost_ns = resource.get("observed_job_prefix_ns")
                if type(cost_ns) is not int or cost_ns <= 0:
                    raise ValueError("invalid measured cost")
        verified.append({"run":run,"attempt":attempt,"question":q.get("selected"),
                         "receipt_sha256":q["sha256"],"observed_job_prefix_ns":cost_ns})
    observed = [x for x in verified if x["observed_job_prefix_ns"] is not None]
    # No causal comparison without prospective matched outcome labels.
    return {"schema":"janus.aura_akinator_markov.historical_audit.r1",
            "status":"HOLD_NO_MATCHED_UTILITY_LABELS",
            "verified_r32_receipts":len(verified),
            "measured_cost_receipts":len(observed),
            "missing_r32_receipts":len(missing),
            "observations":verified,
            "missing":missing,
            "r35_matched_candidate_pairs":None,
            "cortex_improvement":None,
            "compute_savings":None,
            "new_gradient_updates":0,
            "training_authorized":False,
            "allocation_authorized":False,
            "evidence_authority":False}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--state",type=Path,default=economy.STATE)
    parser.add_argument("--inquiries",type=Path,default=economy.STATE.parent/"temporal-akinator-r32")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    result=audit(args.state,args.inquiries)
    output=json.dumps(result,sort_keys=True,indent=2)+"\n"
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(output)
    else:
        print(output)

if __name__=="__main__":
    main()
