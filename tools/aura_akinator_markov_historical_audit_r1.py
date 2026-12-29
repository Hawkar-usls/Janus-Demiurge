"""Audit historical R32/R35 evidence without training or new workflow runs.

Runs on existing local checkout and any already restored historical receipts.
Never treats selected questions or model scores as utility labels.
"""
import argparse
import json
from pathlib import Path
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
    by_sha = {x["receipt_sha256"]: x for x in verified}
    r35 = []
    unmatched = []
    for item in state.get("curiosity_history", []):
        if item.get("seal") != temporal.digest({k:v for k,v in item.items() if k!="seal"}):
            raise ValueError("R35 historical seal mismatch")
        if item.get("authority") is not False:
            raise ValueError("R35 authority mismatch")
        qsha = item.get("question_sha256")
        if qsha is None:
            continue
        question = by_sha.get(qsha)
        if question is None:
            unmatched.append({"run":item.get("run"),"question_run":item.get("question_run")})
            continue
        if item.get("question_run") != question["run"]:
            raise ValueError("R35 question identity mismatch")
        if item.get("question_type") != question["question"]:
            raise ValueError("R35 question type mismatch")
        r35.append({"run":item["run"],"question_run":question["run"],
                    "question_sha256":qsha,"status":item.get("status"),
                    "question_type":item.get("question_type"),
                    "question_cost_seconds":item.get("question_cost_seconds"),
                    "delta_candidate_utility":item.get("delta_candidate_utility"),
                    "paired_updates":item.get("paired_updates",0)})
    eligible = [x for x in r35 if x["status"]=="MATCHED_CANDIDATE_PAIR"
                and isinstance(x["delta_candidate_utility"], (int,float))
                and isinstance(x["question_cost_seconds"], (int,float))
                and x["question_cost_seconds"]>0]
    # R35 candidate pairs are not matched Cortex-versus-R32 outcomes.
    # No causal comparison without prospective matched outcome labels.
    return {"schema":"janus.aura_akinator_markov.historical_audit.r1",
            "status":"HOLD_NO_MATCHED_UTILITY_LABELS",
            "verified_r32_receipts":len(verified),
            "measured_cost_receipts":len(observed),
            "missing_r32_receipts":len(missing),
            "observations":verified,
            "missing":missing,
            "r35_linked_receipts":len(r35),
            "r35_unmatched_question_refs":len(unmatched),
            "r35_status_counts":{k:sum(x["status"]==k for x in r35) for k in sorted(set(x["status"] for x in r35))},
            "r35_matched_candidate_pairs":len(eligible),
            "r35_observations":r35,
            "r35_unmatched":unmatched,
            "cortex_improvement":None,
            "compute_savings":None,
            "new_gradient_updates":0,
            "training_authorized":False,
            "allocation_authorized":False,
            "evidence_authority":False}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--state",type=Path,default=Path('janus_model/state/TEMPORAL_ALLOCATION_R32.json'))
    parser.add_argument("--inquiries",type=Path,default=Path("janus_model/state/temporal-akinator-r32"))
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
