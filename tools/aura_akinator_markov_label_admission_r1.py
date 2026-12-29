"""Fail-closed provenance audit for question-utility labels and Markov calibration.

Only real historical receipts are read. Method-pair utility is NOT question utility.
No exam data, training, or inferred labels are admitted.
"""
import argparse
import json
from collections import Counter
from pathlib import Path
from janus_model.extensions import temporal_address as temporal

def assess(state_path: Path):
    state=json.loads(state_path.read_bytes())
    if state.get("seal") != temporal.digest({k:v for k,v in state.items() if k!="seal"}):
        raise ValueError("STATE_SHA256_MISMATCH")
    rows=state.get("curiosity_history",[])
    statuses=Counter()
    costs=0
    method_pair_utilities=0
    eligible=[]
    for row in rows:
        if row.get("seal") != temporal.digest({k:v for k,v in row.items() if k!="seal"}):
            raise ValueError("R35_SHA256_MISMATCH")
        if row.get("authority") is not False:
            raise ValueError("R35_AUTHORITY_VIOLATION")
        statuses[row.get("status","UNKNOWN")]+=1
        if isinstance(row.get("question_cost_seconds"),(int,float)) and row["question_cost_seconds"]>0:
            costs+=1
        if row.get("status") in ("MATCHED_LOCAL_METHOD_PAIR","MATCHED_CANDIDATE_PAIR") and isinstance(row.get("delta_candidate_utility"),(int,float)):
            method_pair_utilities+=1
        # Requires an independent, precommitted question-specific outcome
        # with source identity, observation timing and held-out provenance.
        # Historical R35 method-pair labels never satisfy this contract.
    return {
        "schema":"janus.aura_akinator_markov.label_admission.r1",
        "status":"HOLD_NO_INDEPENDENT_QUESTION_UTILITY_LABELS",
        "historical_r35_receipts":len(rows),
        "r35_status_counts":dict(sorted(statuses.items())),
        "observed_question_costs":costs,
        "method_pair_utility_values_not_question_labels":method_pair_utilities,
        "admitted_independent_question_utility_labels":len(eligible),
        "calibrated_markov_transition_rows":0,
        "calibration_status":"INCONCLUSIVE_NO_ADMISSIBLE_LABELS",
        "sealed_exam_used":False,
        "new_gradient_updates":0,
        "allocation_authorized":False,
        "evidence_authority":False
    }

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--state",type=Path,default=Path("janus_model/state/TEMPORAL_ALLOCATION_R32.json"))
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    result=assess(a.state)
    output=json.dumps(result,sort_keys=True,indent=2)+"\\n"
    if a.out:
        a.out.parent.mkdir(parents=True,exist_ok=True)
        a.out.write_text(output)
    else:
        print(output)

if __name__=="__main__":
    main()
