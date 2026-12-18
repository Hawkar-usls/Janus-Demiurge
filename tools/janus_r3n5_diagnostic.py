"""R3N.5 independent post-training root-cause and acquisition-gap audit.
No training, no mutation, no promotion, no changes to frozen MAAT gates.
"""
import json
from tools import janus_hash_crystal_matched_r1 as h
from tools import registry_assimilation_r1 as r1
from tools import registry_assimilation_continuation_r2 as r2
from tools.janus_r3m_first_token_margin import first_token
from janus_model import train_registry as n

def main():
    h.scope()
    q=h.validate_plan()
    trace=h.sealed(h.OUT/"r3n4-stepwise-retention.json")
    receipt=h.sealed(h.OUT/"r3n4-training.json")
    exam=h.sealed(h.OUT/"r3n4-exam.json")
    h.NEED(trace["plan"]==q["sha256"] and receipt["plan"]==q["sha256"] and exam["plan"]==q["sha256"],"R3N5_PLAN_BIND")
    h.NEED(not trace["production_authority"] and not receipt["production_authority"] and not exam["production_authority"],"R3N5_RESEARCH_ONLY")
    _,_,_,facts=h.inputs(q)
    parent,_,_=h.recover_parent()
    batch=[r1.fact_pair(z) for z in facts]
    baseline=[first_token(parent,x,y) for x,y,_ in batch]
    arms={}
    for arm in ("CONTROL","COMPETITIVE"):
        model,_=n.load_checkpoint(h.OUT/("R3N4_"+arm)/"candidate.pt",expected_sha256=receipt["arms"][arm]["sha256"])
        ranks=[first_token(model,x,y) for x,y,_ in batch]
        arms[arm]={
          "source_token_deltas":[{
            "source_sha256":facts[i]["sha256"],
            "rank_before":baseline[i]["correct_token_rank"],
            "rank_after":v["correct_token_rank"],
            "margin_before":baseline[i]["correct_minus_top_logit"],
            "margin_after":v["correct_minus_top_logit"],
            "top1_before":baseline[i]["predicted_first_token_correct"],
            "top1_after":v["predicted_first_token_correct"]}
            for i,v in enumerate(ranks)],
          "rejected_steps":[{
            "step":step["proposal"],
            "training_source_sha256":step[arm]["source_sha256"],
            "protected_gate":step[arm].get("protected_gate",{}),
            "reason":"PROTECTED_GATE" if not step[arm].get("protected_gate",{}).get("pass",True) else "TRAINING_TRANSACTION_OR_FIT_GATE"
          } for step in trace["exposure"] if not step[arm]["accepted"]],
          "accepted":receipt["arms"][arm]["accepted"],
          "retention_pass":exam["outcomes"][arm]["retention_pass"],
          "new_free_exact":exam["outcomes"][arm]["new_free_exact"]}
    report={"schema":"janus.r3n5.independent.diagnostic.v1","plan":q["sha256"],
      "trace_sha256":trace["sha256"],"exam_sha256":exam["sha256"],
      "arms":arms,"all_rejected_steps":[s["proposal"] for s in trace["exposure"] if any(not s[a]["accepted"] for a in arms)],
      "training_performed":False,"formal_maat_five_axis_pass":False,
      "production_authority":False,"status":"DIAGNOSIS_ONLY__G67_HOLD"}
    h.save(h.OUT/"r3n5-diagnostic.json",report)
    print("R3N5_DIAGNOSTIC",json.dumps(report,sort_keys=True),flush=True)
if __name__=="__main__":main()
