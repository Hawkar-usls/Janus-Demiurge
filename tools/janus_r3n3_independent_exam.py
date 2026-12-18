"""Independent R3N3 competitive learning exam; no training or promotion."""
import json,torch
from tools import janus_hash_crystal_matched_r1 as h
from tools import registry_assimilation_r1 as r1
from tools.janus_r3m_first_token_margin import first_token
from tools import registry_assimilation_continuation_r2 as r2
from janus_model import train_registry as n
from janus_model.extensions import native_continuity as c,generation67_proof as g67
def main():
    h.scope();q=h.validate_plan();receipt=h.sealed(h.OUT/"r3n3-training.json")
    h.NEED(receipt["plan"]==q["sha256"] and receipt["production_authority"] is False,"R3N3_TRAIN_BIND")
    fresh,fit,held,facts=h.inputs(q)
    parent,_,_=h.recover_parent();old=parent.config.context_length
    held_batch=[r2.at(z,0,old) for z in held]
    fact_batch=[r1.fact_pair(z) for z in facts]
    ag=torch.Generator().manual_seed(int(g67.load_protocol()["frozen_contracts"].get("anchor_seed",1366)))
    stream=n.tokens(n.DEFAULT_ANCHOR)
    anchor=[n.batch_from(stream,8,old,ag) for _ in range(24)]
    before=r1.measure(parent,held_batch,fact_batch,anchor)
    oldfree=[h.greedy(parent,x,y) for x,y,_ in fact_batch]
    outcomes={}
    for arm in ("CONTROL","COMPETITIVE"):
        info=receipt["arms"][arm]
        model,_=n.load_checkpoint(h.OUT/("R3N3_"+arm)/"candidate.pt",expected_sha256=info["sha256"])
        model.eval();after=r1.measure(model,held_batch,fact_batch,anchor)
        free=[h.greedy(model,x,y) for x,y,_ in fact_batch]
        regression={k:after["protected_groups"][k]/v-1 for k,v in before["protected_groups"].items()}
        anchor_delta=after["anchor_nll"]/before["anchor_nll"]-1
        retained=all(z<=h.RISK for z in regression.values()) and anchor_delta<=h.RISK and all(not b or a for b,a in zip(oldfree,free)) and all(not b["exact_teacher_forced"] or a["exact_teacher_forced"] for b,a in zip(before["semantic_rows"],after["semantic_rows"]))
        new=sum(not b and a for b,a in zip(oldfree,free))
        ranks=[first_token(model,x,y) for x,y,_ in fact_batch]
        outcomes[arm]={"mean_first_rank":sum(v["correct_token_rank"] for v in ranks)/len(ranks),"first_top1":sum(v["predicted_first_token_correct"] for v in ranks),"first_top5":sum(v["top5_contains_correct"] for v in ranks),"first_top10":sum(v["top10_contains_correct"] for v in ranks),"mean_first_margin":sum(v["correct_minus_top_logit"] for v in ranks)/len(ranks),"accepted_steps":info["accepted"],"new_free_exact":new,
          "free_exact":sum(free),"retention_pass":retained,"anchor_regression":anchor_delta,
          "semantic_nll_gain":1-after["semantic_nll"]/before["semantic_nll"]}
    outcomes["COMPETITIVE"]["better_margin_than_control"]=outcomes["COMPETITIVE"]["mean_first_margin"]>outcomes["CONTROL"]["mean_first_margin"]
    outcomes["COMPETITIVE"]["better_rank_than_control"]=outcomes["COMPETITIVE"]["mean_first_rank"]<outcomes["CONTROL"]["mean_first_rank"]
    valid=receipt["equal_accepted_steps"] and outcomes["COMPETITIVE"]["retention_pass"] and outcomes["COMPETITIVE"]["new_free_exact"]>0
    status="RESEARCH_ACQUISITION_CANDIDATE__FORMAL_MAAT_HOLD" if valid else "HOLD_NO_PROVEN_MATCHED_ACQUISITION"
    h.save(h.OUT/"r3n3-exam.json",{"schema":"janus.r3n3.independent.exam.v1","plan":q["sha256"],
      "training_receipt":receipt["sha256"],"outcomes":outcomes,"matched_steps":receipt["equal_accepted_steps"],
      "new_unseen_exam":False,"exam_source":"FROZEN_PRIOR_SEMANTIC_HELD",
      "formal_maat_five_axis_pass":False,"production_authority":False,"status":status})
    print("R3N3_INDEPENDENT_EXAM",json.dumps({"outcomes":outcomes,"matched_steps":receipt["equal_accepted_steps"],"status":status},sort_keys=True),flush=True)
if __name__=="__main__":main()
