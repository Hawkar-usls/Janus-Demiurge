"""R3M: independent first-token ranking and logit margin audit.

Read-only post-freeze diagnostic. No candidate training, heldout-driven
selection, checkpoint mutation or production promotion.
"""
import json,math,torch
from tools import janus_hash_crystal_matched_r1 as h
from tools import registry_assimilation_r1 as r1
from janus_model import train_registry as n

@torch.no_grad()
def first_token(model,x,y):
    model.eval()
    prefix=x[0,:int((y[0]==-100).sum())+1].tolist()
    target=y[0][y[0]!=-100].tolist()
    h.NEED(bool(prefix) and bool(target),"R3M_NONEMPTY_FACT")
    context=torch.tensor(prefix[-model.config.context_length:],dtype=torch.long)[None,:]
    logits,_=model(context)
    scores=logits[0,-1].float()
    truth=int(target[0]);pred=int(scores.argmax())
    rank=int((scores>scores[truth]).sum())+1
    top=scores[pred];correct=scores[truth]
    logit_margin=float(correct-top)
    log_probs=torch.log_softmax(scores,dim=-1)
    return {"correct_token_rank":rank,"predicted_first_token_correct":pred==truth,
       "correct_minus_top_logit":logit_margin,
       "correct_first_token_probability":float(log_probs[truth].exp()),
       "top_first_token_probability":float(log_probs[pred].exp()),
       "top5_contains_correct":rank<=5,"top10_contains_correct":rank<=10,
       "first_token_negative_log_likelihood":float(-log_probs[truth])}

def main():
    h.scope();q=h.validate_plan()
    train=h.sealed(h.OUT/"r3k-training.json")
    prior=h.sealed(h.OUT/"r3l-token-diagnostics.json")
    h.NEED(train["plan"]==q["sha256"] and prior["plan"]==q["sha256"],"R3M_PLAN_BIND")
    h.NEED(train["equal_accepted_steps"] and not prior["production_authority"],"R3M_FROZEN")
    _,_,_,facts=h.inputs(q)
    batches=[r1.fact_pair(z) for z in facts]
    parent,_,_=h.recover_parent()
    models={"G66":parent}
    for arm in ("CONTROL","TARGETED"):
        info=train["arms"][arm]
        models[arm],_=n.load_checkpoint(h.OUT/("R3K_"+arm)/"candidate.pt",expected_sha256=info["sha256"])
    rows=[]
    for i,(x,y,_) in enumerate(batches):
        item={"exam_index":i,"source_sha256":facts[i]["sha256"]}
        for arm,model in models.items():item[arm]=first_token(model,x,y)
        item["targeted_minus_control_margin"]=item["TARGETED"]["correct_minus_top_logit"]-item["CONTROL"]["correct_minus_top_logit"]
        item["targeted_minus_control_rank"]=item["TARGETED"]["correct_token_rank"]-item["CONTROL"]["correct_token_rank"]
        rows.append(item)
    summary={}
    for arm in models:
        z=[row[arm] for row in rows]
        summary[arm]={"count":len(z),"mean_correct_rank":sum(v["correct_token_rank"] for v in z)/len(z),
          "median_correct_rank":sorted(v["correct_token_rank"] for v in z)[len(z)//2-1:len(z)//2+1],
          "top1_correct":sum(v["predicted_first_token_correct"] for v in z),
          "top5_correct":sum(v["top5_contains_correct"] for v in z),
          "top10_correct":sum(v["top10_contains_correct"] for v in z),
          "mean_correct_minus_top_logit":sum(v["correct_minus_top_logit"] for v in z)/len(z),
          "mean_correct_first_token_probability":sum(v["correct_first_token_probability"] for v in z)/len(z)}
    improved=sum(row["targeted_minus_control_margin"]>0 for row in rows)
    better_rank=sum(row["targeted_minus_control_rank"]<0 for row in rows)
    result={"schema":"janus.r3m.independent.first_token_rank_margin.v1",
      "plan":q["sha256"],"r3k_training":train["sha256"],"r3l_diagnostics":prior["sha256"],
      "exam_source":"PRIOR_FROZEN_SEMANTIC_HELD","new_unseen_exam":False,
      "rows":rows,"summary":summary,
      "targeted_better_margin_examples":improved,"targeted_better_rank_examples":better_rank,
      "training_modified":False,"formal_maat_five_axis_pass":False,
      "production_authority":False,"status":"R3M_RANK_MARGIN_DIAGNOSTIC_ONLY__G67_HOLD"}
    h.save(h.OUT/"r3m-first-token-margin.json",result)
    print("R3M_FIRST_TOKEN_MARGIN",json.dumps({"summary":summary,
      "targeted_better_margin_examples":improved,"targeted_better_rank_examples":better_rank,
      "status":result["status"]},sort_keys=True),flush=True)
if __name__=="__main__":main()
