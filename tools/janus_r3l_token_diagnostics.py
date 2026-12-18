"""R3L independent token-level diagnosis of R3K acquisition failure.

Runs only after candidate freeze in the independent-exam job. No gradients,
candidate selection, optimizer changes, or promotion authority.
"""
import json,torch
from tools import janus_hash_crystal_matched_r1 as h
from tools import registry_assimilation_r1 as r1
from janus_model import train_registry as n

@torch.no_grad()
def inspect(model,x,y):
    model.eval()
    # Match the existing free-generation contract exactly.
    prefix=x[0,:int((y[0]==-100).sum())+1].tolist()
    target=y[0][y[0]!=-100].tolist()
    h.NEED(len(target)>0 and len(prefix)>0,"R3L_NONEMPTY")
    greedy_context=list(prefix);teacher_context=list(prefix)
    greedy_correct=[];teacher_correct=[];teacher_prob=[];teacher_rank=[]
    for truth in target:
        gt=torch.tensor(greedy_context[-model.config.context_length:],dtype=torch.long)[None,:]
        tt=torch.tensor(teacher_context[-model.config.context_length:],dtype=torch.long)[None,:]
        gl,_=model(gt);tl,_=model(tt)
        gl=gl[0,-1];tl=tl[0,-1]
        pred=int(gl.argmax());teacher_pred=int(tl.argmax())
        greedy_correct.append(pred==truth);teacher_correct.append(teacher_pred==truth)
        teacher_prob.append(float(torch.softmax(tl,dim=-1)[truth]))
        teacher_rank.append(int((tl>tl[truth]).sum())+1)
        greedy_context.append(pred);teacher_context.append(truth)
    first_bad=next((i for i,ok in enumerate(greedy_correct) if not ok),None)
    return {"target_tokens":len(target),"first_token_correct":greedy_correct[0],
      "later_tokens_all_correct":all(greedy_correct[1:]),
      "sequence_exact":all(greedy_correct),
      "first_divergence_index":first_bad,
      "teacher_first_correct":teacher_correct[0],
      "teacher_later_correct":sum(teacher_correct[1:]),
      "teacher_later_total":len(target)-1,
      "teacher_all_correct":all(teacher_correct),
      "teacher_first_probability":teacher_prob[0],
      "teacher_mean_probability":sum(teacher_prob)/len(teacher_prob),
      "teacher_first_rank":teacher_rank[0],
      "teacher_mean_rank":sum(teacher_rank)/len(teacher_rank)}

def main():
    h.scope();q=h.validate_plan();receipt=h.sealed(h.OUT/"r3k-training.json")
    h.NEED(receipt["plan"]==q["sha256"] and receipt["production_authority"] is False,"R3L_TRAIN_BIND")
    h.NEED(receipt["equal_accepted_steps"],"R3L_MATCHED_STEPS")
    _,_,_,facts=h.inputs(q)
    batches=[r1.fact_pair(z) for z in facts]
    parent,_,_=h.recover_parent()
    models={"G66":parent}
    for arm in ("CONTROL","TARGETED"):
        info=receipt["arms"][arm]
        models[arm],_=n.load_checkpoint(h.OUT/("R3K_"+arm)/"candidate.pt",expected_sha256=info["sha256"])
    rows=[]
    for i,(x,y,_) in enumerate(batches):
        row={"exam_index":i,"source_sha256":facts[i]["sha256"]}
        for arm,model in models.items():row[arm]=inspect(model,x,y)
        rows.append(row)
    summary={}
    for arm in models:
        sample=[row[arm] for row in rows]
        summary[arm]={"exam_count":len(sample),
          "first_token_correct":sum(z["first_token_correct"] for z in sample),
          "later_all_correct":sum(z["later_tokens_all_correct"] for z in sample),
          "full_sequence_exact":sum(z["sequence_exact"] for z in sample),
          "teacher_first_correct":sum(z["teacher_first_correct"] for z in sample),
          "teacher_all_correct":sum(z["teacher_all_correct"] for z in sample),
          "mean_teacher_first_probability":sum(z["teacher_first_probability"] for z in sample)/len(sample),
          "mean_teacher_token_probability":sum(z["teacher_mean_probability"] for z in sample)/len(sample),
          "first_divergence_histogram":{str(k):sum(z["first_divergence_index"]==k for z in sample)
              for k in sorted({z["first_divergence_index"] for z in sample if z["first_divergence_index"] is not None})}}
    result={"schema":"janus.r3l.independent.token_diagnostics.v1","plan":q["sha256"],
      "r3k_training":receipt["sha256"],"source":"PRIOR_FROZEN_SEMANTIC_HELD",
      "new_unseen_exam":False,"rows":rows,"summary":summary,
      "teacher_forced_vs_autoregressive_separated":True,"training_modified":False,
      "formal_maat_5_of_5":False,"production_authority":False,
      "status":"R3L_DIAGNOSTIC_ONLY__G67_HOLD"}
    h.save(h.OUT/"r3l-token-diagnostics.json",result)
    print("R3L_TOKEN_DIAGNOSTICS",json.dumps({"summary":summary,"status":result["status"]},sort_keys=True),flush=True)
if __name__=="__main__":main()
