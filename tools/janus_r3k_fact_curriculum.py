"""R3K: freeze train-only factual-error curriculum before candidate training.

No heldout source is loaded by this module. Groups describe provenance or
exact extracted field contracts; they do not assert causal learning.
"""
import collections,hashlib,json
from tools import janus_hash_crystal_matched_r1 as h

def fact_key(row):
    obj=json.loads(row["raw"])
    for key,value in sorted(obj.items()):
        if not isinstance(key,str) or type(value) not in (str,int,float,bool):continue
        pair=h.r2.fact(row)
        if pair is None:break
        prompt,target=pair
        if ('Field: '+json.dumps(key,ensure_ascii=False)+'\n').encode() in prompt:
            return {"field":key,"target_sha256":hashlib.sha256(target).hexdigest(),
                    "prompt_sha256":hashlib.sha256(prompt).hexdigest()}
    return None
def main():
    h.scope();q=h.validate_plan()
    rows,_=h.r2.inventory()
    train=[]
    for split in ("fresh","replay_fit"):
        for entry in q["split"][split]:
            row=rows[entry["sha256"]]
            h.NEED(row["path"]==entry["path"] and len(row["raw"])==entry["bytes"],"R3K_SOURCE_BIND")
            train.append(row)
    forbidden={v["sha256"] for k in ("semantic_held","protected_held") for v in q["split"][k]}
    h.NEED(not (forbidden&{r["sha256"] for r in train}),"R3K_SPLIT_LEAK")
    parent,_,_=h.recover_parent();parent.eval()
    errors=[];groups=collections.defaultdict(list)
    for i,row in enumerate(train):
        if row["fact"] is None:continue
        x,y,_=h.r1.fact_pair(row)
        if h.greedy(parent,x,y):continue
        key=fact_key(row)
        if key is None:continue
        # Group by actual extracted field, not by exam answers.
        group=hashlib.sha256(key["field"].casefold().encode()).hexdigest()
        entry={"train_index":i,"source_sha256":row["sha256"],"path_sha256":hashlib.sha256(row["path"].encode()).hexdigest(),
               "field_sha256":group,"fact":key}
        errors.append(entry);groups[group].append(i)
    # A deterministic curriculum, bounded to eight train-only failed facts.
    chosen=sorted(errors,key=lambda e:(-len(groups[e["field_sha256"]]),e["source_sha256"]))[:8]
    receipt={"schema":"janus.r3k.train_only.fact_curriculum.v1",
      "parent_checkpoint_sha256":q["parent"],"frozen_plan_sha256":q["sha256"],
      "training_error_count":len(errors),"errors":errors,
      "groups":[{"field_sha256":k,"train_indices":v} for k,v in sorted(groups.items())],
      "selected_training_indices":[e["train_index"] for e in chosen],
      "selection_rule":"FAILED_PARENT_GREEDY__FIELD_GROUP_SIZE_DESC__SOURCE_SHA_ASC",
      "closed_exam_loaded":False,"heldout_answers_used":False,
      "targeted_learning_executed":False,"causal_proof":False,
      "g66_unchanged":True,"production_authority":False,
      "status":"R3K_CURRICULUM_FROZEN__TARGETED_TRAINING_PENDING"}
    h.save(h.OUT/"r3k-fact-curriculum.json",receipt)
    print("R3K_FACT_CURRICULUM",json.dumps({"train_errors":len(errors),"groups":len(groups),
      "selected":len(chosen),"heldout_loaded":False,"status":receipt["status"]},sort_keys=True),flush=True)
if __name__=="__main__":main()
