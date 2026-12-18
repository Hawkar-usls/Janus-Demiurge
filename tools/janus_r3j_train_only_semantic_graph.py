"""R3J train-only semantic provenance graph, built before model training.

Never reads semantic_held or protected_held content. Registry metadata edges
are evidence of document relationships, not proof of causal learning.
"""
import json,re,hashlib
from tools import janus_hash_crystal_matched_r1 as h

FIELDS={"source","source_id","source_run","run_id","task_id","task","event_id","experiment_id","parent","parent_id","origin","origin_id","provenance","artifact_id","receipt_id","result_id","commit","commit_sha","repository","repo"}
def norm(v):
    if isinstance(v,(str,int)) and not isinstance(v,bool):
        s=str(v).strip().casefold()
        return s if 4<=len(s)<=180 else None
    return None
def walk(obj,depth=0):
    if depth>5:return
    if isinstance(obj,dict):
        for k,v in obj.items():
            key=str(k).casefold()
            if key in FIELDS:
                if isinstance(v,list):
                    for item in v[:30]:
                        z=norm(item)
                        if z:yield key,z
                else:
                    z=norm(v)
                    if z:yield key,z
            if isinstance(v,(dict,list)):yield from walk(v,depth+1)
    elif isinstance(obj,list):
        for v in obj[:80]:yield from walk(v,depth+1)
def evidence(row):
    try: obj=json.loads(row["raw"])
    except (ValueError,UnicodeError):return set()
    return set(walk(obj))
def main():
    h.scope();q=h.validate_plan()
    rows,_=h.r2.inventory()
    train=[]
    for split in ("fresh","replay_fit"):
        for entry in q["split"][split]:
            row=rows[entry["sha256"]]
            h.NEED(row["path"]==entry["path"],"SOURCE_BIND")
            train.append(row)
    forbidden={v["sha256"] for k in ("semantic_held","protected_held") for v in q["split"][k]}
    h.NEED(not (forbidden&{r["sha256"] for r in train}),"TRAIN_EXAM_LEAK")
    parent,_,_=h.recover_parent();parent.eval()
    errors=[];edges=[]
    for i,row in enumerate(train):
        if row["fact"] is None:continue
        x,y,_=h.r1.fact_pair(row)
        if h.greedy(parent,x,y):
            continue
        errors.append({"train_index":i,"source_sha256":row["sha256"]})
        a=evidence(row)
        for j,other in enumerate(train):
            if i==j:continue
            common=sorted(a&evidence(other))
            if common:
                edges.append({"error_train_index":i,"support_train_index":j,
                    "error_source_sha256":row["sha256"],"support_source_sha256":other["sha256"],
                    "shared_metadata":[{"field":k,"value_sha256":hashlib.sha256(v.encode()).hexdigest()} for k,v in common]})
    receipt={"schema":"janus.r3j.train_only.semantic_graph.v1","parent":q["parent"],
      "frozen_plan":q["sha256"],"training_errors":errors,"metadata_edges":edges,
      "training_error_count":len(errors),"metadata_edge_count":len(edges),
      "heldout_exam_inspected":False,"control_answers_exported":False,
      "causal_learning_proven":False,"targeted_training_authorized":False,
      "status":"TRAIN_ONLY_PROVENANCE_DISCOVERY__TARGETED_LEARNING_HOLD",
      "production_authority":False}
    h.save(h.OUT/"r3j-train-only-graph.json",receipt)
    print("R3J_TRAIN_ONLY_GRAPH",json.dumps({"training_errors":len(errors),
      "metadata_edges":len(edges),"heldout_inspected":False,
      "status":receipt["status"]},sort_keys=True),flush=True)
if __name__=="__main__":main()
