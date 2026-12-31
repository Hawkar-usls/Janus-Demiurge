"""R3O: post-freeze unseen-source acquisition exam for R3N7 candidates.

Uses real registry inventory rows excluded from every frozen train/heldout split.
No training, no synthetic data, no G66 mutation, no MAAT changes, no promotion.
"""
import json,torch
from tools import janus_hash_crystal_matched_r1 as h
from tools import registry_assimilation_r1 as r1
from tools import registry_assimilation_continuation_r2 as r2
from janus_model import train_registry as n
from janus_model.extensions import generation67_proof as g67

def main():
    h.scope()
    q=h.validate_plan()
    receipt=h.sealed(h.OUT/"r3n7-training.json")
    exam=h.sealed(h.OUT/"r3n7-exam.json")
    h.NEED(receipt["plan"]==q["sha256"] and exam["plan"]==q["sha256"],"R3O_PLAN_BIND")
    h.NEED(receipt["equal_accepted_steps"] and receipt["production_authority"] is False,"R3O_TRAIN_BIND")
    rows,_=r2.inventory()
    frozen={v["sha256"] for split in q["split"].values() if isinstance(split,list) for v in split if isinstance(v,dict) and isinstance(v.get("sha256"),str)}
    unseen=[]
    for sha,row in sorted(rows.items()):
        if sha in frozen or row.get("fact") is None:
            continue
        try:
            pair=r1.fact_pair(row)
            if pair is not None and len(pair)>=2 and all(
                (v.numel()>0 if isinstance(v,torch.Tensor) else bool(v)) for v in pair[:2]
            ):
                # A full fact must fit G66; tail-cropping can erase its prompt.\n                if len(row["fact"][0]+row["fact"][1])-1 <= 128:\n                    unseen.append(row)
        except (KeyError,TypeError,ValueError):
            continue
    # Keep the exam bounded and deterministic. Sources are real inventory records
    # absent from the complete frozen train/protected/semantic split.
    unseen=unseen[:32]
    if len(unseen)<8:
        result={"schema":"janus.r3o.unseen.source.exam.v1","plan":q["sha256"],
          "candidate_receipt":receipt["sha256"],"frozen_split_excluded":True,
          "unseen_source_count":len(unseen),"status":"HOLD_INSUFFICIENT_DISJOINT_REAL_SOURCES",
          "production_authority":False,"g66_unchanged":True,"formal_maat_five_axis_pass":False}
        h.save(h.OUT/"r3o-unseen-source-exam.json",result)
        print("R3O_UNSEEN_SOURCE_EXAM",json.dumps(result,sort_keys=True),flush=True)
        return
    parent,_,_=h.recover_parent()
    parent.eval()
    old=parent.config.context_length
    # Evaluate identical bounded windows for G66 and both descendants.
    # Keep the rightmost tokens, including the answer target; never expose
    # longer context to a descendant than the inherited G66 can process.
    batches=[]
    for z in unseen:
        x,y,m=r1.fact_pair(z)
        batches.append((x[:,-old:],y[:,-old:],m))
    oldfree=[h.greedy(parent,x,y) for x,y,_ in batches]
    held=[r2.at(z,0,old) for z in h.inputs(q)[2]]
    ag=torch.Generator().manual_seed(int(g67.load_protocol()["frozen_contracts"].get("anchor_seed",1366)))
    stream=n.tokens(n.DEFAULT_ANCHOR)
    anchor=[n.batch_from(stream,8,old,ag) for _ in range(24)]
    before=r1.measure(parent,held,batches,anchor)
    outcomes={}
    for arm in ("CONTROL","COMPETITIVE"):
        info=receipt["arms"][arm]
        model,_=n.load_checkpoint(h.OUT/("R3N7_"+arm)/"candidate.pt",expected_sha256=info["sha256"])
        model.eval()
        after=r1.measure(model,held,batches,anchor)
        free=[h.greedy(model,x,y) for x,y,_ in batches]
        regress={k:after["protected_groups"][k]/v-1 for k,v in before["protected_groups"].items()}
        anchor_delta=after["anchor_nll"]/before["anchor_nll"]-1
        retained=all(v<=h.RISK for v in regress.values()) and anchor_delta<=h.RISK
        new=sum(not b and a for b,a in zip(oldfree,free))
        outcomes[arm]={"new_unseen_free_exact":new,"unseen_free_exact":sum(free),
          "baseline_unseen_free_exact":sum(oldfree),"retention_pass":retained,
          "anchor_regression":anchor_delta,"protected_regressions":regress,
          "semantic_nll_gain":1-after["semantic_nll"]/before["semantic_nll"]}
    valid=receipt["equal_accepted_steps"] and outcomes["COMPETITIVE"]["retention_pass"] and outcomes["COMPETITIVE"]["new_unseen_free_exact"]>0
    result={"schema":"janus.r3o.unseen.source.exam.v1","plan":q["sha256"],
      "candidate_receipt":receipt["sha256"],"r3n7_prior_exam":exam["sha256"],
      "unseen_source_count":len(unseen),"unseen_source_sha256":[z["sha256"] for z in unseen],
      "frozen_split_excluded":True,"training_modified":False,"outcomes":outcomes,
      "formal_maat_five_axis_pass":False,"production_authority":False,"g66_unchanged":True,
      "status":"RESEARCH_ACQUISITION_CANDIDATE__FORMAL_MAAT_HOLD" if valid else "HOLD_NO_UNSEEN_ACQUISITION"}
    h.save(h.OUT/"r3o-unseen-source-exam.json",result)
    print("R3O_UNSEEN_SOURCE_EXAM",json.dumps({"unseen_source_count":len(unseen),"outcomes":outcomes,"status":result["status"]},sort_keys=True),flush=True)
if __name__=="__main__":main()
