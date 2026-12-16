"""Independent, frozen-candidate R3 review. No gradients, no retraining, no promotion.
Distinct heldout source hashes and free-generation recall are separate from
local fit decisions. This is a registry-specific MAAT-style review, not G67 MAAT.
"""
import json,os,math
from pathlib import Path
import torch

from tools import registry_assimilation_r1 as r1, registry_assimilation_continuation_r2 as r2
from janus_model import train_registry as n
from janus_model.extensions import native_portable as p,native_continuity as c,generation67_proof as g67

STATE=Path("demiurge/conductor/state/REGISTRY_ASSIMILATION_R3_EXAM")
R3=Path("demiurge/conductor/state/REGISTRY_ASSIMILATION_R3")
ART=Path("runtime/registry-r3-exam-artifact")
RUN="49901244951"
RESULT="3429f93a8cb211e6aea14cb3de3818e1f90179ba8e1c12a625f1513e4456c3cb"
ARCHIVE="d25e46703add0acf973c9a933a03c4b18ab51867638687f6bb0657230f2839f8"
CHECKPOINT="16b7cd66c1333e5d3d6f0e53875550eb5bece5e77c8114733084dcd10f413802"
RISK=.0005
need=r1.need


@torch.no_grad()
def greedy(model,prompt,target):
    model.eval()
    seq=list(prompt)
    generated=[]
    for _ in target:
        t=torch.tensor(seq[-model.config.context_length:],dtype=torch.long)[None,:]
        logits,_=model(t)
        token=int(logits[0,-1].argmax())
        seq.append(token);generated.append(token)
    return generated==list(target)


def exam():
    r2.scope()
    need(not (STATE/"result.json").exists(),"EXAM_EXISTS")
    prior=r2.read(R3/"result.json")
    ledger=r2.read(R3/"ledger.json")
    plan=r2.read(R3/"plan.json")
    need(p.verify(prior) and p.verify(ledger) and p.verify(plan) and prior["sha256"]==RESULT
        and prior["run"]==RUN and prior["parent"]==r2.PARENT and prior["plan"]==plan["sha256"]
        and ledger["r3_result"]==RESULT and prior["preferred_research_arm"]=="context_control"
        and prior["production_authority"] is False,"EXAM_PRODUCER_BIND")
    selected=prior["arms"]["context_control"]
    need(selected["local_dual_pass"] is True and selected["candidate"]["checkpoint_sha256"]==CHECKPOINT,
         "EXAM_LOCAL_ADMISSION")
    # Restore original G66 and verify actual frozen candidate tensors + AdamW.
    parent,_,_=r1.restore_parent(g67.load_protocol())
    found=list(ART.rglob("context_control/research-candidate.pt"))
    need(len(found)==1,"EXAM_ARTIFACT_LAYOUT")
    root=found[0].parent
    need(c.filehash(found[0])==CHECKPOINT,"EXAM_CHECKPOINT_SHA")
    wrapper=r2.read(root/"continuity/latest.json")
    rec=r2.read(root/"continuity/latest-receipt.json")
    ident=wrapper["manifest"]["identity"]
    need(p.verify(rec) and rec==selected["candidate"]["continuity"] and ident["parent"]==r2.PARENT
        and ident["plan"]==plan["sha256"] and ident["arm"]=="context_control"
        and ident["registry_commit"]==r2.REGISTRY_COMMIT,"EXAM_CONTINUITY_BIND")
    state,manifest=c.read(root/"continuity",ident,rec["manifest_sha256"])
    model,_=n.load_checkpoint(found[0],expected_sha256=CHECKPOINT)
    need(set(state["model"])==set(model.state_dict()) and
        all(torch.equal(v,state["model"][k]) for k,v in model.state_dict().items())
        and manifest["payload_sha256"]==rec["payload_sha256"]
        and manifest["step"]==8 and r1.sha(p.canonical(state["trace"]))==rec["trace_sha256"],
        "EXAM_CANDIDATE_TENSORS")
    opt=torch.optim.AdamW(model.parameters(),lr=ident["lr"],weight_decay=.01)
    generator=torch.Generator()
    c.restore(root/"continuity",ident,rec["manifest_sha256"],model,opt,generator)
    need(all(v["step"].item()==32 for v in opt.state.values()),"EXAM_OPTIMIZER")
    # Source partition excludes ALL prior attempt and exam hashes. The exam
    # never supplies these data or scores to the frozen candidate optimizer.
    rows,paths=r2.inventory()
    excluded=set(ledger["documents"])
    held=[];facts=[]
    for h,row in rows.items():
        if h in excluded or int(h[:8],16)%10!=0:
            continue
        if len(held)<12:
            held.append(row)
        if row["fact"] and len(b"".join(row["fact"]))-1<=parent.config.context_length and len(facts)<8:
            facts.append(row)
    need(len(held)==12 and len(facts)==8,"EXAM_FRESH_COHORT_HOLD")
    old=parent.config.context_length
    fit=[r2.at(z,0,old) for z in held]
    fb=[r1.fact_pair(z) for z in facts]
    recall=[]
    for z in plan["split"]["fresh"]:
        row=paths[z["path"]]
        need(row["sha256"]==z["sha256"] and len(row["raw"])==z["bytes"],"EXAM_RECALL_SOURCE")
        if row["fact"] and len(b"".join(row["fact"]))-1<=old:
            recall.append(row)
    exam_plan=p.seal({"schema":"janus.registry.r3.frozen.exam.plan.v1","candidate":CHECKPOINT,
        "producer":RESULT,"source_commit":r2.REGISTRY_COMMIT,"excluded_ledger":ledger["sha256"],
        "held":[{"path":z["path"],"sha256":z["sha256"]} for z in held],
        "semantic_held":[{"path":z["path"],"sha256":z["sha256"]} for z in facts],
        "recall_seen_source_hashes":[z["sha256"] for z in recall],
        "risk":RISK,"min_semantic_gain":RISK,"min_new_exact_recall":1,"min_recall_comparable_sources":4,
        "source_scope":"FRESH_HELDOUT_AND_SEEN_FACT_FREE_RECALL_SEPARATE","production_authority":False})
    r1.write(STATE/"plan.json",exam_plan)
    ag=torch.Generator().manual_seed(int(g67.load_protocol()["frozen_contracts"].get("anchor_seed",1366)))
    stream=n.tokens(n.DEFAULT_ANCHOR)
    anchor=[n.batch_from(stream,8,old,ag) for _ in range(24)]
    before=r1.measure(parent,fit,fb,anchor)
    after=r1.measure(model,fit,fb,anchor)
    regress={k:after["protected_groups"][k]/v-1 for k,v in before["protected_groups"].items()}
    ad=after["anchor_nll"]/before["anchor_nll"]-1
    sg=1-after["semantic_nll"]/before["semantic_nll"]
    retain=all(v<=RISK for v in regress.values()) and ad<=RISK and all(
        not b["exact_teacher_forced"] or a["exact_teacher_forced"]
        for b,a in zip(before["semantic_rows"],after["semantic_rows"]))
    outcomes=[]
    for row in recall:
        prompt,target=row["fact"]
        a=greedy(parent,prompt,target);b=greedy(model,prompt,target)
        outcomes.append({"source_sha256":row["sha256"],"parent_exact":a,"candidate_exact":b,
            "target_bytes":len(target)})
    gained=sum(not x["parent_exact"] and x["candidate_exact"] for x in outcomes)
    lost=sum(x["parent_exact"] and not x["candidate_exact"] for x in outcomes)
    exams={"HEREDITY":True,"FRESH_RETENTION":retain,"FRESH_SEMANTIC_GAIN":sg>=RISK,
           "FREE_RECALL_ACQUISITION":len(recall)>=4 and gained>=1 and lost==0,"FROZEN_INDEPENDENCE":True}
    # No score tuning or promotion authority in this examiner. A formal
    # generation-67 admission and durable NIMB custody are a separate contract.
    report=p.seal({"schema":"janus.registry.r3.frozen.exam.result.v1",
        "status":"PASS_REGISTRY_REVIEW__NIMB_AND_NATIVE_ADMISSION_PENDING" if all(exams.values()) else "HOLD_REGISTRY_REVIEW",
        "run":os.environ["GITHUB_RUN_ID"],"producer_run":RUN,"producer_result":RESULT,
        "archive_sha256":ARCHIVE,"candidate_checkpoint_sha256":CHECKPOINT,"plan":exam_plan["sha256"],
        "candidate_continuity":rec["sha256"],"exams":exams,"before":before,"after":after,
        "protected_relative_regressions":regress,"anchor_relative_regression":ad,
        "semantic_relative_nll_gain":sg,"functional_recall":outcomes,"new_exact_recall":gained,
        "lost_exact_recall":lost,"gradient_updates":0,"optimizer_step":32,
        "independent_registry_exam":True,"formal_g67_maat":False,"nimb_custody":False,
        "production_authority":False,"admitted_documents":0,"promotion_count_delta":0})
    r1.write(STATE/"result.json",report)
    print("REGISTRY_R3_FROZEN_EXAM="+json.dumps(report,sort_keys=True,allow_nan=False),flush=True)


if __name__=="__main__":
    exam()
