"""Registry assimilation continuation: source-bound ledger and protected R2.

No production authority. R1 is a rejected attempt; its source coverage is not
acquisition. R2 restarts from the exact native ancestor, not the rejected weights.
The next trial is blocked until an independent examiner and a hereditary
custodian admit the candidate. A workflow success is never an admission.
"""
from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from tools import registry_assimilation_r1 as r
from tools.native_selective_plasticity_r65g import actual_step_transaction
from janus_model import corpus, train_registry as n
from janus_model.extensions import native_portable as p, native_continuity as c, generation67_proof as g67

STATE = Path("demiurge/conductor/state/REGISTRY_ASSIMILATION_R2")
PRIOR = Path("runtime/registry-assimilation-prior")
OUT = Path("runtime/registry-assimilation-r2")
R1_RUN = "49897877222"
R1_COMMIT = "1a49b628cb6377932bebe335a319e4d5251c3d1b"
REGISTRY_COMMIT = "b81a915d8674ce5eb410a2a45c36679218b4c987"
R1_SEAL = "e8dbf7d9598a15889987c9187b1345f386e7e2e9d0e5d9b5f15d46ad4d9af519"
PARENT = "2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084"
ARCHIVE = "ac76ad007b8bd1bcb93c8a751e347cc02383520d4eebcbb6c12fe2e84c2014ce"
STEPS = 8
SEED = 671317
LR = 1.5e-6
RISK = .0005
need = r.need
sha = r.sha
write = r.write


def read(path):
    return json.loads(path.read_bytes())


def scope():
    need(os.getenv("GITHUB_ACTIONS") == "true" and
         os.getenv("GITHUB_REPOSITORY") == "Hawkar-usls/Janus-Demiurge" and
         os.getenv("GITHUB_REF") == "refs/heads/main", "CONTINUATION_SCOPE")
    # A SHA-pinned GitHub archive has no .git directory. The workflow attests
    # its commit via the GitHub API and writes this exact-SHA marker only after
    # verifying a complete tar archive. Never accept a floating branch archive.
    marker=r.REG/".janus-registry-source-commit"
    if marker.is_file():
        need(marker.read_text().strip()==REGISTRY_COMMIT,"REGISTRY_ARCHIVE_SNAPSHOT")
    else:
        need(subprocess.check_output(["git","-C",str(r.REG),"rev-parse","HEAD"],
                                     text=True).strip()==REGISTRY_COMMIT,"REGISTRY_SNAPSHOT")


def fact(row):
    """Same extractive contract as R1, real values only."""
    if not row["path"].lower().endswith(".json"):
        return None
    try:
        obj=json.loads(row["raw"])
    except (ValueError,RecursionError):
        return None
    if not isinstance(obj,dict):
        return None
    for k,v in sorted(obj.items()):
        if not isinstance(k,str) or corpus.SECRETISH.search(k) or type(v) not in (str,int,float,bool):
            continue
        if type(v) is float and not math.isfinite(v):
            continue
        prompt=("Source: "+row["path"]+"\nField: "+json.dumps(k,ensure_ascii=False)+"\nValue: ").encode()
        target=(json.dumps(v,ensure_ascii=False,allow_nan=False)+"\n").encode()
        if len(prompt)+len(target)<=r.NEW_CONTEXT_CAP and 2<=len(target)<=48:
            return prompt,target
    return None


def inventory():
    rows={}
    paths={}
    for f in corpus.iter_source_files(r.REG):
        if f.is_symlink() or not f.resolve().is_relative_to(r.REG.resolve()):
            continue
        rel=f.relative_to(r.REG).as_posix()
        if any(s in rel.casefold() for s in ("generation67","generation_67","g67-","g67_","g67/","g67-custody")):
            continue
        raw=f.read_bytes()
        try:
            text=raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if corpus.scrub(text)!=text or len(raw)<r.NEW_CONTEXT_CAP+1:
            continue
        h=sha(raw)
        row={"path":rel,"sha256":h,"raw":raw}
        row["fact"]=fact(row)
        # All original paths can be verified; duplicate hashes are queued once.
        paths[rel]=row
        rows.setdefault(h,row)
    return rows,paths


def at(row,offset,ctx):
    raw=row["raw"]
    need(type(offset) is int and 0<=offset and offset+ctx+1<=len(raw),"SOURCE_WINDOW_BOUND")
    b=raw[offset:offset+ctx+1]
    t=torch.tensor(list(b),dtype=torch.long)
    return t[:-1][None,:],t[1:][None,:],{
        "path":row["path"],"source_sha256":row["sha256"],"offset":offset,
        "bytes":len(b),"window_sha256":sha(b)}


def ledger_row(documents,row):
    h=row["sha256"]
    obj=documents.setdefault(h,{"source_sha256":h,"paths":[],"source_bytes":len(row["raw"]),
        "attempts":[],"admitted_intervals":[],"admitted_cursor":0,"status":"NOT_ADMITTED"})
    need(obj["source_bytes"]==len(row["raw"]),"LEDGER_SOURCE_SIZE")
    if row["path"] not in obj["paths"]:
        obj["paths"].append(row["path"])
    return obj


def verify_r1(rows,paths):
    report=read(PRIOR/"result.json")
    exposure=read(PRIOR/"gradient-exposure.json")
    rec=read(PRIOR/"continuity/latest-receipt.json")
    wrapper=read(PRIOR/"continuity/latest.json")
    ident=wrapper["manifest"]["identity"]
    need(p.verify(report) and report["sha256"]==R1_SEAL and report["run"]==R1_RUN
         and report["code_commit"]==R1_COMMIT and report["parent"]==PARENT
         and report["source"]["registry_commit"]==REGISTRY_COMMIT
         and report["retention_local_pass"] is False
         and report["production_authority"] is False and report["independent_exam"] is False,
         "R1_REPORT_IDENTITY")
    need(c.filehash(PRIOR/"gradient-exposure.json")==report["exposure_sha256"]
         and c.filehash(PRIOR/"research-candidate.pt")==report["checkpoint_sha256"]
         and p.verify(rec) and rec==report["continuity"] and
         ident["parent"]==PARENT and ident["registry_commit"]==REGISTRY_COMMIT
         and ident["train"]==sha(p.canonical(exposure)),"R1_ARTIFACT_BIND")
    s,m=c.read(PRIOR/"continuity",ident,rec["manifest_sha256"])
    model,_=n.load_checkpoint(PRIOR/"research-candidate.pt",expected_sha256=report["checkpoint_sha256"])
    need(m["payload_sha256"]==rec["payload_sha256"] and m["step"]==24 and
         sha(p.canonical(s["trace"]))==rec["trace_sha256"] and
         set(model.state_dict())==set(s["model"]) and
         all(torch.equal(v,s["model"][k]) for k,v in model.state_dict().items()) and
         all(x["step"].item()==48 for x in s["optimizer"]["state"].values()),"R1_STATE_BIND")
    documents={}
    need(len(exposure)==24,"R1_EXPOSURE_COUNT")
    for i,e in enumerate(exposure,1):
        need(e["step"]==i and s["trace"][i-1]["batch_sha256"]==e["batch_sha256"],"R1_TRACE")
        batches=[]
        for role in ("fresh","replay"):
            meta=e[role]
            row=paths[meta["path"]]
            x,y,actual=at(row,meta["offset"],meta["bytes"]-1)
            need(actual==meta,"R1_RAW_SOURCE_BIND")
            batches.append(c.batch_digest(x,y))
            d=ledger_row(documents,row)
            d["attempts"].append({"run":R1_RUN,"step":i,"role":role,"offset":meta["offset"],
                "bytes":meta["bytes"],"window_sha256":meta["window_sha256"],
                "outcome":"LOCAL_RETENTION_REJECTED"})
        row=paths[e["semantic"]["path"]]
        x,y,actual=r.fact_pair(row)
        need(actual==e["semantic"],"R1_SEMANTIC_SOURCE_BIND")
        batches.append(c.batch_digest(x,y))
        need(sha(p.canonical(batches))==e["batch_sha256"],"R1_BATCH_PROVENANCE")
        ledger_row(documents,row)["attempts"].append({"run":R1_RUN,"step":i,"role":"semantic",
            "literal_value_sha256":actual["literal_value_sha256"],"target_bytes":actual["target_bytes"],
            "outcome":"LOCAL_RETENTION_REJECTED"})
    exam=set(report["before"]["protected_groups"])|{v["source_sha256"] for v in report["before"]["semantic_rows"]}
    need(not exam.intersection(documents),"R1_EXAM_LEAK")
    for h in exam:
        if h in rows:
            ledger_row(documents,rows[h])["status"]="RESERVED_R1_EXAM"
    verified=p.seal({"schema":"janus.registry.assimilation.r1.reverified.v1",
        "run":R1_RUN,"archive_sha256":ARCHIVE,"result_sha256":R1_SEAL,"source_commit":REGISTRY_COMMIT,
        "verified_gradient_batches":24,"verified_candidate_tensors":len(s["model"]),
        "optimizer_step":48,"retention_local_pass":False,"admitted_documents":0,
        "proof_scope":"ARTIFACT_SOURCE_AND_STATE_REVERIFICATION_NOT_INDEPENDENT_SKILL_EXAM",
        "production_authority":False})
    write(STATE/"r1-verification.json",verified)
    write(STATE/"r1-result.json",report)
    write(STATE/"r1-exposure.json",exposure)
    # Unique hash and real content size; alias paths tracked when actually encountered.
    return documents,exam,verified


def plan_next(rows,documents,r1_exam):
    manifest=read(Path("janus_model/state/LAST_CORPUS_MANIFEST.json"))
    offered={z["sha256"] for z in manifest["records"] if z["split"]=="train"}
    # No tested source is used to tune the next experiment. Keep heldout source
    # selection disjoint from fit and from the previous trial's protected rows.
    fit=[]; fresh=[]; held=[]; facts=[]
    for h,row in rows.items():
        if h in documents or h in r1_exam:
            continue
        if int(h[:8],16)%10==0:
            if len(held)<8:
                held.append(row)
            if row["fact"] and len(b"".join(row["fact"]))-1<=128 and len(facts)<8:
                facts.append(row)
        elif h in offered:
            if len(fit)<12:
                fit.append(row)
        elif len(fresh)<STEPS and row["fact"]:
            fresh.append(row)
    need(len(fresh)==STEPS and len(fit)==12 and len(held)==len(facts)==8,
         "R2_REAL_DISTINCT_GROUPS_HOLD")
    need(not ({z["sha256"] for z in fresh+fit}&{z["sha256"] for z in held+facts}),
         "R2_SPLIT_LEAK")
    return fresh,fit,held,facts


@torch.no_grad()
def losses(model,batches):
    model.eval()
    result=[float(model(x,y)[1]) for x,y,_ in batches]
    need(all(math.isfinite(v) and v>0 for v in result),"R2_FINITE_FIT")
    return result


def source_plan(fresh,fit,held,facts):
    def bind(rows):
        return [{"path":z["path"],"sha256":z["sha256"],"bytes":len(z["raw"])} for z in rows]
    return p.seal({"schema":"janus.registry.assimilation.r2.plan.v1",
        "source_commit":REGISTRY_COMMIT,"parent":PARENT,"prior_rejected":R1_SEAL,
        "fresh":bind(fresh),"replay_fit":bind(fit),"protected_held":bind(held),
        "semantic_held":bind(facts),"max_proposals":STEPS,"lr":LR,"risk_per_group":RISK,
        "cursor_policy":"CONTIGUOUS_PREFIX_ONLY_AFTER_INDEPENDENT_ADMISSION",
        "authority":False})


def run():
    scope()
    need(not (STATE/"result.json").exists(),"R2_ALREADY_RECORDED")
    OUT.mkdir(parents=True,exist_ok=False)
    rows,paths=inventory()
    documents,r1_exam,verified=verify_r1(rows,paths)
    # Publish real R1 verification independently of R2 success.
    initial_ledger=p.seal({"schema":"janus.registry.document_ledger.v1",
        "source_commit":REGISTRY_COMMIT,"r1_verification":verified["sha256"],
        "eligible_unique_documents":len(rows),"documents":documents,
        "admitted_documents":0,"admitted_bytes":0,"next_phase":"R2_PROTECTED_RESEARCH",
        "production_authority":False})
    write(STATE/"ledger.json",initial_ledger)
    print("R1_VERIFIED_DOCUMENTS",len(documents),flush=True)
    fresh,fit,held,facts=plan_next(rows,documents,r1_exam)
    plan=source_plan(fresh,fit,held,facts)
    write(STATE/"r2-plan.json",plan)
    parent,opt0,g=r.restore_parent(g67.load_protocol())
    need(c.filehash(g67.load_protocol()["baseline"]["checkpoint_path"])==PARENT,"LIVE_PARENT_CHANGED")
    old=parent.config.context_length
    child,opt,migration=r.widen(parent,opt0,at(fit[0],0,old)[0],r.NEW_CONTEXT_CAP)
    opt.param_groups[0]["lr"]=LR
    parent.eval()
    fit_batches=[at(row,0,old) for row in fit]
    held_batches=[at(row,0,old) for row in held]
    held_facts=[r.fact_pair(row) for row in facts]
    anchors=n.tokens(n.DEFAULT_ANCHOR)
    ag=torch.Generator().manual_seed(int(g67.load_protocol()["frozen_contracts"].get("anchor_seed",1366)))
    anchor=[n.batch_from(anchors,8,old,ag) for _ in range(24)]
    # Heldout exam is never consulted for per-step acceptance, LR or retries.
    before=r.measure(parent,held_batches,held_facts,anchor)
    initial=losses(child,fit_batches)
    previous=initial
    accepted_trace=[]
    exposure=[]
    for i,row in enumerate(fresh,1):
        x,y,raw=at(row,0,r.NEW_CONTEXT_CAP)
        sx,sy,sem=r.fact_pair(row)
        rx,ry,replay=fit_batches[(i-1)%len(fit_batches)]
        base_current=losses(child,[(x,y,raw),(sx,sy,sem)])
        bh=sha(p.canonical([c.batch_digest(x,y),c.batch_digest(rx,ry),c.batch_digest(sx,sy)]))
        loss_box={}
        def propose():
            child.train()
            logits,raw_loss=child(x,y)
            _,sem_loss=child(sx,sy)
            with torch.no_grad():
                teacher,_=parent(rx)
            student,replay_nll=child(rx,ry)
            kl=F.kl_div(F.log_softmax(student,dim=-1),F.softmax(teacher,dim=-1),reduction="sum")/rx.numel()
            loss=.45*raw_loss+.20*sem_loss+.25*replay_nll+.10*kl
            loss_box["value"]=float(n.maat_guarded_step(child,opt,logits,loss,i))
        def measure():
            return {"fit":losses(child,fit_batches),
                "current":losses(child,[(x,y,raw),(sx,sy,sem)])}
        def admit(measured):
            return (all(y<=min(a*(1+RISK),b*(1+RISK))
                        for a,b,y in zip(initial,previous,measured["fit"]))
                    and sum(measured["current"])<sum(base_current))
        # Original SURVIVE transaction: rolls back weights, AdamW and all RNGs
        # for rejected proposals. No heldout feedback, no fit gate relaxation.
        outcome=actual_step_transaction(child,opt,g,propose,
            lambda _:{"mechanism":"R65G_ACTUAL_TRANSACTION_ROLLBACK","heldout_access":False},
            measure,admit)
        ok=outcome["accepted"]
        if ok:
            previous=outcome["fit"]["fit"]
            accepted_trace.append({"step":len(accepted_trace)+1,"batch_sha256":bh,"loss_hex":loss_box["value"].hex()})
        record={"proposal":i,"fresh":raw,"semantic":sem,"replay":replay,
            "batch_sha256":bh,"transaction_accepted":ok,"fit":outcome["fit"],
            "source_nll_before":base_current}
        exposure.append(record)
        for role,meta in (("fresh",raw),("semantic",sem),("replay",replay)):
            d=ledger_row(documents,paths[meta["path"]])
            d["attempts"].append({"run":os.environ["GITHUB_RUN_ID"],"proposal":i,"role":role,
                **{k:v for k,v in meta.items() if k not in ("path","source_sha256")},
                "outcome":"FIT_ACCEPTED_PENDING_EXAM" if ok else "TRANSACTION_ROLLED_BACK"})
        print("R2_PROPOSAL",i,"FIT_ACCEPTED",ok,flush=True)
    after=r.measure(child,held_batches,held_facts,anchor)
    regress={k:after["protected_groups"][k]/v-1 for k,v in before["protected_groups"].items()}
    ad=after["anchor_nll"]/before["anchor_nll"]-1
    sg=1-after["semantic_nll"]/before["semantic_nll"]
    retained=(all(v<=RISK for v in regress.values()) and ad<=RISK and
              all(not b["exact_teacher_forced"] or a["exact_teacher_forced"]
                  for b,a in zip(before["semantic_rows"],after["semantic_rows"])))
    count=len(accepted_trace)
    need(all(v["step"].item()==24+count for v in opt.state.values()),"R2_ADAMW_STEP")
    candidate=None
    if count:
        ident={"parent":PARENT,"registry_commit":REGISTRY_COMMIT,"plan":plan["sha256"],
            "train":sha(p.canonical(exposure)),"config":child.config.to_dict(),
            "steps":count,"optimizer_step_offset":24,"lr":LR,"runtime":c.fingerprint(),"research_only":True}
        rec=c.save(OUT/"continuity",ident,child,opt,g,accepted_trace)
        n.save_checkpoint(OUT/"research-candidate.pt",child,{"scope":"REGISTRY_ASSIMILATION_R2_RESEARCH_ONLY",
            "parent_checkpoint_sha256":PARENT,"continuity_sha256":rec["sha256"],"production_authority":False})
        candidate={"continuity":rec,"checkpoint_sha256":c.filehash(OUT/"research-candidate.pt")}
    need(c.filehash(g67.load_protocol()["baseline"]["checkpoint_path"])==PARENT,"R2_PARENT_CHANGED")
    status=("HOLD_INDEPENDENT_EXAM_AND_NIMB_CUSTODY" if count and retained and sg>=RISK
            else "HOLD_REDESIGN_PROTECTED_LEARNING")
    for h in set(z["sha256"] for z in held+facts):
        ledger_row(documents,rows[h])["status"]="RESERVED_R2_EXAM"
    result=p.seal({"schema":"janus.registry.assimilation.r2.result.v1","status":status,
        "run":os.environ["GITHUB_RUN_ID"],"code_commit":os.environ["GITHUB_SHA"],
        "plan":plan["sha256"],"parent":PARENT,"migration":migration,"candidate":candidate,
        "proposals":len(exposure),"accepted_fit_updates":count,"rolled_back":STEPS-count,
        "optimizer_step":24+count,"before":before,"after":after,
        "protected_relative_regressions":regress,"anchor_relative_regression":ad,
        "semantic_relative_nll_gain":sg,"retention_local_pass":retained,
        "independent_exam":False,"functional_application_proved":False,
        "production_authority":False,"admitted_documents":0,"promotion_count_delta":0,"gs_delta":0})
    ledger=p.seal({"schema":"janus.registry.document_ledger.v1","previous":initial_ledger["sha256"],
        "source_commit":REGISTRY_COMMIT,"r1_verification":verified["sha256"],"r2_result":result["sha256"],
        "eligible_unique_documents":len(rows),"documents":documents,"admitted_documents":0,
        "admitted_bytes":0,"next_phase":status,"production_authority":False})
    write(STATE/"r2-exposure.json",exposure)
    write(STATE/"ledger.json",ledger)
    write(STATE/"result.json",result)
    write(OUT/"result.json",result)
    write(OUT/"ledger.json",ledger)
    write(OUT/"r2-exposure.json",exposure)
    print("REGISTRY_ASSIMILATION_R2_RESULT="+json.dumps(result,sort_keys=True),flush=True)


if __name__=="__main__":
    run()
