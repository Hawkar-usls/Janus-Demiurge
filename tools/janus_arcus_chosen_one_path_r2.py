"""ARCUS x CHOSEN ONE PATH R2: frozen real evidence; no stage release/training.
New post-R3R execution evidence, common no-answer format cue, exact natural and
symbolic continuations. Separately prepare an independently read-back OCEAN
training-only candidate from old real PR events; never grant training authority.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import zipfile

from tools import simulacra_sealed_provenance_r2 as sim
from tools import chosen_one_path_r1 as prior_path
from janus_model.extensions.temporal_address import canonical, digest, seal, verified

ROOT = Path("runtime/chosen-one-arcus-path-r2")
sim.ROOT = ROOT
need, save, read = sim.need, sim.save, sim.read
REPO = sim.REPO
AFTER, CUTOFF = "2026-12-31T12:20:00Z", "2026-12-31T13:00:00Z"
TRAIN_AFTER, TRAIN_CUTOFF = "2026-12-26T00:00:00Z", "2026-12-30T00:00:00Z"
EXCLUDE = {52967035694, 52968310688, 52968650658}
COUNT, TRAIN_COUNT = 12, 16
R3T_RUN = "52969046000"
R3T_CODE = "21e92d74638e1105ddc056b8df48337d88a227da"
R3T_ZIP = "cf8539c755bb1bedb79116b746d86f161e5477aff8b8ba9263f4da8523eb7d80"
R3T_SEAL = "9940829dae11c499cac44af15a0afffbd01131078f421b534c54dbdc6ebe51fd"
CHECKPOINTS = {"G66":"2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084",
 "CONTROL":"d5e356b9e3465339f204d1ce3662d8ee2d60565480def95a1c1c40fd27d44fad",
 "COMPETITIVE":"974fda8af58701abcc87ac1944e9f10545ec43191229f4c0ca56687e7eb6f0e0"}
RUN_FIELDS = sim.RUN_FIELDS + ("updated_at",)
JOB_FIELDS = sim.JOB_FIELDS

def ctx():
    need(os.getenv("GITHUB_REPOSITORY")==REPO and os.getenv("GITHUB_REF")=="refs/heads/main"
          and os.getenv("GITHUB_EVENT_NAME")=="push" and os.getenv("GITHUB_RUN_ATTEMPT")=="1", "TRUSTED_MAIN")
    return {"repository":REPO,"run":os.environ["GITHUB_RUN_ID"],"code":os.environ["GITHUB_SHA"],
            "diagnostic":"ARCUS_PATH_R2","checkpoints":CHECKPOINTS,"stage":0}

def eligible(r):
    return (r["id"] not in EXCLUDE and r["id"] != int(os.getenv("GITHUB_RUN_ID","0"))
            and r["head_branch"]=="main" and r["run_attempt"]==1 and r["status"]=="completed"
            and AFTER<=r["created_at"]<r["updated_at"]<=CUTOFF
            and r["conclusion"] in ("success","failure"))

def job_ok(j,r):
    return (sim.valid_job(j,r) and j["conclusion"]==r["conclusion"]
            and r["created_at"]<=j["started_at"]<=j["completed_at"]<=r["updated_at"]<=CUTOFF)

def run_witness(run_id, job_id=None):
    r=sim.subset(sim.api("runs/"+str(run_id)),RUN_FIELDS)
    need(r["id"]==run_id and eligible(r),"REAL_RUN_WITNESS")
    if job_id is None:
        js=sim.api("runs/"+str(run_id)+"/jobs",{"filter":"latest","per_page":100})["jobs"]
        jobs=[j for j in js if job_ok(j,r)]
        if not jobs: return None
        j=min(jobs,key=lambda x:x["id"])
    else:
        j=sim.api("jobs/"+str(job_id))
    need(job_ok(j,r) and (job_id is None or j["id"]==job_id),"REAL_JOB_WITNESS")
    return {"run":r,"job":sim.subset(j,JOB_FIELDS)}

def exam_sources():
    pool={}
    for page in range(1,4):
        batch=sim.api("runs",{"branch":"main","status":"completed",
          "created":AFTER+".."+CUTOFF,"per_page":100,"page":page})["workflow_runs"]
        for raw in batch:
            r=sim.subset(raw,RUN_FIELDS)
            if eligible(r): pool[r["id"]]=r
        if len(batch)<100: break
    roots=set(); records=[]
    # Stratified independent provenance, completion is not success.
    for conclusion,n in (("failure",3),("success",9)):
        count=0
        for r in sorted(pool.values(),key=lambda r:digest([r["id"],"ARCUS_PATH_R2"])):
            if r["conclusion"]!=conclusion or r["workflow_id"] in roots: continue
            v=run_witness(r["id"])
            if v is None: continue
            roots.add(r["workflow_id"]); records.append(v); count+=1
            if count==n: break
        need(count==n,"REAL_DISTINCT_WORKFLOW_SUPPORT_"+conclusion)
    need(len(records)==COUNT and len(roots)==COUNT,"REAL_ROOTS")
    return records

def eligible_pr(p):
    return (type(p.get("number")) is int and p["state"]=="closed"
        and p.get("base",{}).get("ref")=="main"
        and p.get("base",{}).get("repo",{}).get("full_name")==REPO
        and isinstance(p.get("created_at"),str) and isinstance(p.get("merged_at"),str)
        and TRAIN_AFTER<=p["created_at"]<p["merged_at"]<TRAIN_CUTOFF
        and re.fullmatch("[0-9a-f]{40}",str(p.get("merge_commit_sha",""))) is not None)

def pr_witness(number):
    p=prior_path.api("pulls/"+str(number))
    need(p["number"]==number and eligible_pr(p) and p["merged"] is True,"TRAIN_REAL_PR")
    c=prior_path.api("git/commits/"+p["merge_commit_sha"])
    need(c["sha"]==p["merge_commit_sha"],"TRAIN_MERGE_WITNESS")
    return {"number":number,"target":p["base"]["ref"],"opened_at":p["created_at"],
            "merged_at":p["merged_at"],"merge_commit_sha":c["sha"],"merge_tree_sha":c["tree"]["sha"]}

def train_sources():
    pool={}
    for page in range(1,4):
        batch=prior_path.api("pulls",{"state":"closed","base":"main","sort":"created",
                   "direction":"desc","per_page":100,"page":page})
        for p in batch:
            if eligible_pr(p): pool[p["number"]]=p
        if len(batch)<100 or min(p["created_at"] for p in batch)<TRAIN_AFTER: break
    ids=sorted(pool,key=lambda n:digest([n,"OCEAN_PATH_TRAIN_ONLY"]))[:TRAIN_COUNT]
    need(len(ids)==TRAIN_COUNT,"TRAIN_REAL_SUPPORT")
    records=[pr_witness(i) for i in ids]
    need(len({r["merge_commit_sha"] for r in records})==TRAIN_COUNT,"TRAIN_ROOTS")
    return records

def evidence(row,event):
    r,j=row["run"],row["job"]
    # The created record deliberately omits future information; the completed
    # record is a real job witness independent of whether it succeeded.
    if event=="created":
        return f"Run {r['id']}: created {r['created_at']}."
    return f"Run {r['id']}: job ended {j['completed_at']}; result {j['conclusion']}."

def cases(records):
    rows, labels, blocks=[],{},{}
    for r in records:
        for event in ("created","completed"):
            e=evidence(r,event)
            for mode in ("ab_direct","ab_reverse","natural","json_cue"):
                if mode.startswith("ab"):
                    reverse=mode=="ab_reverse"
                    p=e+" Evidence of job completion? "+("A=done B=plan" if reverse else "A=plan B=done")+"\nAnswer:"
                    opts=["A","B"]
                    truth=int((event=="completed")!=reverse)
                elif mode=="natural":
                    p=e+" Evidence class (plan/done): "
                    opts=["plan","done"];truth=int(event=="completed")
                else:
                    p=e+' Evidence class (plan/done), JSON string: "'
                    opts=['plan"','done"'];truth=int(event=="completed")
                need(p.isascii() and len(opts[0])==len(opts[1]) and len(p.encode())+1+len(opts[0])<=128,"COMMON_CONTEXT")
                i=digest([r["run"]["id"],r["job"]["id"],event,mode])
                rows.append({"id":i,"prompt":p,"options":opts})
                labels[i]=truth
                blocks[i]={"root":r["run"]["id"],"event":event,"mode":mode,"job_conclusion":r["job"]["conclusion"]}
    rows.sort(key=lambda x:x["id"])
    need(len(rows)==len(labels)==len(blocks)==COUNT*8,"CASE_COLLISION")
    return rows,labels,blocks

def prepare():
    records=exam_sources(); train=train_sources()
    rows,labels,_=cases(records)
    save("source.json",{"schema":"janus.ocean.path-r2.source",**ctx(),"exam_records":records,
         "train_records":train,"train_window":[TRAIN_AFTER,TRAIN_CUTOFF],"exam_window":[AFTER,CUTOFF],
         "answer_commitment":digest(labels),"input_rows_sha256":digest(rows),
         "exam_and_train_distinct_time_and_event_domains":True})
    save("inputs.json",{"schema":"janus.path-r2.inputs",**ctx(),"source_sha256":read("source.json")["sha256"],"rows":rows})
    print("PATH_R2_SOURCE_FROZEN",len(records),len(rows),len(train),read("source.json")["sha256"],flush=True)

def predict():
    need(not (ROOT/"source.json").exists() and not (ROOT/"training-only-candidate.json").exists()
         and not os.getenv("GH_TOKEN"),"REFERENCE_PRESENT")
    import torch
    from tools import janus_r3s_frozen_prefix_exam as s
    from tools import janus_r3t_source_grounding_exam as t
    from janus_model.checkpoint_admission import PROMOTED,preflight
    from janus_model.train_registry import load_checkpoint
    from janus_model.model import ByteTokenizer
    from janus_model.extensions import native_continuity as c
    torch.optim.AdamW.step=s.forbid_step
    torch.set_num_threads(1)
    s.ROOT=ROOT
    # R3S/R3T aggregates are already closed; do not load historical exam archive,
    # historical target strings, or their source snapshot.
    old=t.prior_receipt()
    need(c.filehash(ROOT/"r3t.zip")==R3T_ZIP,"R3T_ZIP")
    with zipfile.ZipFile(ROOT/"r3t.zip") as z:
        need(z.namelist()==["r3t-receipt.json"],"R3T_ARCHIVE_SCOPE")
        oldt=s.sealed_bytes(z.read("r3t-receipt.json"))
    need(oldt["sha256"]==R3T_SEAL and oldt["run"]==R3T_RUN and oldt["code"]==R3T_CODE
        and oldt["r3s_receipt_seal"]==t.R3S_SEAL and oldt["r3o_decision"]=="HOLD_NO_UNSEEN_ACQUISITION"
        and oldt["state_sha256_before"]==oldt["state_sha256_after"]==old["state_sha256_before"]
        and oldt["optimizer_steps"]==0 and oldt["closed_answer_bytes_exported"] is False,"HISTORICAL_CHAIN")
    need(c.filehash(ROOT/"candidates.zip")==s.ARCHIVES["candidates"][1],"CANDIDATE_ZIP")
    with zipfile.ZipFile(ROOT/"candidates.zip") as z:
        train=s.sealed_bytes(z.read("r3n7-training.json"))
        need(train["sha256"]==s.TRAIN_SEAL and train["closed_exam_loaded"] is False
          and train["heldout_semantic_used_in_training"] is False and train["equal_accepted_steps"] is True,"CANDIDATE_TRAIN_BIND")
        for arm,h in s.CHECKPOINTS.items():
            raw=z.read("R3N7_"+arm+"/candidate.pt")
            need(s.sha(raw)==h==CHECKPOINTS[arm] and train["arms"][arm]["sha256"]==h,"CANDIDATE_HASH")
            with (ROOT/(arm+".pt")).open("xb") as f:f.write(raw)
    data=read("inputs.json");need(all(data[k]==v for k,v in ctx().items()),"INPUT_BIND")
    need(preflight(PROMOTED,expected_sha256=CHECKPOINTS["G66"])==CHECKPOINTS["G66"],"G66")
    models={"G66":load_checkpoint(PROMOTED,expected_sha256=CHECKPOINTS["G66"])[0]}
    for arm,h in s.CHECKPOINTS.items():
        models[arm]=load_checkpoint(ROOT/(arm+".pt"),expected_sha256=h)[0]
    for m in models.values():
        m.eval();m.requires_grad_(False)
    before={k:s.state_digest(m) for k,m in models.items()}
    need(before==old["state_sha256_before"],"EXACT_FROZEN_STATE")
    def logits(m,ids):
        need(len(ids)<=128<=m.config.context_length,"COMMON_BUDGET")
        z,_=m(torch.tensor(ids,dtype=torch.long)[None,:])
        return z[0,-1].float()
    @torch.inference_mode()
    def infer(m,row):
        p=row["prompt"]; ids=ByteTokenizer.encode(p,bos=True)
        options=[list(x.encode()) for x in row["options"]]
        k=len(options[0]);need(k==len(options[1]) and len(ids)+k<=128,"CONTEXT")
        first=logits(m,ids)
        mass=float(first.softmax(0)[[o[0] for o in options]].sum())
        # score both equal-length alternatives, NOT the hidden correct answer.
        scores=[]
        for option in options:
            history=list(ids);ll=0.
            for token in option:
                ll+=float(torch.log_softmax(logits(m,history),dim=-1)[token]);history.append(token)
            scores.append(ll)
        history=list(ids); generated=[]
        for _ in range(k):
            v=int(logits(m,history).argmax());generated.append(v);history.append(v)
        need(all(math.isfinite(v) for v in scores+[mass]),"NONFINITE")
        return {"id":row["id"],"prompt_sha256":hashlib.sha256(p.encode()).hexdigest(),
                "option_logp":scores,"first_option_mass":mass,"generated_ids":generated}
    arms={arm:[infer(m,r) for r in data["rows"]] for arm,m in models.items()}
    after={k:s.state_digest(m) for k,m in models.items()}
    need(before==after and preflight(PROMOTED,expected_sha256=CHECKPOINTS["G66"])==CHECKPOINTS["G66"],"MODEL_MUTATED")
    for arm,h in s.CHECKPOINTS.items():need(c.filehash(ROOT/(arm+".pt"))==h,"CANDIDATE_MUTATED")
    # Aggregate historical evidence only; no prompts, targets or per-item outputs.
    historical={"r3s_seal":old["sha256"],"r3s_arms":old["arms"],"r3t_seal":oldt["sha256"],
                "r3t_coverage":oldt["coverage"],"r3t_arms":{arm:{mode:d[mode]["all_pairs"]
                for mode in ("identifier","content")} for arm,d in oldt["arms"].items()}}
    save("predictions.json",{"schema":"janus.path-r2.predictions",**ctx(),
         "input_sha256":data["sha256"],"source_sha256":data["source_sha256"],"arms":arms,
         "historical":historical,"state_before":before,"state_after":after,"optimizer_steps":0,"training":False})
    print("PATH_R2_PREDICTIONS_SEALED",read("predictions.json")["sha256"],flush=True)

def grade():
    source,data,pred=(read(n) for n in ("source.json","inputs.json","predictions.json"))
    need(all(all(o[k]==v for k,v in ctx().items()) for o in (source,data,pred)),"RUN_BIND")
    need(source["sha256"]==data["source_sha256"]==pred["source_sha256"] and data["sha256"]==pred["input_sha256"],"CHAIN")
    rs,ts=source["exam_records"],source["train_records"]
    need(len(rs)==len({r["run"]["workflow_id"] for r in rs})==COUNT and len(ts)==len({r["number"] for r in ts})==TRAIN_COUNT,"ROOTS")
    for r in rs:need(run_witness(r["run"]["id"],r["job"]["id"])==r,"EXAM_REFETCH")
    for r in ts:need(pr_witness(r["number"])==r,"TRAIN_REFETCH")
    rows,labels,blocks=cases(rs)
    need(rows==data["rows"] and digest(rows)==source["input_rows_sha256"] and digest(labels)==source["answer_commitment"],"FROZEN")
    need(pred["state_before"]==pred["state_after"] and pred["optimizer_steps"]==0 and not pred["training"],"NO_STEP")
    outs={}
    for arm,got in pred["arms"].items():
        need(arm in CHECKPOINTS and [v["id"] for v in got]==[q["id"] for q in rows],"PRED_BIND")
        scored=[]
        for v,q in zip(got,rows):
            k=len(q["options"][0]); a=v["option_logp"]; g=v["generated_ids"]; truth=labels[q["id"]]
            need(v["prompt_sha256"]==hashlib.sha256(q["prompt"].encode()).hexdigest()
                 and len(a)==2 and all(math.isfinite(x) for x in a)
                 and len(g)==k and all(type(x) is int and 0<=x<=257 for x in g)
                 and 0<=v["first_option_mass"]<=1.000001,"PRED_VALUE")
            selected=0 if a[0]>a[1] else 1 if a[1]>a[0] else None
            scored.append({**blocks[q["id"]],"choice":selected==truth,"free":g==list(q["options"][truth].encode()),
                           "mass":v["first_option_mass"]})
        summary={}
        for mode in ("ab_direct","ab_reverse","natural","json_cue"):
            group=[v for v in scored if v["mode"]==mode]
            need(len(group)==COUNT*2,"DENOMINATOR")
            def rate(items,key):return sum(v[key] for v in items)/len(items)
            summary[mode]={"cases":len(group),"choice_accuracy":rate(group,"choice"),"free_exact":rate(group,"free"),
                   "plan_free_exact":rate([v for v in group if v["event"]=="created"],"free"),
                   "done_free_exact":rate([v for v in group if v["event"]=="completed"],"free"),
                   "failed_job_done_free_exact":rate([v for v in group if v["event"]=="completed" and v["job_conclusion"]=="failure"],"free"),
                   "both_events_free_exact_roots":sum(all(v["free"] for v in group if v["root"]==r["run"]["id"]) for r in rs),
                   "mean_first_option_mass":rate(group,"mass")}
        outs[arm]=summary
    need(set(outs)==set(CHECKPOINTS),"ARMS")
    # Source labels below are from independently re-fetched train-only PRs,
    # which predate and are a different event domain from the fresh exam.
    pack=[]
    for r in ts:
        for event,stamp,label in (("opened",r["opened_at"],"plan"),("merged",r["merged_at"],"done")):
            x=f"PR {r['number']} target main: {event} {stamp}. Evidence class (plan/done): "
            need(len(x.encode())+len(label)+1<=128,"TRAIN_CONTEXT")
            pack.append({"source_sha256":digest(r),"event":event,"prompt":x,"completion":label+"\n"})
    save("training-only-candidate.json",{"schema":"janus.ocean.path-r2.training_only_candidate.v1",
         **ctx(),"source_refetch":"PASS","source_records":ts,"records":pack,"source_sha256":digest(ts),
         "chrono_and_event_domain_disjoint":True,"heldout_labels_included":False,"real_source_observations":True,
         "native_training_authorized":False,"status":"PROVENANCE_PASS_OCEAN_ADMISSION_HOLD"})
    tr=read("training-only-candidate.json")
    save("report.json",{"schema":"janus.ocean.path-r2.independent_diagnostic.v1",**ctx(),
         "status":"DIAGNOSTIC_COMPLETE__PRIOR_PATH_AND_R3O_HOLD_UNCHANGED",
         "source_sha256":source["sha256"],"input_sha256":data["sha256"],"predictions_sha256":pred["sha256"],
         "label_commitment":source["answer_commitment"],"real_exam_workflow_roots":len(rs),"cases_per_arm":len(rows),
         "train_candidate_roots":len(ts),"train_candidate_records":len(pack),"train_candidate_sha256":tr["sha256"],
         "train_candidate_status":tr["status"],"source_refetch":"PASS","separate_grader":True,
         "arms":outs,"historical":pred["historical"],"state_before":pred["state_before"],"state_after":pred["state_after"],
         "optimizer_steps":0,"training":False,"stage_1_release":False,"training_admission":False,
         "survive":"UNCHANGED_NOT_RUN","maat":"UNCHANGED_NOT_RUN","promotion":False,
         "scope":"Real recorded creation vs completed job including failure; response-format diagnostics, not general comprehension or learned acquisition. Training candidate provenance is not a grant."})
    report=read("report.json")
    print("PATH_R2_EXAM",json.dumps(report,sort_keys=True),flush=True)

def contract():
    need(TRAIN_CUTOFF<AFTER and COUNT==12 and TRAIN_COUNT==16,"DISJOINT_WINDOWS")
    from janus_model.memory_admission import ocean_training_hold
    need(ocean_training_hold("data/alias.json",{"schema":"janus.ocean.path-r2.training_only_candidate.v1"}),"OCEAN_FIREWALL")
    print("ARCUS_PATH_R2_CONTRACT_PASS")

if __name__=="__main__":
    {"contract":contract,"prepare":prepare,"predict":predict,"grade":grade}[sys.argv[1]]()
