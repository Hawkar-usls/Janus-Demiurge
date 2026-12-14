"""R9 TTT-inspired private fast-memory adaptation on verified real input bytes.
Frozen common checkpoint and exact R3 private matrices/velocity. Not full TTT-E2E.
No generated samples, outcome labels, production writes or independent exam.
"""
import hashlib,json,os,subprocess,tempfile,time
from pathlib import Path
from tools import conductor_closed_learning as lane
from tools import conductor_hereditary_civilization_r1 as g1
from tools.conductor_live_experience_intake_r1 import validate_candidate
from janus_model.extensions.temporal_address import verified,digest
from restored.maxwell_compactor import compact_records

SOURCE=lane.STATE/"EXTERNAL_EVOLUTION_PERSONAL_R3"/"49263384960"
DEST=lane.STATE/"ATLAS_R9_GRAF_TTT_R1"
SEAL="f725d1a4754ff195f3012a1617601bb26dc5998cb6daa208c5f81a3774473477"
BASE="2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084"
AGENTS=("SCOUT_DEMIHEAD_08","SCOUT_GENESIS_17","SCOUT_HRAIN_02")
GROUPS=8
FIT=4

def need(ok,reason):
    if not ok:raise ValueError(reason)

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def run(parent_result,cutoff,t):
    import torch
    from tools import atlas_arcus_graf_swarm_r1 as graf
    from janus_model import train_registry as native
    from janus_model.extensions import native_continuity as continuity
    # Retrieval reuses the earlier immutable lesson pool; it need not wait
    # for the new private-memory child. Errors cannot admit training.
    try:
        from tools.atlas_graf_adaptive_retrieval_r9 import run as retrieve
        retrieve(parent_result,cutoff,t)
    except (ValueError,OSError,RuntimeError,subprocess.SubprocessError) as exc:
        print("ATLAS_RETRIEVAL HOLD",type(exc).__name__,str(exc)[:160],flush=True)
    target=DEST/parent_result["sha256"]
    if target.is_dir():
        previous=lane.published(target/"result.json");lane.verify(previous)
        need(previous["parent_g1_reference"]==parent_result["sha256"]
             and previous["source_r3"]==SEAL and previous["authority"] is False,"TTT_PREVIOUS_BIND")
        for a,rec in previous["agents"].items():
            for kind in ("private","velocity"):
                need(sha((target/(a+"-"+kind+".f32")).read_bytes())==rec["child"][kind],"TTT_PREVIOUS_BYTES")
        # Advance only from an already published TTT receipt, never a
        # same-run or unverified child. No new workflow or concurrent launch.
        from tools.atlas_graf_selective_r9 import run as selective
        selective(parent_result,t)
        return
    if continuity.filehash(graf.scout.PARENT)!=BASE:
        print("ATLAS_TTT HOLD_BASE_CHANGED",flush=True);return
    feedback=lane.live_training_feedback()
    if feedback is None:return
    base=lane.STATE/"LIVE_EXPERIENCE_INTAKE_R1"
    q=lane.published(base/"latest.json");t.check(q)
    need(q["sha256"]==feedback["sha256"],"TTT_QUEUE_BIND")
    candidates=[]
    for ref in q["roots"]:
        obj=lane.published(base/"candidates"/(ref["root"]+".json"))
        validate_candidate(obj,ref["root"])
        need(obj["sha256"]==ref["receipt_sha256"],"TTT_SOURCE_BIND")
        created=t.utc(obj["run_metadata"]["created_at"])
        if created<=cutoff:continue
        candidates.append((created,obj["root"],obj))
    rows=[];features=set()
    for _,root,obj in sorted(candidates,key=lambda x:(x[0],x[1])):
        for task in sorted(obj["tasks"],key=lambda x:x["task_id"]):
            i=task["input"]
            ids,_=g1.encode_feature(obj["identity"]["workflow"],i["job"],i["step"],t,g1.COMPACT_ENCODING)
            if ids is None or not 24<=len(ids)<=graf.T:continue
            f=lane.digest(ids)
            if f in features:continue
            rows.append({"root":root,"receipt":obj["sha256"],"task":task["task_id"],
                         "created":obj["run_metadata"]["created_at"],"feature":ids,"feature_sha256":f})
            features.add(f);break
        if len(rows)==GROUPS:break
    if len(rows)<GROUPS:
        print("ATLAS_TTT HOLD_DISTINCT_REAL_INPUT_GROUPS",len(rows),flush=True);return
    need(t.utc(rows[FIT-1]["created"])<t.utc(rows[FIT]["created"]),"TTT_TIME_SPLIT")
    source=lane.published(SOURCE/"result.json")
    need(verified(source) and source["sha256"]==SEAL and source["run"]=="49263384960"
         and source["authority"] is False and source["production_promotion"] is False
         and set(source["agents"])==set(AGENTS),"TTT_R3_BIND")
    model,_=native.load_checkpoint(graf.scout.PARENT,expected_sha256=BASE)
    model.eval().requires_grad_(False)
    # Same causal next-byte task as prior GRAF. Outcomes are not read.
    observed=[]
    with torch.no_grad():
        for row in rows:
            x=torch.tensor([row["feature"][:-1]],dtype=torch.long)
            y=torch.tensor([row["feature"][1:]],dtype=torch.long)
            z,k=graf.path(model,graf.front(model,x))
            need(z.shape[-1]==graf.WIDTH and k.shape[-1]==graf.T,"TTT_MODEL_SHAPE")
            observed.append((z,k,y))
    def load(a,kind,expected):
        raw=(SOURCE/(a+"-"+kind+".f32")).read_bytes()
        need(len(raw)==graf.T*graf.WIDTH*4 and sha(raw)==expected,"TTT_R3_MATRIX")
        value=torch.frombuffer(bytearray(raw),dtype=torch.float32).reshape(graf.T,graf.WIDTH)
        need(bool(torch.isfinite(value).all()),"TTT_MATRIX_FINITE")
        return value
    def raw(x):
        return bytes(x.contiguous().view(torch.uint8).flatten().tolist())
    def score(z,k,y,w):
        return float(graf.losses(z if w is None else z+k@w,y).mean())
    DEST.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ttt-r9-",dir=DEST) as tmp:
        stage=Path(tmp)/"publish";stage.mkdir()
        report={}
        for a in AGENTS:
            lock=lane.published(SOURCE/(a+"-policy.json"))
            req=lock["request"]
            need(verified(lock) and verified(req) and req["sender"]==a
                 and req["base"]==BASE and req["run"]==source["run"]
                 and req["protocol"]==source["protocol"] and req["authority"] is False,"TTT_R3_POLICY")
            w=load(a,"private",req["private"]);v=load(a,"velocity",req["velocity"])
            initial=w.clone();initial_v=v.clone()
            per=[];updates=0;cpu=0
            with torch.no_grad():
                for i,(z,k,y) in enumerate(observed):
                    # Score before the update; later rows never enter fit.
                    frozen=score(z,k,y,initial);adaptive=score(z,k,y,w)
                    per.append({"root":rows[i]["root"],"task":rows[i]["task"],
                                "stage":"FIT_PREUPDATE" if i<FIT else "HELD_NO_UPDATE",
                                "tokens":y.numel(),"base_nll":score(z,k,y,None),
                                "frozen_private_nll":frozen,"adaptive_nll":adaptive})
                    if i<FIT:
                        start=time.process_time_ns()
                        w,v=graf.update(w,v,k,graf.targets(z,y))
                        cpu+=max(1,time.process_time_ns()-start);updates+=1
            need(updates==FIT and sha(raw(initial))==req["private"]
                 and sha(raw(initial_v))==req["velocity"] and bool(torch.isfinite(v).all()),"TTT_STATE")
            child={}
            for kind,value in (("private",w),("velocity",v)):
                payload=raw(value);name=stage/(a+"-"+kind+".f32")
                name.write_bytes(payload);need(name.read_bytes()==payload,"TTT_READBACK")
                child[kind]=sha(payload)
            held=per[FIT:];den=sum(x["tokens"] for x in held)
            gain=sum((x["frozen_private_nll"]-x["adaptive_nll"])*x["tokens"] for x in held)/den
            report[a]={"parent":{"private":req["private"],"velocity":req["velocity"]},
                       "child":child,"memory_updates":updates,"update_cpu_ns":cpu,
                       "held_gain_nll_vs_frozen_private":gain,"gain_per_update":gain/updates,
                       "held_tokens":den,"rows":per,
                       "maxwell":compact_records(per,source=a),
                       "scope":"PRIVATE_SIDE_MEMORY_ONLY__NO_G1_MODEL_TRANSFER"}
        need(continuity.filehash(graf.scout.PARENT)==BASE,"TTT_BASE_MUTATION")
        g1.save_json(stage/"result.json",{"schema":"janus.atlas.r9.graf.ttt.r1",
            "run":os.environ["GITHUB_RUN_ID"],"parent_g1_reference":parent_result["sha256"],
            "source_r3":SEAL,"source_queue":q["sha256"],"base":BASE,
            "rows":rows,"fit_groups":FIT,"held_groups":GROUPS-FIT,"agents":report,
            "actual_memory_updates":sum(x["memory_updates"] for x in report.values()),
            "full_model_gradient_updates":0,"gradient_updates_new":0,
            "scope":"RETROSPECTIVE_CAUSAL_NEXT_BYTE_RESEARCH__NOT_OUTCOME_LEARNING_OR_FULL_TTT_E2E",
            "authority":False,"independent_exam":False,"production_promotion":False,"gs_delta":0})
        stage.rename(target)
    print("ATLAS_TTT COMPLETE",parent_result["sha256"],flush=True)
