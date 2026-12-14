"""Bounded GRAF memory successor inspired by Gated DeltaNet, DeltaProduct,
and Infini-attention. Side-memory equations, not upstream architectures.
Only authentic input bytes; no full-model gradients or promotion.
"""
import math,os,tempfile,time
from pathlib import Path
from tools import conductor_closed_learning as lane
from tools import conductor_hereditary_civilization_r1 as g1
from tools import atlas_graf_ttt_r9 as prior
from tools.conductor_live_experience_intake_r1 import validate_candidate

DEST=lane.STATE/"ATLAS_R9_GRAF_SELECTIVE_R1"
ARMS=("FROZEN","GRAF_FIXED","GATED_DELTA","TWO_DELTA","COMPRESSIVE")
FIT=4
TOTAL=8
need=prior.need
sha=prior.sha

def delta(w,k,v,torch):
    # Normalized rank-one affine delta; a rejected write changes nothing.
    key=k.mean(0)
    norm=key.norm()
    if float(norm)<=1e-8:return w,0
    key=key/norm
    value=v.mean(0)
    error=value-key@w
    # Bounded deterministic surprise gate, not a learned network gate.
    beta=min(.05,.01*float(error.norm()))
    if beta<=1e-8:return w,0
    return .999*w+beta*torch.outer(key,error),1

def raw(x,torch):
    return bytes(x.contiguous().view(torch.uint8).flatten().tolist())

def run(parent_result,t):
    import torch
    from tools import atlas_arcus_graf_swarm_r1 as graf
    from janus_model import train_registry as native
    from janus_model.extensions import native_continuity as continuity
    from tools.conductor_organism_observation import gh_read
    source=prior.DEST/parent_result["sha256"]
    path=source/"result.json"
    target=DEST/parent_result["sha256"]
    if target.is_dir():
        r=lane.published(target/"result.json");lane.verify(r)
        need(r["parent_g1_reference"]==parent_result["sha256"] and r["authority"] is False,"SELECTIVE_RESULT_BIND")
        for a,arms in r["agents"].items():
            for arm,rec in arms.items():
                for kind,expected in rec["child"].items():
                    need(sha((target/(a+"-"+arm+"-"+kind+".f32")).read_bytes())==expected,"SELECTIVE_CHILD_BYTES")
        return
    if not path.is_file():return
    parent=lane.published(path);lane.verify(parent)
    need(parent["schema"]=="janus.atlas.r9.graf.ttt.r1" and parent["base"]==prior.BASE
         and parent["parent_g1_reference"]==parent_result["sha256"]
         and parent["authority"] is False and set(parent["agents"])==set(prior.AGENTS),"SELECTIVE_TTT_BIND")
    if continuity.filehash(graf.scout.PARENT)!=prior.BASE:
        print("ATLAS_SELECTIVE HOLD_BASE_CHANGED",flush=True);return
    commits=t.git("log","--diff-filter=A","--format=%H","HEAD","--",path).decode().splitlines()
    need(len(commits)==1 and t.git("rev-parse",f"{commits[0]}:{path}")==t.git("rev-parse",f"HEAD:{path}"),"SELECTIVE_PUBLICATION")
    meta=gh_read(f"repos/Hawkar-usls/Janus-Demiurge/commits/{commits[0]}")
    if not isinstance(meta,dict) or meta.get("sha")!=commits[0]:
        print("ATLAS_SELECTIVE HOLD_PUBLICATION_API",flush=True);return
    cutoff=t.utc(meta["commit"]["committer"]["date"])
    feedback=lane.live_training_feedback()
    if feedback is None:return
    base=lane.STATE/"LIVE_EXPERIENCE_INTAKE_R1"
    q=lane.published(base/"latest.json");t.check(q)
    need(q["sha256"]==feedback["sha256"],"SELECTIVE_QUEUE")
    roots={r["root"] for r in parent["rows"]}
    features={r["feature_sha256"] for r in parent["rows"]}
    candidates=[]
    for ref in q["roots"]:
        if ref["root"] in roots:continue
        obj=lane.published(base/"candidates"/(ref["root"]+".json"))
        validate_candidate(obj,ref["root"])
        need(obj["sha256"]==ref["receipt_sha256"],"SELECTIVE_SOURCE")
        created=t.utc(obj["run_metadata"]["created_at"])
        if created>cutoff:candidates.append((created,obj["root"],obj))
    rows=[]
    for _,root,obj in sorted(candidates,key=lambda x:(x[0],x[1])):
        for task in sorted(obj["tasks"],key=lambda x:x["task_id"]):
            i=task["input"]
            ids,_=g1.encode_feature(obj["identity"]["workflow"],i["job"],i["step"],t,g1.COMPACT_ENCODING)
            if ids is None or not 24<=len(ids)<=graf.T:continue
            f=lane.digest(ids)
            if f in features:continue
            features.add(f);rows.append({"root":root,"receipt":obj["sha256"],"task":task["task_id"],
                "created":obj["run_metadata"]["created_at"],"feature":ids,"feature_sha256":f});break
        if len(rows)==TOTAL:break
    if len(rows)<TOTAL:
        print("ATLAS_SELECTIVE HOLD_FRESH_GROUPS",len(rows),flush=True);return
    need(t.utc(rows[FIT-1]["created"])<t.utc(rows[FIT]["created"]),"SELECTIVE_SPLIT")
    model,_=native.load_checkpoint(graf.scout.PARENT,expected_sha256=prior.BASE)
    model.eval().requires_grad_(False)
    def observe(row):
        x=torch.tensor([row["feature"][:-1]],dtype=torch.long)
        y=torch.tensor([row["feature"][1:]],dtype=torch.long)
        z,k=graf.path(model,graf.front(model,x))
        return z,k,y
    with torch.no_grad():
        data=[observe(r) for r in rows]
        old=[observe(r) for r in parent["rows"][parent["fit_groups"]:]]
    def load(a,kind):
        p=source/(a+"-"+kind+".f32");b=p.read_bytes()
        need(len(b)==graf.T*graf.WIDTH*4 and sha(b)==parent["agents"][a]["child"][kind]
             and t.git("rev-parse",f"{commits[0]}:{p}")==t.git("rev-parse",f"HEAD:{p}"),"SELECTIVE_PARENT_BYTES")
        m=torch.frombuffer(bytearray(b),dtype=torch.float32).reshape(graf.T,graf.WIDTH)
        need(bool(torch.isfinite(m).all()),"SELECTIVE_FINITE");return m
    def positive(k):
        return torch.nn.functional.elu(k)+1
    def predict(z,k,w,m,n,arm):
        logits=z+k@w
        if arm=="COMPRESSIVE":
            p=positive(k)
            logits=logits+.1*((p@m)/(p@n).clamp_min(1e-6).unsqueeze(-1))
        return logits
    def evaluate(stream,w,m,n,arm):
        vals=[]
        for z,k,y in stream:
            v=graf.losses(predict(z,k,w,m,n,arm),y)
            need(bool(torch.isfinite(v).all()),"SELECTIVE_LOSS")
            vals.append((float(v.sum()),y.numel()))
        return math.fsum(x for x,_ in vals)/sum(y for _,y in vals)
    DEST.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="graf-selective-",dir=DEST) as tmp,torch.no_grad():
        stage=Path(tmp)/"publish";stage.mkdir()
        reports={}
        for a in prior.AGENTS:
            initial=load(a,"private");velocity=load(a,"velocity")
            arms={}
            for arm in ARMS:
                w=initial.clone();v=velocity.clone()
                m=torch.zeros_like(w);n=torch.zeros(graf.T,dtype=w.dtype)
                writes=0;cpu=0;trace=[]
                for i,(z,k,y) in enumerate(data[:FIT]):
                    loss=evaluate([(z,k,y)],w,m,n,arm)
                    start=time.process_time_ns()
                    values=graf.targets(z,y)
                    if arm=="GRAF_FIXED":
                        w,v=graf.update(w,v,k,values);writes+=1
                    elif arm in ("GATED_DELTA","TWO_DELTA"):
                        keys=k.flatten(0,1);vv=values.flatten(0,1)
                        chunks=1 if arm=="GATED_DELTA" else 2
                        for kk,yy in zip(keys.chunk(chunks),vv.chunk(chunks),strict=True):
                            w,count=delta(w,kk,yy,torch);writes+=count
                    elif arm=="COMPRESSIVE":
                        kk=positive(k.flatten(0,1));vv=values.flatten(0,1)
                        m=m+kk.T@vv;n=n+kk.sum(0);writes+=1
                    cpu+=max(1,time.process_time_ns()-start)
                    trace.append({"root":rows[i]["root"],"preupdate_nll":loss,"writes_total":writes})
                need(all(bool(torch.isfinite(x).all()) for x in (w,v,m,n)),"SELECTIVE_STATE")
                child={}
                state=[("private",w),("velocity",v)]
                if arm=="COMPRESSIVE":state.extend((("compressed",m),("normalizer",n)))
                for name,x in state:
                    payload=raw(x,torch);p=stage/(a+"-"+arm+"-"+name+".f32")
                    p.write_bytes(payload);need(p.read_bytes()==payload,"SELECTIVE_READBACK")
                    child[name]=sha(payload)
                arms[arm]={"held_nll":evaluate(data[FIT:],w,m,n,arm),
                    "previous_held_nll":evaluate(old,w,m,n,arm),
                    "writes":writes,"update_cpu_ns":cpu,"child":child,
                    "state_bytes":sum(x.numel()*x.element_size() for _,x in state),
                    "trace":trace,"velocity_updated":arm=="GRAF_FIXED"}
            for arm,v in arms.items():
                v["fresh_gain_vs_frozen"]=arms["FROZEN"]["held_nll"]-v["held_nll"]
                v["retention_delta_vs_frozen"]=v["previous_held_nll"]-arms["FROZEN"]["previous_held_nll"]
                v["fresh_gain_vs_fixed"]=arms["GRAF_FIXED"]["held_nll"]-v["held_nll"]
                v["retention_diagnostic_pass"]=bool(v["previous_held_nll"]<=arms["FROZEN"]["previous_held_nll"]*(1+g1.RISK))
                v["research_review_only"]=bool(arm not in ("FROZEN","GRAF_FIXED") and v["fresh_gain_vs_frozen"]>0 and v["fresh_gain_vs_fixed"]>0 and v["retention_diagnostic_pass"])
            reports[a]=arms
        need(continuity.filehash(graf.scout.PARENT)==prior.BASE,"SELECTIVE_BASE_MUTATION")
        g1.save_json(stage/"result.json",{"schema":"janus.atlas.r9.graf.selective.r1",
            "run":os.environ["GITHUB_RUN_ID"],"parent_g1_reference":parent_result["sha256"],
            "parent_ttt":parent["sha256"],"parent_publication":commits[0],"source_queue":q["sha256"],
            "rows":rows,"fit_groups":FIT,"held_groups":TOTAL-FIT,"agents":reports,
            "scope":"MATCHED_PRIVATE_MEMORY_RESEARCH__TWO_REAL_SUBSEGMENT_DELTAS__NORMALIZED_RESIDUAL_COMPRESSIVE_READ",
            "gradient_updates_new":0,"authority":False,"production_promotion":False,"independent_exam":False,"gs_delta":0})
        stage.rename(target)
    print("ATLAS_SELECTIVE COMPLETE",parent_result["sha256"],flush=True)
