"""Read-only neural-key retrieval over the actual inherited Atlas lesson pool.
Memorizing Transformers / adaptive kNN-MT inspired, not their architectures.
Calibrate on earlier groups, evaluate on later groups, never write active weights.
"""
import math,os,time
from pathlib import Path
from tools import conductor_closed_learning as lane
from tools import conductor_hereditary_civilization_r1 as g1
from tools.beacon_external_receiver import check,sha
from tools.conductor_live_experience_intake_r1 import validate_candidate
from tools.population_memory_utility_atlas_r1 import q_update

POOL=lane.STATE/"EXTERNAL_EVOLUTION_LESSONS_R1"/"49250354720-pool.json"
POOL_SEAL="baa69ce7dafa6c7afc3599098cfc35ea4cdfcc8181e31115c8c73ce74738f613"
DEST=lane.STATE/"ATLAS_R9_GRAF_ADAPTIVE_RETRIEVAL_R1"
BASE="2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084"
POLICIES=((1,0.),(1,.25),(1,.5),(3,.25),(3,.5),(5,.25),(5,.5))
GROUPS=8
CAL=4
MAX_ROWS=8

def need(ok,reason):
    if not ok:raise ValueError(reason)

def run(parent_result,cutoff,t):
    import torch
    from tools import atlas_arcus_graf_swarm_r1 as graf
    from janus_model import train_registry as native
    from janus_model.extensions import native_continuity as continuity
    from tools.conductor_organism_observation import gh_read
    target=DEST/(parent_result["sha256"]+".json")
    if target.is_file():
        r=lane.published(target);lane.verify(r)
        need(r["source_pool"]==POOL_SEAL and r["parent_g1_reference"]==parent_result["sha256"]
             and r["authority"] is False,"RETRIEVAL_PREVIOUS")
        return
    if continuity.filehash(graf.scout.PARENT)!=BASE:
        print("ATLAS_RETRIEVAL HOLD_BASE_CHANGED",flush=True);return
    pool=lane.published(POOL);check(pool)
    need(pool["sha256"]==POOL_SEAL and pool["authority"] is False
         and pool["automatic_execution"] is False and len(pool["entries"])==125,"RETRIEVAL_POOL")
    commits=t.git("log","--diff-filter=A","--format=%H","HEAD","--",POOL).decode().splitlines()
    need(len(commits)==1 and t.git("rev-parse",f"{commits[0]}:{POOL}")==t.git("rev-parse",f"HEAD:{POOL}"),"RETRIEVAL_POOL_IMMUTABLE")
    meta=gh_read(f"repos/Hawkar-usls/Janus-Demiurge/commits/{commits[0]}")
    if not isinstance(meta,dict) or meta.get("sha")!=commits[0]:
        print("ATLAS_RETRIEVAL HOLD_PUBLICATION_API",flush=True);return
    cutoff=max(cutoff,t.utc(meta["commit"]["committer"]["date"]))
    feedback=lane.live_training_feedback()
    if feedback is None:return
    base=lane.STATE/"LIVE_EXPERIENCE_INTAKE_R1"
    queue=lane.published(base/"latest.json");t.check(queue)
    need(queue["sha256"]==feedback["sha256"],"RETRIEVAL_QUEUE")
    # live_training_feedback has independently rebound every task to observed jobs.
    candidates=[]
    for ref in queue["roots"]:
        if ref["root"] in pool["fit_roots"]:continue
        obj=lane.published(base/"candidates"/(ref["root"]+".json"))
        validate_candidate(obj,ref["root"])
        need(obj["sha256"]==ref["receipt_sha256"],"RETRIEVAL_SOURCE")
        created=t.utc(obj["run_metadata"]["created_at"])
        if created>cutoff:candidates.append((created,obj["root"],obj))
    groups=[];heads=set()
    for created,root,obj in sorted(candidates,key=lambda x:(x[0],x[1])):
        head=obj["identity"]["head"]
        if head in heads:continue
        seen=set();rows=[]
        for task in sorted(obj["tasks"],key=lambda x:x["task_id"]):
            i=task["input"];parts=[i["repository"],i["workflow"],i["job"],i["step"]]
            ids,_=g1.encode_feature(*parts[1:],t,g1.COMPACT_ENCODING)
            if ids is None or not 1<len(ids)<=graf.T:continue
            key=lane.digest(ids)
            if key in seen:continue
            seen.add(key)
            rows.append({"root":root,"task":task["task_id"],"signature":sha(parts),
                         "feature":ids,"target":task["observed_target"]})
            if len(rows)==MAX_ROWS:break
        if rows:
            heads.add(head);groups.append({"root":root,"created":obj["run_metadata"]["created_at"],"rows":rows})
        if len(groups)==GROUPS:break
    if len(groups)<GROUPS:
        print("ATLAS_RETRIEVAL HOLD_DISTINCT_GROUPS",len(groups),flush=True);return
    need(t.utc(groups[CAL-1]["created"])<t.utc(groups[CAL]["created"]),"RETRIEVAL_TIME_SPLIT")
    model,_=native.load_checkpoint(graf.scout.PARENT,expected_sha256=BASE)
    model.eval().requires_grad_(False)
    def embed(ids):
        x=torch.tensor([ids],dtype=torch.long)
        with torch.no_grad():
            z,k=graf.path(model,graf.front(model,x))
            v=torch.nn.functional.normalize(k[0,-1].double(),dim=0)
            probs=torch.softmax(z[0,-1,[t.LABEL["success"],t.LABEL["failure"]]].double(),dim=0)
        need(bool(torch.isfinite(v).all()) and bool(torch.isfinite(probs).all()),"RETRIEVAL_FINITE")
        return v,float(probs[1])
    memory=[];keys=[];votes=[]
    for sig,entry in sorted(pool["entries"].items()):
        parts=entry["input"];need(sha(parts)==sig,"RETRIEVAL_SIGNATURE")
        ids,_=g1.encode_feature(*parts[1:],t,g1.COMPACT_ENCODING)
        if ids is None or not 1<len(ids)<=graf.T:continue
        counts=entry["counts"]
        need(set(counts)=={"success","failure"} and all(type(x) is int and x>=0 for x in counts.values())
             and sum(counts.values())==len(entry["sources"])
             and all(s["root"] in pool["fit_roots"] for s in entry["sources"]),"RETRIEVAL_COUNTS")
        key,_=embed(ids);keys.append(key);memory.append(sig)
        votes.append((counts["failure"]+1)/(sum(counts.values())+2))
    need(len(keys)>=5,"RETRIEVAL_MEMORY_SIZE")
    bank=torch.stack(keys);pv=torch.tensor(votes,dtype=torch.float64)
    exact=dict(zip(memory,votes))
    def loss(p,y):
        p=max(1e-12,min(1-1e-12,p))
        return -math.log(p if y=="failure" else 1-p)
    def predictions(group):
        out=[]
        for row in group["rows"]:
            started=time.process_time_ns()
            key,base_p=embed(row["feature"])
            sim=bank@key
            order=sorted(range(len(memory)),key=lambda i:(-float(sim[i]),memory[i]))[:5]
            values={"BASE":base_p,"EXACT":exact.get(row["signature"],base_p)}
            for k,dose in POLICIES:
                ids=order[:k];w=torch.softmax(sim[ids]/.1,dim=0)
                near=float((w*pv[ids]).sum())
                values[f"K{k}_L{dose}"]=(1-dose)*base_p+dose*near
            out.append({"task":row["task"],"feature_sha256":lane.digest(row["feature"]),
                "neighbors":[memory[i] for i in order],"p_failure":values,
                "inference_and_lookup_cpu_ns":max(1,time.process_time_ns()-started)})
        return out
    def score(g,p,arm):
        return math.fsum(loss(x["p_failure"][arm],r["target"]) for r,x in zip(g["rows"],p,strict=True))/len(p)
    # Lock policy using calibration labels only. No held outcome consulted here.
    cal=[predictions(g) for g in groups[:CAL]]
    arms=[f"K{k}_L{dose}" for k,dose in POLICIES]
    means={a:math.fsum(score(g,p,a) for g,p in zip(groups[:CAL],cal,strict=True))/CAL for a in ["BASE","EXACT",*arms]}
    values={}
    for a in arms:
        v=0.
        for g,p in zip(groups[:CAL],cal,strict=True):
            v=q_update(v,score(g,p,"BASE")-score(g,p,a))
        values[a]=v
    chosen=min(arms,key=lambda a:(means[a],arms.index(a)))
    need(math.isfinite(means[chosen]),"RETRIEVAL_CALIBRATION")
    # Policy fixed before any held prediction or label scoring.
    held=[predictions(g) for g in groups[CAL:]]
    scores={}
    for a in ["BASE","EXACT","K3_L0.5",chosen]:
        losses=[score(g,p,a) for g,p in zip(groups[CAL:],held,strict=True)]
        counts={y:sum(r["target"]==y for g in groups[CAL:] for r in g["rows"]) for y in ("success","failure")}
        correct={y:sum(r["target"]==y and ("failure" if x["p_failure"][a]>=.5 else "success")==y
                   for g,p in zip(groups[CAL:],held,strict=True) for r,x in zip(g["rows"],p,strict=True)) for y in counts}
        scores[a]={"group_mean_nll":math.fsum(losses)/len(losses),"group_nll":losses,
                   "class_counts":counts,"recall":{y:correct[y]/counts[y] if counts[y] else None for y in counts},
                   "balanced_accuracy":math.fsum(correct[y]/counts[y] for y in counts)/2 if all(counts.values()) else None}
    need(continuity.filehash(graf.scout.PARENT)==BASE,"RETRIEVAL_BASE_MUTATION")
    DEST.mkdir(parents=True,exist_ok=True)
    g1.save_json(target,{"schema":"janus.atlas.r9.graf.adaptive_retrieval.r1",
        "run":os.environ["GITHUB_RUN_ID"],"parent_g1_reference":parent_result["sha256"],
        "source_pool":POOL_SEAL,"source_pool_commit":commits[0],"source_queue":queue["sha256"],"base":BASE,
        "indexed_signatures":len(memory),"calibration_groups":CAL,"held_groups":GROUPS-CAL,
        "policy":{"calibration_group_mean_nll":means,"memrl_utility_diagnostic":values,"selected":chosen,
                  "scope":"RETROSPECTIVE_CALIBRATION__NO_HELD_SELECTION"},
        "groups":groups,"calibration_predictions":cal,"held_predictions":held,"scores":scores,
        "scope":"NEURAL_KEY_RETRIEVAL_OF_VERIFIED_STEP_OUTCOMES__NOT_CAUSAL_KNOWLEDGE_OR_FULL_UPSTREAM_ARCHITECTURE",
        "gradient_updates_new":0,"authority":False,"independent_exam":False,"production_promotion":False,"gs_delta":0})
    print("ATLAS_RETRIEVAL COMPLETE",parent_result["sha256"],chosen,flush=True)
