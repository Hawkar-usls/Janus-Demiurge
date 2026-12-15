"""Second-generation live learning: exact inherited state and relationship policy.
Invoked only by the existing Conductor civilization lane after G1 publication.
Research custody only. No independent MAAT, production admission or GS.
"""
import copy
import gzip
import hashlib
import json
import math
import os
import random
import subprocess
import tempfile
import time
from pathlib import Path

from tools import conductor_closed_learning as lane
from tools import conductor_hereditary_civilization_r1 as g1

ROOT = lane.STATE / "HEREDITARY_CIVILIZATION_G2_R1"
ARMS = ("OWN", "COLD_PEER", "HISTORY_PEER")
POLICY = "DIRECTED_CLASS_EVIDENCE_FIXED_DOSE_R2"
PEER_DOSE = .1
RESOURCE_POLICY = "ARCUS_MEASURED_PEER_BUDGET_R1"
RESOURCE_FRACTION = .5
CAP = 36 * 1024 * 1024


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def survive_retention(before, after, risk):
    """Post-training retention veto on known G1 probes, not an acquisition exam."""
    need(type(risk) in (int,float) and math.isfinite(risk) and 0<=risk<=g1.RISK,
         "SURVIVE_RISK")
    def indexed(value):
        out={}
        for row in value["per_group"]:
            key=tuple(row[k] for k in ("root","task","target"))
            v=row["nll"]
            need(key not in out and key[2] in g1.LABELS and
                 type(v) in (int,float) and math.isfinite(v) and v>=0,"SURVIVE_ROW")
            out[key]=v
        need(bool(out),"SURVIVE_EMPTY")
        return out
    p,q=indexed(before),indexed(after)
    need(set(p)==set(q),"SURVIVE_PROBE_IDENTITY")
    rows=[]
    for key in sorted(p):
        old,new=p[key],q[key]
        rows.append({"root":key[0],"task":key[1],"target":key[2],
                     "parent_nll":old,"candidate_nll":new,"delta":new-old,
                     "limit":old*(1+risk),"pass":new<=old*(1+risk)})
    return {"scope":"PREVIOUS_G1_HELD_RETENTION_ONLY__NOT_FRESH_EXAM",
            "risk":risk,"rows":rows,"passed":all(v["pass"] for v in rows),
            "regressed_groups":sum(not v["pass"] for v in rows),"group_count":len(rows)}

def resource_plan(pair, parents, train, result):
    """Allocate extra donor calls from one shared estimated CPU budget.

    The prior receipt supplies observed class gains and donor-forward CPU
    measurements. Token-length squared is a cost proxy, not actual latency.
    No held labels enter the allocator. Training labels are already known.
    If the parent lacks timing evidence, retain the historical class policy
    without claiming a compute optimization.
    """
    rates={}
    for a in pair:
        meter=result["agents"][a]["arms"]["SELECTIVE_PEER"].get("peer_meter")
        if (not isinstance(meter,dict) or type(meter.get("queries")) is not int
                or meter["queries"]!=len(train)
                or type(meter.get("cpu_ns")) is not int or meter["cpu_ns"]<=0
                or type(meter.get("attention_pairs")) is not int
                or meter["attention_pairs"]<=0):
            return {"policy":RESOURCE_POLICY,"status":"HOLD_NO_PARENT_COST_EVIDENCE",
                    "active":False,"selected":{a:[] for a in pair}}
        rates[a]=meter["cpu_ns"]/meter["attention_pairs"]
    bids=[]
    full_cost=0.
    for a in pair:
        for row in train:
            cost=max(1.,rates[a]*len(row["feature"])**2)
            full_cost+=cost
            gain=parents[a]["history_class_gain"][row["target"]]
            if parents[a]["history_mask"][row["target"]] and gain>0:
                bids.append({"recipient":a,"task":row["task"],"tokens":len(row["feature"]),
                             "class":row["target"],"prior_class_gain":gain,
                             "estimated_cpu_ns":cost,"gain_per_estimated_ns":gain/cost})
    budget=full_cost*RESOURCE_FRACTION
    spent=0.
    selected={a:[] for a in pair}
    for bid in sorted(bids,key=lambda b:(-b["gain_per_estimated_ns"],b["recipient"],b["task"])):
        if spent+bid["estimated_cpu_ns"]<=budget:
            selected[bid["recipient"]].append(bid["task"])
            spent+=bid["estimated_cpu_ns"]
    need(spent<=budget and len({(b["recipient"],b["task"]) for b in bids})==len(bids),
         "ARCUS_RESOURCE_BOUND")
    return {"policy":RESOURCE_POLICY,"status":"BOUNDED_ALLOCATION_PLANNED",
            "active":True,"prior_cpu_ns_per_attention_pair":rates,
            "estimated_full_cpu_ns":full_cost,"estimated_budget_cpu_ns":budget,
            "estimated_allocated_cpu_ns":spent,"budget_fraction":RESOURCE_FRACTION,
            "eligible_bids":bids,"selected":selected,
            "scope":"PRIOR_CLASS_GAIN_PER_ESTIMATED_DONOR_COST__NOT_LEARNED_RUNTIME_PREDICTOR"}


FORECAST_ROOT=lane.STATE/"ATLAS_R9_GROUNDED_FORECAST_R1"
FORECAST_WORKFLOW=".github/workflows/janus-research-spine.yml"
FORECAST_JOB="research-spine"
FORECAST_STEPS=("Bind complete public Hawkar-usls repository surface",
                "Fresh-main persistence guard")
FORECAST_REPO="Hawkar-usls/Janus-Demiurge"

def forecast_paths(result):
    root=FORECAST_ROOT/result["sha256"]
    return root/"prediction.json",root/"outcome.json"

def forecast_observe(result,t,read):
    """Observe the first future run, not the first successful run.
    Frozen prediction must have been durably published before run creation.
    No training, promotion or claim of novel feature generalization here.
    """
    prediction_path,outcome_path=forecast_paths(result)
    if outcome_path.is_file():
        previous=lane.published(outcome_path);lane.verify(previous)
        need(previous["parent_result"]==result["sha256"] and
             previous["authority"] is False,"ATLAS_FORECAST_OUTCOME_BIND")
        return
    if not prediction_path.is_file():return
    p=lane.published(prediction_path);lane.verify(p)
    need(p["schema"]=="janus.atlas.r9.grounded.forecast.v1"
         and p["parent_result"]==result["sha256"] and p["authority"] is False
         and p["workflow"]==FORECAST_WORKFLOW
         and [r["step"] for r in p["targets"]]==list(FORECAST_STEPS),"ATLAS_FORECAST_BIND")
    commits=t.git("log","--diff-filter=A","--format=%H","HEAD","--",prediction_path).decode().splitlines()
    need(len(commits)==1 and t.git("rev-parse",f"{commits[0]}:{prediction_path}")==
         t.git("rev-parse",f"HEAD:{prediction_path}"),"ATLAS_FORECAST_IMMUTABLE")
    meta=read(f"repos/{FORECAST_REPO}/commits/{commits[0]}")
    if not isinstance(meta,dict) or meta.get("sha")!=commits[0]:
        print("ATLAS_FORECAST HOLD_PUBLICATION_API",flush=True);return
    cutoff=t.utc(meta["commit"]["committer"]["date"])
    from urllib.parse import quote
    query=quote(">"+cutoff.isoformat().replace("+00:00","Z"),safe="")
    url=f"repos/{FORECAST_REPO}/actions/workflows/janus-research-spine.yml/runs?branch=main&created={query}&per_page=100"
    q=read(url)
    if (not isinstance(q,dict) or type(q.get("total_count")) is not int
            or not isinstance(q.get("workflow_runs"),list)
            or q["total_count"]!=len(q["workflow_runs"]) or q["total_count"]>100):
        print("ATLAS_FORECAST HOLD_RUN_LIST",flush=True);return
    rows=q["workflow_runs"]
    if not rows:return
    need(all(v.get("path")==FORECAST_WORKFLOW and v.get("head_branch")=="main"
             and (v.get("repository") or {}).get("full_name")==FORECAST_REPO
             and (v.get("head_repository") or {}).get("full_name")==FORECAST_REPO
             and t.utc(v["created_at"])>cutoff for v in rows),"ATLAS_FORECAST_RUN_LIST_BIND")
    r=min(rows,key=lambda v:(t.utc(v["created_at"]),v["id"]))
    if r.get("status")!="completed":return
    run=r["id"]
    if r.get("run_attempt")!=1:
        print("ATLAS_FORECAST HOLD_FIRST_RUN_REPLAY",run,flush=True);return
    j=read(f"repos/{FORECAST_REPO}/actions/runs/{run}/attempts/1/jobs?per_page=50")
    if (not isinstance(j,dict) or not isinstance(j.get("jobs"),list)
            or j.get("total_count")!=len(j["jobs"]) or len(j["jobs"])>50):
        print("ATLAS_FORECAST HOLD_JOBS",flush=True);return
    jobs=[v for v in j["jobs"] if v.get("name")==FORECAST_JOB]
    if len(jobs)!=1:
        print("ATLAS_FORECAST HOLD_JOB_IDENTITY",run,flush=True);return
    job=jobs[0]
    need(job.get("run_id")==run and job.get("run_attempt")==1
         and job.get("head_sha")==r["head_sha"] and job.get("status")=="completed",
         "ATLAS_FORECAST_JOB_BIND")
    observed=[]
    for target in p["targets"]:
        steps=[v for v in job.get("steps",[]) if v.get("name")==target["step"]]
        need(len(steps)<=1,"ATLAS_FORECAST_STEP_AMBIGUITY")
        state=steps[0].get("conclusion") if steps else None
        label=state if state in ("success","failure") and steps[0].get("status")=="completed" else None
        scores={}
        for agent,probs in target["probabilities"].items():
            need(set(probs)=={"success","failure"} and all(
                type(v) in (int,float) and math.isfinite(v) and 0<=v<=1 for v in probs.values())
                and abs(sum(probs.values())-1)<1e-5,"ATLAS_FORECAST_PROBS")
            scores[agent]=None if label is None else {
                "nll":-math.log(max(1e-12,probs[label])),
                "brier_failure":(probs["failure"]-int(label=="failure"))**2,
                "uniform_nll":math.log(2),"uniform_brier_failure":.25}
        observed.append({"step":target["step"],"conclusion":state,"label":label,
                         "number":steps[0].get("number") if steps else None,
                         "scores":scores})
    g1.save_json(outcome_path,{"schema":"janus.atlas.r9.grounded.outcome.v1",
        "parent_result":result["sha256"],"prediction":p["sha256"],"publication":commits[0],
        "publication_utc":cutoff.isoformat(),"run":run,"head":r["head_sha"],
        "created_at":r["created_at"],"conclusion":r["conclusion"],"job_id":job["id"],
        "observed":observed,"scored":sum(v["label"] is not None for v in observed),
        "scope":"FIRST_FUTURE_REAL_RUN__KNOWN_TASK_IDENTITIES__NOT_NOVEL_SKILL_OR_INDEPENDENT_MAAT",
        "gradient_updates_new":0,"authority":False,"production_promotion":False,
        "independent_exam":False,"gs_delta":0})
    print("ATLAS_FORECAST OBSERVED",run,flush=True)

def forecast_prepare(result,parents,receipt,encoding,context,t,torch):
    path,_=forecast_paths(result)
    if path.is_file():return
    targets=[]
    with torch.no_grad():
        for step in FORECAST_STEPS:
            ids,_=g1.encode_feature(FORECAST_WORKFLOW,FORECAST_JOB,step,t,encoding)
            need(ids is not None and len(ids)<=context,"ATLAS_FORECAST_FEATURE")
            x=torch.tensor([ids],dtype=torch.long)
            probabilities={}
            for a,v in parents.items():
                z,_=v["model"].eval()(x)
                values=torch.softmax(z[0,-1,[t.LABEL["success"],t.LABEL["failure"]]],dim=-1)
                need(bool(torch.isfinite(values).all()),"ATLAS_FORECAST_FINITE")
                probabilities[a]={"success":float(values[0]),"failure":float(values[1])}
            targets.append({"step":step,"feature_sha256":lane.digest(ids),
                            "probabilities":probabilities})
    path.parent.mkdir(parents=True,exist_ok=True)
    g1.save_json(path,{"schema":"janus.atlas.r9.grounded.forecast.v1",
        "parent_result":result["sha256"],"custody":receipt["sha256"],
        "parent_tensors":{a:v["tensor"] for a,v in parents.items()},
        "producer_run":os.environ["GITHUB_RUN_ID"],"workflow":FORECAST_WORKFLOW,
        "job":FORECAST_JOB,"targets":targets,"selection":"FIRST_RUN_CREATED_AFTER_DURABLE_PUBLICATION",
        "scope":"NATIVE_G1_INFERENCE__REPEATED_TASK_IDENTITIES__NO_GENERATED_LABELS",
        "gradient_updates_new":0,"authority":False,"production_promotion":False,
        "independent_exam":False,"gs_delta":0})
    print("ATLAS_FORECAST PREPARED",flush=True)

COLLAPSE_ROOT=lane.STATE/"ATLAS_R9_COLLAPSE_DIAGNOSTIC_R1"

def collapse_probe(model,rows,torch):
    """Known G1 probes, never training inputs for this diagnostic.
    Byte distribution diversity is a proxy, not semantic understanding.
    """
    model.eval()
    out=[]
    with torch.no_grad():
        for row in rows:
            x=torch.tensor([row["feature"]],dtype=torch.long)
            z,_=model(x)
            p=torch.softmax(z[0,-1].double(),dim=-1)
            need(p.ndim==1 and bool(torch.isfinite(p).all())
                 and abs(float(p.sum())-1.)<1e-10,"COLLAPSE_DISTRIBUTION")
            out.append(p)
    return torch.stack(out)

def collapse_summary(profiles,rows,torch):
    need(len(profiles)==2 and len(rows)>0,"COLLAPSE_PAIR")
    a,b=sorted(profiles)
    p,q=profiles[a],profiles[b]
    need(p.shape==q.shape and p.shape[0]==len(rows),"COLLAPSE_SHAPE")
    def entropy(x):
        return -(x*x.clamp_min(1e-300).log()).sum(dim=-1)
    mid=(p+q)*.5
    js=(entropy(mid)-(entropy(p)+entropy(q))*.5).clamp_min(0.)
    need(bool(torch.isfinite(js).all()),"COLLAPSE_JS")
    return {"agents":[a,b],"probe_groups":len({r["root"] for r in rows}),
            "probe_sha256":lane.digest(rows),
            "mean_js_nats":float(js.mean()),
            "top_byte_agreement":float((p.argmax(-1)==q.argmax(-1)).double().mean()),
            "mean_entropy_nats":{a:float(entropy(p).mean()),b:float(entropy(q).mean())},
            "scope":"KNOWN_G1_BYTE_PREDICTION_PROBES__NOT_SEMANTIC_COLLAPSE_PROOF"}


def survive_adaptive_lr(dot, base_lr):
    """Predetermined bounded plasticity; never tune from a held score."""
    need(type(dot) in (float,int) and math.isfinite(dot) and base_lr==g1.LR,
         "SURVIVE_R2_LR")
    return base_lr * (.5 if dot<0 else 1.)



def survive_layer_pcgrad(model, refs, gradient, obs):
    """Symmetric two-objective PCGrad per layer, on train-only gradients."""
    import torch
    layers={}
    with torch.no_grad():
        for key,items in gradient.groups(model).items():
            need(all(v.grad is not None for _,v in items),"SURVIVE_R3_GRADIENT")
            a=[v.grad.detach().clone() for _,v in items]
            b=[(refs[0][k]+refs[1][k])*.5 for k,_ in items]
            before=gradient.geometry(a,b)
            ab=before["dot"];aa=before["new_norm"]**2;bb=before["memory_norm"]**2
            ca=ab/bb if ab<0 and bb>0 else 0.
            cb=ab/aa if ab<0 and aa>0 else 0.
            for (_,v),u,w in zip(items,a,b,strict=True):
                v.grad.copy_(((u-ca*w)+(w-cb*u))*.5)
                need(bool(torch.isfinite(v.grad).all()),"SURVIVE_R3_GRADIENT_FINITE")
            after=gradient.geometry([v.grad for _,v in items],b)
            layers[key]={"before":before,"after":after,"conflict":ab<0}
    obs.update(layers=layers,atlas_projection={"policy":"LAYER_PCGRAD_MEAN",
               "conflict":any(v["conflict"] for v in layers.values())})


def survive_project_displacement(delta, refs):
    """Bounded projection of AdamW displacement onto memory descent halfspaces.
    No held rows. If residual persists, zero the displacement for this layer.
    """
    import torch
    need(2<=len(refs)<=8 and delta.ndim==1
         and all(r.shape==delta.shape for r in refs)
         and bool(torch.isfinite(delta).all())
         and all(bool(torch.isfinite(r).all()) for r in refs),"SURVIVE_R3_DELTA_BIND")
    x=delta.clone()
    def valid(v):
        return all(float(torch.dot(v,r))<=1e-8*float(v.norm()*r.norm()) for r in refs)
    for _ in range(8):
        if valid(x):
            return x,False
        for r in refs:
            dot=torch.dot(x,r);norm=torch.dot(r,r)
            if float(dot)>0 and float(norm)>0:
                x=x-(dot/norm)*r
    return (x,False) if valid(x) else (torch.zeros_like(x),True)


def survive_guard_displacement(model, before, refs, gradient):
    """Correct the actual parameter writes, retaining AdamW moments.
    Recheck the rounded displacement rather than only the proposed projection.
    """
    import torch
    rows={}
    with torch.no_grad():
        for key,items in gradient.groups(model).items():
            def actual():
                return torch.cat([(v.detach().double()-before[k].double()).reshape(-1)
                                  for k,v in items])
            raw=actual()
            directions=[torch.cat([r[k].detach().double().reshape(-1) for k,_ in items])
                        for r in refs]
            projected,fallback=survive_project_displacement(raw,directions)
            offset=0
            for k,v in items:
                size=v.numel()
                v.copy_(before[k].double()+projected[offset:offset+size].reshape(v.shape))
                offset+=size
            final=actual()
            def dots(x):
                return [float(torch.dot(x,r)) for r in directions]
            def admissible(x):
                return all(d<=1e-6*float(x.norm()*r.norm()) for d,r in zip(dots(x),directions))
            if not admissible(final) or float(final.norm())>float(raw.norm())*(1+1e-6):
                for k,v in items:
                    v.copy_(before[k])
                fallback=True
                final=actual()
            need(admissible(final) and all(bool(torch.isfinite(v).all()) for _,v in items),
                 "SURVIVE_R3_FINAL_DISPLACEMENT")
            rows[key]={"raw_norm":float(raw.norm()),"accepted_norm":float(final.norm()),
                       "raw_class_dots":dots(raw),"accepted_class_dots":dots(final),
                       "class_order":list(g1.LABELS) if len(refs)==2 else None,"zero_fallback":fallback,
                       "corrected":not torch.equal(final,raw),
                       "scope":"ACTUAL_ROUNDED_ADAMW_DISPLACEMENT__TRAIN_ONLY_FIRST_ORDER"}
    return rows


def survive_homeostasis_accept(before, after, initial, new_before, new_after):
    """Strict actual train-only loss guard; no tolerance or held-score selection."""
    need(len(before)==len(after)==len(initial)==8
         and all(type(x) in (int,float) and math.isfinite(x) and x>=0
                 for x in (*before,*after,*initial,new_before,new_after)),
         "SURVIVE_R4_FIT_FINITE")
    return (all(y<=min(x,z) for x,y,z in zip(before,after,initial,strict=True))
            and new_after<new_before)


def survive_homeostasis_backtrack(model, before, evaluate_fit, initial, previous, current_before, *, ceiling=1., validation=None):
    """Test bounded scales of actual post-AdamW displacement, train-only."""
    import torch
    with torch.no_grad():
        delta={k:v.detach().double()-before[k].double() for k,v in model.named_parameters()}
        trials=[]
        need(ceiling in (1.,.5,.25,.125),"SURVIVE_R5_ARCUS_BOUND")
        for scale in (ceiling,ceiling*.5,ceiling*.25,ceiling*.125,ceiling*.0625):
            for k,v in model.named_parameters():
                v.copy_(before[k].double()+scale*delta[k])
            after,current_after=evaluate_fit()
            changed=any(not torch.equal(v,before[k]) for k,v in model.named_parameters())
            passed=changed and survive_homeostasis_accept(previous,after,initial,current_before,current_after)
            extra={}
            if passed and validation is not None:
                passed,extra=validation()
            trials.append({"scale":scale,"memory_nll":after,"current_nll":current_after,"pass":passed,**extra})
            if passed:
                return {"accepted":True,"scale":scale,"trials":trials}
        for k,v in model.named_parameters():
            v.copy_(before[k])
        return {"accepted":False,"scale":0.,"trials":trials}


def survive_importance(fit_grads, function_grads, *, maps=None):
    """Empirical Fisher (EWC) and output-sensitivity (MAS) on parent fit only."""
    import torch
    need(len(fit_grads)==len(function_grads)==8,"SURVIVE_R5_IMPORTANCE_ROWS")
    weights={};summary={}
    for k in fit_grads[0]:
        fisher=sum(v[k].double().square() for v in fit_grads)/8
        mas=sum(v[k].double().abs() for v in function_grads)/8
        need(bool(torch.isfinite(fisher).all() and torch.isfinite(mas).all()),
             "SURVIVE_R5_IMPORTANCE_FINITE")
        def normalized(v):
            mean=float(v.mean())
            return (v/mean).clamp(max=10.) if mean>0 else torch.zeros_like(v)
        weights[k]=(normalized(fisher)+normalized(mas))*.5
        if maps is not None:
            maps["fisher"][k]=fisher
            maps["mas"][k]=mas
        summary[k]={"fisher_mean":float(fisher.mean()),"mas_mean":float(mas.mean()),
                    "combined_mean":float(weights[k].mean()),
                    "combined_max":float(weights[k].max())}
    return weights,summary


def survive_restore_protection(root, expected):
    """Read exact data-only method state bound to the caller's checkpoint identity."""
    import base64
    import torch
    from janus_model.extensions import native_portable as p
    root=Path(root)
    need(not root.is_symlink() and root.is_dir(),"SURVIVE_CAPSULE_ROOT")
    manifest_path=root/"manifest.json"
    need(not manifest_path.is_symlink() and 0<manifest_path.stat().st_size<=1_000_000,
         "SURVIVE_CAPSULE_MANIFEST_SIZE")
    meta=json.loads(manifest_path.read_bytes())
    lane.verify(meta)
    need(meta["sha256"]==expected["manifest"] and meta["identity"]==expected["identity"]
         and meta["schema"]=="janus.survive.protection.capsule.r1"
         and meta["authority"] is False and meta["production_promotion"] is False,
         "SURVIVE_CAPSULE_IDENTITY")
    result={}
    for key in ("fisher","mas","combined","anchor"):
        item=meta["maps"][key]
        path=root/(key+".json.gz")
        need(not path.is_symlink() and 0<path.stat().st_size<=10*1024*1024,
             "SURVIVE_CAPSULE_SIZE")
        packed=path.read_bytes()
        need(hashlib.sha256(packed).hexdigest()==item["archive_sha256"],"SURVIVE_CAPSULE_ARCHIVE_HASH")
        with gzip.open(path,"rb") as stream:
            data=stream.read(16_000_001)
        need(len(data)<=16_000_000,"SURVIVE_CAPSULE_UNPACK_BOUND")
        wrapper=json.loads(data)
        need(set(wrapper)=={"manifest","payload"},"SURVIVE_CAPSULE_WRAPPER")
        manifest=wrapper["manifest"]
        raw=base64.b64decode(wrapper["payload"],validate=True)
        need(p.verify(manifest) and manifest["sha256"]==item["manifest_sha256"]
             and manifest["kind"]==key and manifest["identity"]==meta["identity"]
             and len(raw)==manifest["payload_bytes"] and p.digest(raw)==manifest["payload_sha256"],
             "SURVIVE_CAPSULE_PAYLOAD")
        state=p.unpack(manifest["tree"],raw)
        need(type(state) is dict and set(state)==set(meta["parameter_schema"])
             and all(isinstance(v,torch.Tensor) and list(v.shape)==meta["parameter_schema"][k]["shape"]
                     and str(v.dtype)==(meta["parameter_schema"][k]["dtype"] if key=="anchor" else "torch.float64")
                     and (key=="anchor" or bool((v>=0).all())) for k,v in state.items()),
             "SURVIVE_CAPSULE_MAP_SCHEMA")
        result[key]=state
    # Verify that the two source maps really generate the archived combined map.
    for k,v in result["combined"].items():
        def norm(x):
            mean=float(x.mean())
            return (x/mean).clamp(max=10.) if mean>0 else torch.zeros_like(x)
        need(torch.equal(v,(norm(result["fisher"][k])+norm(result["mas"][k]))*.5),
             "SURVIVE_CAPSULE_COMBINED")
    return meta,result


def survive_save_protection(root,identity,maps,anchor,combined,state,*,origin):
    """Immutable lossless shards using the existing native portable codec."""
    import base64
    import torch
    from janus_model.extensions import native_portable as p
    root=Path(root);root.mkdir()
    contents={"fisher":maps["fisher"],"mas":maps["mas"],"combined":combined,"anchor":anchor}
    records={}
    for key,values in contents.items():
        tree,raw=p.pack(values)
        manifest=p.seal({"schema":"janus.survive.protection.map.r1","kind":key,
                         "identity":identity,"tree":tree,"payload_sha256":p.digest(raw),
                         "payload_bytes":len(raw)})
        wrapper=p.canonical({"manifest":manifest,"payload":base64.b64encode(raw).decode("ascii")})
        need(len(wrapper)<=16_000_000,"SURVIVE_CAPSULE_WRAPPER_BOUND")
        packed=gzip.compress(wrapper,compresslevel=6,mtime=0)
        need(len(packed)<=10*1024*1024,"SURVIVE_CAPSULE_PACK_BOUND")
        (root/(key+".json.gz")).write_bytes(packed)
        records[key]={"archive_sha256":hashlib.sha256(packed).hexdigest(),
                      "manifest_sha256":manifest["sha256"],"payload_bytes":len(raw)}
    meta=g1.save_json(root/"manifest.json",{
        "schema":"janus.survive.protection.capsule.r1","identity":identity,"origin":origin,
        "parameter_schema":{k:{"shape":list(v.shape),"dtype":str(v.dtype)} for k,v in anchor.items()},
        "maps":records,"state":state,"authority":False,"production_promotion":False})
    ref={"manifest":meta["sha256"],"identity":identity,"directory":root.name}
    restored,decoded=survive_restore_protection(root,ref)
    need(restored==meta and all(torch.equal(v,decoded[key][k])
                                for key,values in contents.items() for k,v in values.items()),
         "SURVIVE_CAPSULE_ROUNDTRIP")
    return {**ref,"exact_map_roundtrip":True,"origin":origin}


def survive_importance_displacement(model,before,anchor,weights,*,strength=1.):
    """Diagonal proximal trust metric, anchored to the exact G1 parent."""
    import torch
    with torch.no_grad():
        for k,v in model.named_parameters():
            d=v.detach().double()-before[k].double()
            # Penalize both this step and cumulative drift from the parent.
            drift=before[k].double()-anchor[k].double()
            need(strength in (.125,.25,.5,1.,2.,4.),"SURVIVE_R6_STRENGTH")
            w=weights[k]*strength
            candidate=d/(1.+w)
            # Do not impose a standalone motion when the proposal is zero.
            correction=(w*drift/(1.+w)).clamp(-d.abs(),d.abs())
            v.copy_(before[k].double()+candidate-correction)
            need(bool(torch.isfinite(v).all()),"SURVIVE_R5_IMPORTANCE_DELTA")


def survive_arcus_ceiling(previous, accepted, scale):
    """Train-only adaptive next-step budget; never consult held metrics."""
    need(previous in (1.,.5,.25,.125) and type(accepted) is bool
         and math.isfinite(scale) and 0<=scale<=previous,"SURVIVE_R5_ARCUS")
    if not accepted or scale<previous:
        return max(.125,previous*.5)
    return min(1.,previous*2.)


def survive_strength_options(current):
    """Fixed train-only exploration neighborhood, bounded to three variants."""
    need(current in (.125,.25,.5,1.,2.,4.),"SURVIVE_R6_STRENGTH")
    return list(dict.fromkeys((current,max(.125,current*.5),min(4.,current*2.))))


def survive_select_strength(trials):
    """All candidates already passed the unchanged per-group fit gate.
    Prefer actual current-row gain; ties favor stronger protection, then scale.
    """
    valid=[v for v in trials if v["accepted"]]
    return min(valid,key=lambda v:(v["trials"][-1]["current_nll"],-v["strength"],v["scale"])) if valid else None


def survive_layer_strength(current, pressure):
    """One bounded coordinate adjustment; pressure is a train-gradient proxy."""
    need(current in (.125,.25,.5,1.,2.,4.) and math.isfinite(pressure)
         and 0<=pressure<=1,"SURVIVE_R6B_LAYER_STRENGTH")
    return min(4.,current*2.) if pressure>.5 else max(.125,current*.5) if pressure<.25 else current


def survive_selective_weights(model,before,refs,normalized,previous,gradient):
    """Separate EWC/MAS scores per layer, no additional backward pass.
    Pressure = positive predicted memory-loss contributions / absolute
    contributions, maximized across each of the eight historical fit rows.
    This is a first-order proxy, not a retention guarantee.
    """
    import torch
    next_state={};effective={};diagnostics={}
    with torch.no_grad():
        for layer,items in gradient.groups(model).items():
            next_state[layer]={};diagnostics[layer]={}
            for kind in ("fisher","mas"):
                scores=[]
                for ref in refs:
                    positive=0.;absolute=0.
                    for k,v in items:
                        product=(v.detach().double()-before[k].double())*ref[k].double()*normalized[kind][k]
                        positive+=float(product.clamp(min=0).sum())
                        absolute+=float(product.abs().sum())
                    if absolute>0:scores.append(min(1.,positive/absolute))
                pressure=max(scores) if scores else 0.
                value=survive_layer_strength(previous[layer][kind],pressure)
                next_state[layer][kind]=value
                diagnostics[layer][kind]={"pressure":pressure,"before":previous[layer][kind],"proposed":value}
            for k,_ in items:
                effective[k]=(normalized["fisher"][k]*next_state[layer]["fisher"]
                              +normalized["mas"][k]*next_state[layer]["mas"])*.5
    return effective,next_state,diagnostics


def survive_validation_gate(initial,previous,after,risk):
    need(len(initial)==len(previous)==len(after)==2 and 0<=risk<=g1.RISK
         and all(math.isfinite(x) and x>=0 for x in (*initial,*previous,*after)),
         "SURVIVE_R6B_VALIDATION")
    return (math.fsum(after)<=math.fsum(previous)
            and all(y<=x*(1+risk) for x,y in zip(initial,after,strict=True)))


def survive_adaptive_research(parent_result, frozen, *, r3=False, r4=False, r5=False, r6=False, r6b=False, fixed_control=False):
    """One bounded matched intervention on the rejected G2 cohort.

    Reuse exact G1 parents and G2 fit rows; G1/G2 held rows only score
    candidates. Historical G2 OWN is the fixed control, not a new blind exam.
    Nothing in this lane grants production or successor admission.
    """
    r2_dest=lane.STATE/"SURVIVE_ADAPTIVE_PLASTICITY_R2"/frozen["sha256"]
    need((not r4 or r3) and (not r5 or r4) and (not r6 or r5) and (not r6b or r6) and (not fixed_control or r6b),"SURVIVE_R4_MODE")
    r3_dest=lane.STATE/"SURVIVE_ADAMW_LAYER_R3"/frozen["sha256"]
    r4_dest=lane.STATE/"SURVIVE_HOMEOSTASIS_R4"/frozen["sha256"]
    r5_dest=lane.STATE/"SURVIVE_GENERALIZATION_R5"/frozen["sha256"]
    r6_dest=lane.STATE/"SURVIVE_ADAPTIVE_META_R6"/frozen["sha256"]
    r6b_dest=lane.STATE/"SURVIVE_SELECTIVE_META_R6B"/frozen["sha256"]
    dest=(lane.STATE/"SURVIVE_FIXED_META_CONTROL_R6B"/frozen["sha256"] if fixed_control else r6b_dest if r6b else r6_dest if r6 else r5_dest if r5
          else r4_dest if r4 else r3_dest if r3 else r2_dest)
    r2=None;prior_r3=None;prior_r4=None;prior_r5=None;prior_r6=None;prior_r6b=None
    if fixed_control:
        if not (r6b_dest/"result.json").is_file():
            print("SURVIVE_R6B_CONTROL HOLD_ADAPTIVE_NOT_PUBLISHED",flush=True)
            return
        prior_r6b=lane.published(r6b_dest/"result.json");lane.verify(prior_r6b)
        need(prior_r6b["source_g2"]==frozen["sha256"]
             and prior_r6b["production_promotion"] is False
             and prior_r6b["proposed_optimizer_steps"]==12,"SURVIVE_R6B_CONTROL_BIND")
    if r6b:
        if not (r6_dest/"result.json").is_file():
            print("SURVIVE_R6B HOLD_R6A_NOT_PUBLISHED",flush=True)
            return
        prior_r6=lane.published(r6_dest/"result.json");lane.verify(prior_r6)
        need(prior_r6["source_g2"]==frozen["sha256"] and prior_r6["production_promotion"] is False,
             "SURVIVE_R6B_R6A_BIND")
    if r6:
        if not (r5_dest/"result.json").is_file():
            print("SURVIVE_R6 HOLD_R5_NOT_PUBLISHED",flush=True)
            return
        prior_r5=lane.published(r5_dest/"result.json")
        lane.verify(prior_r5)
        need(prior_r5["source_g2"]==frozen["sha256"]
             and prior_r5["production_promotion"] is False
             and prior_r5["homeostasis_fit_only"] is True
             and set(prior_r5["agents"])==set(frozen["agents"]),"SURVIVE_R6_R5_BIND")
        if not all(v.get("protection_capsule",{}).get("exact_map_roundtrip") is True
                   for v in prior_r5["agents"].values()):
            print("SURVIVE_R6 HOLD_NO_ORIGINAL_MAPS",flush=True)
            return
    if r5:
        if not (r4_dest/"result.json").is_file():
            print("SURVIVE_R5 HOLD_R4_NOT_PUBLISHED",flush=True)
            return
        prior_r4=lane.published(r4_dest/"result.json")
        lane.verify(prior_r4)
        need(prior_r4["source_g2"]==frozen["sha256"]
             and prior_r4["proposed_optimizer_steps"]==16
             and prior_r4["production_promotion"] is False
             and prior_r4["homeostasis_fit_only"] is True,"SURVIVE_R5_R4_BIND")
        if all(v["local_dual_pass"] for v in prior_r4["agents"].values()):
            print("SURVIVE_R5 HOLD_R4_ALREADY_PASSED",flush=True)
            return
    if r4:
        if not (r3_dest/"result.json").is_file():
            print("SURVIVE_R4 HOLD_R3_NOT_PUBLISHED",flush=True)
            return
        prior_r3=lane.published(r3_dest/"result.json")
        lane.verify(prior_r3)
        need(prior_r3["source_g2"]==frozen["sha256"]
             and prior_r3["gradient_updates_new"]==16
             and prior_r3["production_promotion"] is False
             and prior_r3["independent_exam"] is False,"SURVIVE_R4_R3_BIND")
        if all(v["local_dual_pass"] for v in prior_r3["agents"].values()):
            print("SURVIVE_R4 HOLD_R3_ALREADY_PASSED",flush=True)
            return
    if r3:
        if not (r2_dest/"result.json").is_file():
            print("SURVIVE_R3 HOLD_R2_NOT_PUBLISHED",flush=True)
            return
        r2=lane.published(r2_dest/"result.json")
        lane.verify(r2)
        need(r2["source_g2"]==frozen["sha256"] and r2["gradient_updates_new"]==16
             and r2["production_promotion"] is False
             and r2["independent_exam"] is False,"SURVIVE_R3_R2_BIND")
        if all(v["local_dual_pass"] for v in r2["agents"].values()):
            print("SURVIVE_R3 HOLD_R2_ALREADY_PASSED",flush=True)
            return
    version="r6b_control" if fixed_control else "r6b" if r6b else "r6" if r6 else "r5" if r5 else "r4" if r4 else "r3" if r3 else "r2"
    arm=("SURVIVE_FIXED_META_CONTROL_OWN" if fixed_control else "SURVIVE_SELECTIVE_META_OWN" if r6b else "SURVIVE_ADAPTIVE_META_OWN" if r6 else "SURVIVE_GENERALIZATION_OWN" if r5 else "SURVIVE_HOMEOSTASIS_OWN" if r4 else
         "SURVIVE_ADAMW_LAYER_OWN" if r3 else "SURVIVE_ADAPTIVE_OWN")
    legacy_r5=None
    if (dest/"result.json").is_file():
        prior=lane.published(dest/"result.json")
        lane.verify(prior)
        need(prior["source_g2"]==frozen["sha256"],"SURVIVE_R2_FROZEN")
        if not r5:
            return
        if all("protection_capsule" in v for v in prior["agents"].values()):
            for a,v in prior["agents"].items():
                ref=v["protection_capsule"]
                need(ref["identity"]["agent"]==a and ref["identity"]["child_manifest"]==v["manifest_sha256"]
                     and ref["identity"]["child_tensor"]==v["tensor"],"SURVIVE_CAPSULE_CHILD")
                survive_restore_protection(dest/ref["directory"],ref)
            print("SURVIVE_"+version.upper()+" PROTECTION_CAPSULE_RELOAD",prior["sha256"],flush=True)
            return
        need(not r6,"SURVIVE_R6_FROZEN_CAPSULE_MISSING")
        legacy_r5=prior
        dest=lane.STATE/"SURVIVE_PROTECTION_CUSTODY_R6"/prior["sha256"]
        if (dest/"result.json").is_file():
            custody=lane.published(dest/"result.json")
            lane.verify(custody)
            need(custody["source_r5"]==prior["sha256"],"SURVIVE_CAPSULE_SOURCE")
            for a,ref in custody["agents"].items():
                need(ref["identity"]["agent"]==a and ref["identity"]["child_manifest"]==prior["agents"][a]["manifest_sha256"],
                     "SURVIVE_CAPSULE_CHILD")
                survive_restore_protection(dest/ref["directory"],ref)
            print("SURVIVE_R6 PROTECTION_CAPSULE_RELOAD",custody["sha256"],flush=True)
            return
    need(not dest.exists(),"SURVIVE_R2_PARTIAL")
    if not frozen.get("survive_retention_summary"):
        print("SURVIVE_R2 HOLD_NO_R1_EVIDENCE",flush=True)
        return
    p=lane.published(g1.ROOT/"plan.json")
    q=lane.published(ROOT/"plan.json")
    for obj in (parent_result,frozen,p,q):
        lane.verify(obj)
    need(q["sha256"]==frozen["plan"] and p["sha256"]==q["parent_plan"]
         and parent_result["sha256"]==q["parent_result"]==frozen["parent_result"]
         and q["steps"]==p["steps_per_arm"]==g1.STEPS==8
         and q["lr"]==p["lr"]==g1.LR and q["risk"]==p["risk_veto"]==g1.RISK
         and len(q["agents"])==2 and set(q["agents"])==set(p["agents"])==set(frozen["agents"])
         and frozen["gradient_updates_new"]==48,"SURVIVE_R2_SOURCE")
    if all(frozen["agents"][a]["arms"]["OWN"]["survive_retention"]["passed"] for a in q["agents"]):
        print("SURVIVE_R2 HOLD_NO_OWN_REGRESSION",flush=True)
        return
    cohorts=(p["train"],p["held"],q["train"],q["held"])
    for key in ("root","task","feature_sha256"):
        groups=[{r[key] for r in rows} for rows in cohorts]
        need(all(groups[i].isdisjoint(groups[j]) for i in range(4) for j in range(i)),
             "SURVIVE_R2_HOLDOUT_FIREWALL")
    need(len(p["train"])==len(q["train"])==g1.STEPS
         and len(p["held"])==len(q["held"])==4,"SURVIVE_R2_COHORT")
    need(q["survive_retention_protocol"]["probe_sha256"]==lane.digest(p["held"]),
         "SURVIVE_R2_PROBE_BIND")
    # Deterministically reserve the first G2 training row of each class.
    # These are previously used historical fit data, not a new blind exam.
    validation_rows=[next(r for r in q["train"] if r["target"]==k) for k in g1.LABELS] if r6b else []
    fit_rows=[r for r in q["train"] if r not in validation_rows]
    proposals=len(fit_rows)
    need(not r6b or (proposals==6 and len(validation_rows)==2),"SURVIVE_R6B_SPLIT")
    if fixed_control:
        need(prior_r6b["validation_sha256"]==lane.digest(validation_rows)
             and prior_r6b["optimization_fit_sha256"]==lane.digest(fit_rows),
             "SURVIVE_R6B_CONTROL_SPLIT")
    memory={k:[r for r in p["train"] if r["target"]==k] for k in g1.LABELS}
    need(all(len(v)==4 for v in memory.values()),"SURVIVE_R2_BALANCE")
    import torch
    import torch.nn.functional as F
    from janus_model import train_registry as n
    from janus_model.extensions import native_continuity as c
    from tools import conductor_live_experience_train_r1 as t
    from tools import native_causal_gradient_r60 as gradient
    from tools.demiurge_agent_r53 import tensors
    recovery,feedback=g1.published_recovery()
    need(recovery is not None and recovery["sha256"]==p["recovery"]
         and feedback["sha256"]==p["g4_feedback"],"SURVIVE_R2_RECOVERY")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    context=q["inherited_context"]
    need(all(0<len(r["feature"])<=context for rows in cohorts for r in rows),
         "SURVIVE_R2_CONTEXT")
    champion=t.filehash(t.PARENT)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="survive-r2-",dir=dest.parent) as tmp:
        work=Path(tmp)
        bases=g1.historical_models(recovery,work,n)
        # Recover the exact migrated G1 architecture before reading its archive.
        elastic=p.get("elastic_context")
        if elastic is not None:
            inherited=min(recovery["agents"][a]["configuration"]["context_length"] for a in q["agents"])
            probe=torch.tensor([p["train"][0]["feature"][:inherited]],dtype=torch.long)
            for a in q["agents"]:
                need(tensors(bases[a])==elastic["agents"][a]["historical_tensor"],
                     "SURVIVE_R2_ELASTIC_PARENT")
                bases[a],_=t.elastic_parent(bases[a],probe,context)
                need(tensors(bases[a])==p["parent_tensors"][a]
                     ==elastic["agents"][a]["candidate_tensor"],"SURVIVE_R2_ELASTIC_BIND")
        def inputs(r):
            return (torch.tensor([r["feature"]],dtype=torch.long),
                    torch.tensor([int(r["target"]=="failure")]))
        def logits(m,x):
            z,_=m(x)
            return z[:,-1,[t.LABEL["success"],t.LABEL["failure"]]]
        def objective(m,r):
            x,y=inputs(r)
            return F.cross_entropy(logits(m,x),y)
        @torch.no_grad()
        def evaluate(m,rows):
            m.eval()
            out=[{"root":r["root"],"task":r["task"],"target":r["target"],
                  "nll":float(objective(m,r))} for r in rows]
            need(all(math.isfinite(v["nll"]) and v["nll"]>=0 for v in out),
                 "SURVIVE_R2_FINITE")
            return {"per_group":out,"mean":math.fsum(v["nll"] for v in out)/len(out)}
        own,docs=t.own_streams(work)
        anchor=n.tokens(n.DEFAULT_ANCHOR)
        def protect(m):
            return {"own":t.fixed_eval(m,own[1],min(128,context),g1.SEED+1),
                    "anchor":t.fixed_eval(m,anchor,min(128,context),g1.SEED+1)}
        stage=work/"publish";stage.mkdir()
        protocol=g1.save_json(stage/"plan.json",{
            "schema":f"janus.survive.adaptive.plasticity.{version}.plan",
            **({"source_r2":r2["sha256"],"optimizer_policy":"ADAMW_MOMENTS_ADVANCE__PROJECT_ACTUAL_PARAMETER_DELTA",
                "ego_policy":"RESEARCH_QUARANTINE__INDEPENDENT_EGO_REQUIRED"} if r3 else {}),
            **({"source_r3":prior_r3["sha256"],"actual_fit_gate":"EVERY_G1_FIT_GROUP_NONINCREASE_AND_CURRENT_ROW_STRICT_GAIN",
                "scales":[1.,.5,.25,.125,.0625],"maximum_proposals":2*proposals,
                "maximum_fit_line_search_evaluations":10*proposals if r6b else 240 if r6 else 80,
                "rejected_step":"RESTORE_WEIGHTS_OPTIMIZER_AND_RNG__NO_ACCEPTED_UPDATE",
                "moment_policy":"RETAIN_PCGRAD_MOMENTS_ONLY_FOR_ACCEPTED_DISPLACEMENT"} if r4 else {}),
            **({"source_r4":prior_r4["sha256"],
                "importance":"EWC_EMPIRICAL_FISHER_PLUS_MAS_SQUARED_LOGIT_NORM_SENSITIVITY__PARENT_FIT_ONLY",
                "importance_normalization":"PER_TENSOR_MEAN_CLIP_10_EQUAL_MIX",
                "importance_policy":"DIAGONAL_PROXIMAL_DISPLACEMENT_BEFORE_GEM",
                "arcus_policy":"START_HALF__DOUBLE_ON_FULL_ACCEPT__HALVE_ON_BACKTRACK_OR_REJECT__FLOOR_EIGHTH",
                "maximum_extra_mas_gradient_evaluations":0 if r6 else 16,
                "admission_comparison":"NO_WORSE_THAN_R4_NEW_HELD_AND_STRICT_RETENTION"} if r5 else {}),
            **({"source_r5":prior_r5["sha256"],"scope":"MATCHED_G1_PARENT_METHOD_REUSE__NOT_R5_WEIGHT_SUCCESSOR",
                "strength_policy":"FIT_ONLY_THREE_NEIGHBORS__BEST_CURRENT_ROW_GAIN__TIE_STRONGER",
                "strength_bounds":[.125,4.],"initial_strength":1.,
                "maximum_strength_trials":48,"maximum_total_fit_line_search_evaluations":240,
                "importance_source":"EXACT_R5_CAPSULE_MAPS__NO_IMPORTANCE_RECOMPUTE",
                "admission_comparison_r6":"STRICT_RETENTION__NEW_HELD_GAIN_AT_LEAST_R4_AND_R5"} if r6 else {}),
            **({"source_r6a":prior_r6["sha256"],
                "strength_policy":"FIXED_UNIT_EWC_MAS_PER_LAYER" if fixed_control else "ONE_LAYERWISE_EWC_MAS_PRESSURE_PROPOSAL_PER_ROW",
                "initial_strength":1.,"maximum_strength_trials":2*proposals,
                "maximum_total_fit_line_search_evaluations":10*proposals,
                "validation_policy":"RESERVED_FIRST_ROW_PER_CLASS__NO_GRADIENT__MEAN_NONINCREASE__PER_ROW_ORIGINAL_RISK",
                "validation_sha256":lane.digest(validation_rows),"optimization_fit_sha256":lane.digest(fit_rows),
                "validation_scope":"HISTORICAL_TRAIN_ROWS_RESERVED_IN_R6B_ONLY",
                "comparison_scope":"DIFFERENT_FIT_BUDGET__HISTORICAL_DIAGNOSTIC_ONLY"} if r6b else {}),
            **({"source_r6b":prior_r6b["sha256"],"matched_control":True,
                "control_variable":"NO_ADAPTATION__FIXED_UNIT_COEFFICIENTS",
                "scope_control":"IDENTICAL_PARENT_FIT_VALIDATION_AND_MAX_PROPOSAL_BUDGET"} if fixed_control else {}),
            "source_g1":parent_result["sha256"],"source_g2":frozen["sha256"],
            "source_g1_plan":p["sha256"],"source_g2_plan":q["sha256"],
            "source_code":t.git("rev-parse","HEAD").decode().strip(),
            "agents":q["agents"],"memory_fit_sha256":lane.digest(p["train"]),
            "current_fit_sha256":lane.digest(q["train"]),
            "retention_probe_sha256":lane.digest(p["held"]),
            "acquisition_probe_sha256":lane.digest(q["held"]),
            "memory_schedule":"ALL_EIGHT_G1_FIT_ROWS_PER_STEP" if r4 else "ONE_FIXED_G1_FIT_ROW_PER_CLASS_PER_STEP_CYCLIC",
            "policy":("INHERITED_EWC_MAS__FIT_ADAPTIVE_STRENGTH__GEM__ARCUS" if r6 else "EWC_MAS_DIAGONAL_PROXIMAL__GEM__HOMEOSTASIS__ARCUS" if r5 else "LAYER_PCGRAD__EIGHT_GROUP_GEM_DISPLACEMENT__ACTUAL_FIT_BACKTRACK" if r4 else "LAYER_PCGRAD__TWO_CLASS_DISPLACEMENT_CONSTRAINTS" if r3
                      else "EXISTING_ATLAS_A_GEM__HALF_LR_ON_NEGATIVE_DOT"),
            "control":"FROZEN_G2_OWN__MATCHED_PARENT_AND_CURRENT_FIT_ORDER",
            "steps_per_agent":proposals,"maximum_updates":2*proposals,
            "maximum_memory_gradient_evaluations":16*proposals if r4 else 32 if r3 else 16,"maximum_memory_rows":16*proposals if r4 else 32,
            "risk":g1.RISK,"historical_control":True,"fresh_independent_exam":False,
            "runtime_replay_policy":"EXACT_BOTH_AGENTS_ALL_G1_G2_PROBES_TWICE_BEFORE_ANY_UPDATE",
            "authority":False,"production_promotion":False,"independent_exam":False})
        prepared={}
        for a in q["agents"]:
            rec=q["parents"][a]
            original=parent_result["agents"][a]["arms"][rec["arm"]]
            ctrl=frozen["agents"][a]["arms"]["OWN"]
            name=a+"-"+rec["arm"]+".continuity.json.gz"
            path=g1.ROOT/name
            need(original["archive"]==name and original["restore_verified"] is True
                 and original["protected_no_harm"] is True
                 and rec["tensor"]==original["tensor"]
                 and rec["manifest"]==original["manifest_sha256"]
                 and rec["archive_sha256"]==original["archive_sha256"]
                 and original["optimizer_steps"]==g1.STEPS
                 and not path.is_symlink() and 0<path.stat().st_size<=g1.CAP
                 and t.git("rev-parse",q["parent_publication"]+":"+str(path))==t.git("rev-parse","HEAD:"+str(path)),
                 "SURVIVE_R2_ARCHIVE_BIND")
            need(hashlib.sha256(path.read_bytes()).hexdigest()==rec["archive_sha256"],
                 "SURVIVE_R2_ARCHIVE_HASH")
            with gzip.open(path,"rb") as stream:
                raw=stream.read(c.MAX_FILE+1)
            need(0<len(raw)<=c.MAX_FILE,"SURVIVE_R2_ARCHIVE_LIMIT")
            directory=work/(a+"-parent");directory.mkdir()
            (directory/"latest.json").write_bytes(raw)
            ident=json.loads(raw)["manifest"]["identity"]
            m=copy.deepcopy(bases[a])
            need(ident["agent"]==a and ident["arm"]==rec["arm"]
                 and ident["plan"]==p["sha256"] and ident["config"]==m.config.to_dict()
                 and ident["parent"]==p["parent_checkpoints"][a]
                 and ident["steps"]==g1.STEPS and ident["optimizer_step_offset"]==0,
                 "SURVIVE_R2_IDENTITY")
            opt=torch.optim.AdamW(m.parameters(),lr=g1.LR,weight_decay=.01)
            g=torch.Generator()
            c.restore(directory,ident,rec["manifest"],m,opt,g)
            need(tensors(m)==rec["tensor"],"SURVIVE_R2_PARENT_TENSORS")
            saved,_=c.read(directory,ident,rec["manifest"])
            actual=opt.state_dict()
            expected=saved["optimizer"]
            need(actual["param_groups"]==expected["param_groups"]
                 and set(actual["state"])==set(expected["state"])
                 and all(set(actual["state"][i])==set(v)
                         and all(torch.equal(actual["state"][i][k],value) for k,value in v.items())
                         for i,v in expected["state"].items())
                 and torch.equal(torch.get_rng_state(),saved["torch_rng"])
                 and torch.equal(g.get_state(),saved["batch_rng"])
                 and random.getstate()==saved["python_rng"],"SURVIVE_PARENT_EXACT_STATE")
            prepared[a]=(m,opt,g,directory,ident,rec,ctrl)
        def profile():
            return {"threads":torch.get_num_threads(),
                    "mkldnn":bool(torch.backends.mkldnn.enabled),
                    "mha_fastpath":bool(torch.backends.mha.get_fastpath_enabled())}
        def apply_profile(v):
            torch.set_num_threads(v["threads"])
            torch.backends.mkldnn.enabled=v["mkldnn"]
            torch.backends.mha.set_fastpath_enabled(v["mha_fastpath"])
        def indexed(rows):
            out={(v["root"],v["task"],v["target"]):v["nll"] for v in rows}
            need(len(out)==len(rows) and all(math.isfinite(x) for x in out.values()),
                 "SURVIVE_REPLAY_PROBE_IDENTITY")
            return out
        def compare_scores(actual,expected):
            need(actual.keys()==expected.keys(),"SURVIVE_REPLAY_PROBE_IDENTITY")
            return {"exact":all(actual[k].hex()==expected[k].hex() for k in expected),
                    "max_abs_delta":max(abs(actual[k]-expected[k]) for k in expected),
                    "rows":[{"root":k[0],"task":k[1],"target":k[2],
                             "actual_hex":actual[k].hex(),"expected_hex":expected[k].hex()}
                            for k in sorted(expected)]}
        original_profile=profile()
        profiles=[original_profile]
        for threads in (2,1):
            for mkldnn in (True,False):
                for fast in (True,False):
                    v={"threads":threads,"mkldnn":mkldnn,"mha_fastpath":fast}
                    if v not in profiles:profiles.append(v)
        trials=[];selected=None
        for settings in profiles:
            apply_profile(settings)
            checks={}
            for a,(m,opt,g,directory,ident,rec,ctrl) in prepared.items():
                c.restore(directory,ident,rec["manifest"],m,opt,g)
                historical={(v["root"],v["task"],v["target"]):v["parent_nll"]
                            for v in ctrl["survive_retention"]["rows"]}
                expected_fresh=indexed(q["frozen_parent_held_diagnostic"][a]["per_group"])
                if r3:
                    need(historical=={(v["root"],v["task"],v["target"]):v["parent_nll"]
                                     for v in r2["agents"][a]["retention"]["rows"]}
                         and expected_fresh==indexed(r2["agents"][a]["parent_held"]["per_group"]),
                         "SURVIVE_REPLAY_R1_R2_REFERENCE_BIND")
                checks[a]={}
                for key,rows,expected in (("G1",p["held"],historical),
                                          ("G2",q["held"],expected_fresh)):
                    one=indexed(evaluate(m,rows)["per_group"])
                    two=indexed(evaluate(m,rows)["per_group"])
                    checks[a][key]={**compare_scores(one,expected),
                                    "repeat_exact":compare_scores(two,one)["exact"]}
            passed=all(v["exact"] and v["repeat_exact"] for a in checks.values() for v in a.values())
            trials.append({"profile":settings,"agents":checks,"exact":passed})
            if passed:
                selected=settings
                break
        # Write diagnostics even on HOLD, without modifying any frozen results.
        audit_root=lane.STATE/"SURVIVE_PARENT_REPLAY_R1"/frozen["sha256"]
        audit_root.mkdir(parents=True,exist_ok=True)
        key_retry=os.environ.get("GITHUB_JOB")=="survive-key-runtime-retry"
        audit_path=audit_root/(version+"-"+os.environ["GITHUB_RUN_ID"]+"-"+os.environ.get("GITHUB_RUN_ATTEMPT","1")+("-key-retry" if key_retry else "")+".json")
        need(not audit_path.exists(),"SURVIVE_REPLAY_RECEIPT_IMMUTABLE")
        audit=g1.save_json(audit_path,{
            "schema":"janus.survive.parent.replay.r1","source_g1":parent_result["sha256"],
            "source_g2":frozen["sha256"],"source_r2":r2["sha256"] if r3 else None,
            "run":os.environ["GITHUB_RUN_ID"],"runtime":c.fingerprint(),
            "key_retry":key_retry,"hardware_admission":"EXACT_HISTORICAL_HEX_REPLAY_REQUIRED",
            "matmul_precision":torch.get_float32_matmul_precision(),
            "original_profile":original_profile,"selected_profile":selected,
            "trials":trials,"exact_optimizer_rng_and_weights":True,
            "status":"EXACT_REPLAY" if selected is not None else "HOLD_NO_EXACT_RUNTIME",
            "gradient_updates_new":0,"authority":False,"production_promotion":False,
            "independent_exam":False})
        print("SURVIVE_PARENT_REPLAY",audit["sha256"],audit["status"],flush=True)
        if selected is None:
            apply_profile(original_profile)
            return
        apply_profile(selected)
        outcomes={}
        for a,(m,opt,g,directory,ident,rec,ctrl) in prepared.items():
            c.restore(directory,ident,rec["manifest"],m,opt,g)
            old=evaluate(m,p["held"])
            baseline=evaluate(m,q["held"])
            historical={(v["root"],v["task"],v["target"]):v["parent_nll"]
                        for v in ctrl["survive_retention"]["rows"]}
            need(compare_scores(indexed(old["per_group"]),historical)["exact"]
                 and compare_scores(indexed(baseline["per_group"]),
                     indexed(q["frozen_parent_held_diagnostic"][a]["per_group"]))["exact"],
                 "SURVIVE_EXACT_REPLAY_BEFORE_GRADIENT")
            protected_before=protect(m)
            initial_fit=[v["nll"] for v in evaluate(m,p["train"])["per_group"]] if r4 else None
            m.train()
            trace=[];observations=[]
            if r5:
                anchor_weights={k:v.detach().clone() for k,v in m.named_parameters()}
                ceiling=.5
                importance=None
                importance_maps={"fisher":{},"mas":{}}
            if r6:
                # R5 failed the full exam: reuse only the method, not its child weights.
                # Identical G1 weights/AdamW and G2 fit order make the comparison matched.
                setup_start=time.process_time_ns()
                previous=prior_r5["agents"][a]
                ref=previous["protection_capsule"]
                need(ref["identity"]["agent"]==a and ref["identity"]["parent_tensor"]==rec["tensor"]
                     and ref["identity"]["parent_manifest"]==rec["manifest"]
                     and ref["identity"]["child_manifest"]==previous["manifest_sha256"]
                     and ref["identity"]["child_tensor"]==previous["tensor"]
                     and ref["identity"]["fit_sha256"]==lane.digest(p["train"])
                     and ref["identity"]["config"]==m.config.to_dict(),"SURVIVE_R6_CAPSULE_BIND")
                method_meta,method=survive_restore_protection(r5_dest/ref["directory"],ref)
                need(method_meta["origin"]=="ORIGINAL_R5_RUNTIME"
                     and method_meta["state"]["initial_fit"]==initial_fit
                     and method_meta["state"]["risk"]==g1.RISK
                     and all(torch.equal(v,method["anchor"][k]) for k,v in anchor_weights.items()),
                     "SURVIVE_R6_ANCHOR")
                importance_maps={k:method[k] for k in ("fisher","mas")}
                importance=method["combined"]
                importance_summary=previous["importance_summary"]
                strength=1.
                if r6b:
                    # R6A's coefficients did not pass: preserve negative history,
                    # initialize separate layer coefficients rather than promote them.
                    normalized={}
                    for kind in ("fisher","mas"):
                        normalized[kind]={}
                        for k,v in importance_maps[kind].items():
                            mean=float(v.mean())
                            normalized[kind][k]=(v/mean).clamp(max=10.) if mean>0 else torch.zeros_like(v)
                    layer_state={key:{"fisher":1.,"mas":1.} for key in gradient.groups(m)}
                    validation_initial=[v["nll"] for v in evaluate(m,validation_rows)["per_group"]]
                    m.train()
                setup_cpu=max(1,time.process_time_ns()-setup_start)
            child_ident={"parent":rec["tensor"],"parent_manifest":rec["manifest"],
                         "agent":a,"arm":arm,"plan":protocol["sha256"],
                         "steps":g1.STEPS,"optimizer_step_offset":g1.STEPS,"lr":g1.LR,
                         "config":m.config.to_dict()}
            if legacy_r5 is not None:
                # The old run may have frozen before the custody patch arrived.
                # Recompute from its exact G1 parent without any optimizer step.
                with torch.random.fork_rng(devices=[]):
                    m.eval()
                    params=list(m.named_parameters())
                    def grad(value):
                        return {k:v.detach() for (k,_),v in zip(params,torch.autograd.grad(
                            value,[v for _,v in params],allow_unused=False),strict=True)}
                    fit_refs=[grad(objective(m,r)) for r in p["train"]]
                    mas_refs=[grad(logits(m,inputs(r)[0]).square().sum()) for r in p["train"]]
                    importance,importance_summary=survive_importance(fit_refs,mas_refs,maps=importance_maps)
                previous=legacy_r5["agents"][a]
                need(importance_summary==previous["importance_summary"]
                     and initial_fit==previous["initial_fit"]
                     and selected==legacy_r5["runtime_profile"],"SURVIVE_LEGACY_IMPORTANCE_REPLAY")
                old_dir=lane.STATE/"SURVIVE_GENERALIZATION_R5"/frozen["sha256"]
                old_archive=old_dir/previous["archive"]
                need(not old_archive.is_symlink() and 0<old_archive.stat().st_size<=g1.CAP
                     and hashlib.sha256(old_archive.read_bytes()).hexdigest()==previous["archive_sha256"],
                     "SURVIVE_LEGACY_CHILD_ARCHIVE")
                with gzip.open(old_archive,"rb") as stream:
                    raw=stream.read(c.MAX_FILE+1)
                need(0<len(raw)<=c.MAX_FILE,"SURVIVE_LEGACY_CHILD_BOUND")
                child_dir=work/(a+"-legacy");child_dir.mkdir()
                (child_dir/"latest.json").write_bytes(raw)
                old_ident=json.loads(raw)["manifest"]["identity"]
                need(old_ident["agent"]==a and old_ident["config"]==m.config.to_dict()
                     and (old_ident["plan"]==legacy_r5["plan"] if previous["gradient_updates"] else old_ident==ident),
                     "SURVIVE_LEGACY_CHILD_IDENTITY")
                c.restore(child_dir,old_ident,previous["manifest_sha256"],m,opt,g)
                need(tensors(m)==previous["tensor"]
                     and [v["nll"] for v in evaluate(m,p["train"])["per_group"]]==previous["final_fit"]
                     and evaluate(m,q["held"])==previous["current_held"]
                     and survive_retention(old,evaluate(m,p["held"]),g1.RISK)==previous["retention"],
                     "SURVIVE_LEGACY_CHILD_REPLAY")
                identity={"agent":a,"source_g1":parent_result["sha256"],"source_g2":frozen["sha256"],
                          "parent_tensor":rec["tensor"],"parent_manifest":rec["manifest"],
                          "child_tensor":previous["tensor"],"child_manifest":previous["manifest_sha256"],
                          "child_archive_sha256":previous["archive_sha256"],"plan":legacy_r5["plan"],
                          "fit_sha256":lane.digest(p["train"]),"config":m.config.to_dict(),
                          "policy_code":lane.published(old_dir/"plan.json")["source_code"],
                          "runtime_profile":selected}
                state={"arcus_next_ceiling":previous["observations"][-1]["arcus"]["next_ceiling"],
                       "initial_fit":previous["initial_fit"],"final_fit":previous["final_fit"],
                       "memory_roots":[r["root"] for r in p["train"]],
                       "method_history":[{"arcus":o["arcus"],"homeostasis":o["homeostasis"]}
                                         for o in previous["observations"]],
                       "accepted_updates":previous["gradient_updates"],"optimizer_steps":previous["optimizer_steps"],
                       "training_cursor":len(previous["observations"]),"risk":g1.RISK,
                       "fit_only":True,"independent_exam":False}
                outcomes[a]=survive_save_protection(stage/(a+"-protection"),identity,importance_maps,
                                                     anchor_weights,importance,state,
                                                     origin="RECONSTRUCTED_FROM_EXACT_PARENT__SUMMARY_MATCH__ORIGINAL_MAP_BYTES_UNAVAILABLE")
                continue
            started=time.process_time_ns()
            for i,row in enumerate(fit_rows,1):
                refs=p["train"] if r4 else [memory[k][(i-1)%len(memory[k])] for k in g1.LABELS]
                if r4:
                    pre_opt=copy.deepcopy(opt.state_dict())
                    pre_rng=(random.getstate(),torch.get_rng_state().clone(),g.get_state().clone())
                    previous_fit=[v["nll"] for v in evaluate(m,p["train"])["per_group"]]
                    current_before=evaluate(m,[row])["mean"]
                    if r6b:
                        validation_previous=[v["nll"] for v in evaluate(m,validation_rows)["per_group"]]
                    m.train()
                # No extra RNG consumption from the historical gradient.
                with torch.random.fork_rng(devices=[]):
                    m.eval()
                    try:
                        params=list(m.named_parameters())
                        if r3:
                            class_refs=[{k:v.detach() for (k,_),v in zip(params,torch.autograd.grad(
                                objective(m,r),[v for _,v in params],allow_unused=False),strict=True)}
                                for r in refs]
                            if r4:
                                group_refs=class_refs
                                if r5 and importance is None:
                                    mas_refs=[]
                                    for r in refs:
                                        x,_=inputs(r)
                                        functional=logits(m,x).square().sum()
                                        mas_refs.append({k:v.detach() for (k,_),v in zip(params,torch.autograd.grad(
                                            functional,[v for _,v in params],allow_unused=False),strict=True)})
                                    importance,importance_summary=survive_importance(group_refs,mas_refs,maps=importance_maps)
                                    del mas_refs
                                class_refs=[{k:sum(group_refs[j][k] for j,r in enumerate(refs) if r["target"]==label)/4
                                             for k,_ in params} for label in g1.LABELS]
                        else:
                            mem_loss=sum(objective(m,r) for r in refs)/len(refs)
                            mem={k:v.detach() for (k,_),v in zip(params,torch.autograd.grad(
                                mem_loss,[v for _,v in params],allow_unused=False),strict=True)}
                    finally:
                        m.train()
                x,y=inputs(row)
                z=logits(m,x);loss=F.cross_entropy(z,y);obs={}
                if r3:
                    before_step={k:v.detach().clone() for k,v in m.named_parameters()}
                def hook(model):
                    if r3:
                        survive_layer_pcgrad(model,class_refs,gradient,obs)
                        lr=survive_adaptive_lr(-1. if obs["atlas_projection"]["conflict"] else 0.,g1.LR)
                    else:
                        gradient.atlas_global_projection(model,mem,"atlas-agem",obs)
                        lr=survive_adaptive_lr(obs["global_before"]["dot"],g1.LR)
                    opt.param_groups[0]["lr"]=lr
                    obs["lr"]=lr
                try:
                    val=n.maat_guarded_step(m,opt,z,loss,i,training_identity=lane.digest(child_ident),
                                            gradient_transform=hook)
                finally:
                    opt.param_groups[0]["lr"]=g1.LR
                if r4:
                    def fit_scores():
                        return ([v["nll"] for v in evaluate(m,p["train"])["per_group"]],
                                evaluate(m,[row])["mean"])
                if r6b:
                    if fixed_control:
                        effective=importance
                        next_layers=layer_state
                        pressure={}
                    else:
                        effective,next_layers,pressure=survive_selective_weights(m,before_step,group_refs,
                                                                                 normalized,layer_state,gradient)
                    survive_importance_displacement(m,before_step,anchor_weights,effective)
                    obs["adamw_displacement"]=survive_guard_displacement(m,before_step,group_refs,gradient)
                    def validation():
                        after=[v["nll"] for v in evaluate(m,validation_rows)["per_group"]]
                        passed=survive_validation_gate(validation_initial,validation_previous,after,g1.RISK)
                        return passed,{"validation_nll":after,"validation_pass":passed}
                    decision=survive_homeostasis_backtrack(m,before_step,fit_scores,initial_fit,
                                                           previous_fit,current_before,ceiling=ceiling,
                                                           validation=validation)
                    obs["layer_meta"]={"pressure":pressure,"before":layer_state,"proposed":next_layers,
                                       "accepted":decision["accepted"],"validation_before":validation_previous}
                    if decision["accepted"]:layer_state=next_layers
                    obs["layer_meta"]["next"]=layer_state
                elif r6:
                    # One real AdamW proposal; test bounded strength variants of
                    # the same displacement. No optimizer advances during selection.
                    raw_proposal={k:v.detach().clone() for k,v in m.named_parameters()}
                    trials=[];best=None;best_weights=None
                    for candidate_strength in survive_strength_options(strength):
                        with torch.no_grad():
                            for k,v in m.named_parameters():v.copy_(raw_proposal[k])
                        survive_importance_displacement(m,before_step,anchor_weights,importance,
                                                        strength=candidate_strength)
                        projected=survive_guard_displacement(m,before_step,group_refs,gradient)
                        trial=survive_homeostasis_backtrack(m,before_step,fit_scores,initial_fit,
                                                               previous_fit,current_before,ceiling=ceiling)
                        trial={**trial,"strength":candidate_strength}
                        trials.append(trial)
                        chosen=survive_select_strength(trials)
                        if chosen is trial:
                            best=trial
                            best_weights={k:v.detach().clone() for k,v in m.named_parameters()}
                            obs["adamw_displacement"]=projected
                        if best is None:
                            obs["adamw_displacement"]=projected
                    with torch.no_grad():
                        for k,v in m.named_parameters():
                            v.copy_(best_weights[k] if best is not None else before_step[k])
                    old_strength=strength
                    # On total rejection, explore a stronger feasible neighborhood
                    # on the next row; ARCUS separately shrinks the displacement.
                    strength=best["strength"] if best is not None else min(4.,strength*2.)
                    decision=best if best is not None else {"accepted":False,"scale":0.,"trials":trials[0]["trials"]}
                    obs["meta_strength"]={"before":old_strength,"next":strength,"variants":trials,
                                          "selected":best["strength"] if best is not None else None}
                else:
                    if r5:
                        survive_importance_displacement(m,before_step,anchor_weights,importance)
                    if r3:
                        obs["adamw_displacement"]=survive_guard_displacement(m,before_step,group_refs if r4 else class_refs,gradient)
                    if r4:
                        decision=survive_homeostasis_backtrack(m,before_step,fit_scores,initial_fit,previous_fit,current_before,
                                                               ceiling=ceiling if r5 else 1.)
                if r4:
                    if r5:
                        next_ceiling=survive_arcus_ceiling(ceiling,decision["accepted"],decision["scale"])
                        obs["arcus"]={"ceiling":ceiling,"next_ceiling":next_ceiling}
                        ceiling=next_ceiling
                    obs["homeostasis"]={**decision,"before_fit":previous_fit,"current_before":current_before,
                                         "memory_roots":[r["root"] for r in refs],
                                         "proposal_ordinal":i}
                    if not decision["accepted"]:
                        opt.load_state_dict(pre_opt)
                        opt.zero_grad(set_to_none=True)
                        random.setstate(pre_rng[0]);torch.set_rng_state(pre_rng[1]);g.set_state(pre_rng[2])
                        need(all(torch.equal(v,before_step[k]) for k,v in m.named_parameters()),
                             "SURVIVE_R4_ROLLBACK")
                    else:
                        trace.append({"step":len(trace)+1,"batch_sha256":lane.digest(row),"loss_hex":float(val).hex()})
                    m.train()
                else:
                    trace.append({"step":i,"batch_sha256":lane.digest(row),"loss_hex":float(val).hex()})
                observations.append({"step":i,"memory_sha256":lane.digest(refs),**obs})
            cpu=max(1,time.process_time_ns()-started)
            final=tensors(m)
            accepted=len(trace)
            need((final!=rec["tensor"] if accepted else final==rec["tensor"])
                 and all(int(v["step"].item())==g1.STEPS+accepted for v in opt.state.values())
                 and (r4 or accepted==g1.STEPS),"SURVIVE_R2_NEW_UPDATES")
            final_fit=[v["nll"] for v in evaluate(m,p["train"])["per_group"]] if r4 else None
            if r4:
                need(all(y<=x for x,y in zip(initial_fit,final_fit,strict=True)),"SURVIVE_R4_FIT_FINAL")
            retention=survive_retention(old,evaluate(m,p["held"]),g1.RISK)
            score=evaluate(m,q["held"])
            protected_after=protect(m)
            protection=all(protected_after[k]<=protected_before[k]*(1+g1.RISK) for k in protected_before)
            continuity=work/(a+"-adaptive")
            if accepted:
                receipt=c.save(continuity,child_ident,m,opt,g,trace)
            else:
                receipt={"manifest_sha256":rec["manifest"]}
                continuity=directory
            restored=copy.deepcopy(bases[a])
            ropt=torch.optim.AdamW(restored.parameters(),lr=g1.LR,weight_decay=.01)
            c.restore(continuity,child_ident if accepted else ident,receipt["manifest_sha256"],restored,ropt,torch.Generator())
            need(tensors(restored)==final
                 and survive_retention(old,evaluate(restored,p["held"]),g1.RISK)==retention
                 and evaluate(restored,q["held"])==score,"SURVIVE_R2_RESTORE")
            packed=gzip.compress((continuity/"latest.json").read_bytes(),compresslevel=6,mtime=0)
            archive=a+"-"+arm+".continuity.json.gz"
            (stage/archive).write_bytes(packed)
            capsule=None
            if r5:
                identity={"agent":a,"source_g1":parent_result["sha256"],"source_g2":frozen["sha256"],
                          "parent_tensor":rec["tensor"],"parent_manifest":rec["manifest"],
                          "child_tensor":final,"child_manifest":receipt["manifest_sha256"],
                          "child_archive_sha256":hashlib.sha256(packed).hexdigest(),"plan":protocol["sha256"],
                          "fit_sha256":lane.digest(p["train"]),"config":m.config.to_dict(),
                          "policy_code":protocol["source_code"],"runtime_profile":selected}
                state={"arcus_next_ceiling":ceiling,"initial_fit":initial_fit,"final_fit":final_fit,
                       "memory_roots":[r["root"] for r in p["train"]],
                       "method_history":[{"arcus":o["arcus"],"homeostasis":o["homeostasis"]} for o in observations],
                       "accepted_updates":accepted,"optimizer_steps":g1.STEPS+accepted,
                       "training_cursor":len(observations),"risk":g1.RISK,"fit_only":True,"independent_exam":False}
                if r6:
                    identity["source_protection_manifest"]=prior_r5["agents"][a]["protection_capsule"]["manifest"]
                    if r6b:
                        state["layer_strength_next"]=layer_state
                        state["layer_strength_history"]=[o["layer_meta"] for o in observations]
                        state["validation_initial"]=validation_initial
                        state["validation_final"]=[v["nll"] for v in evaluate(m,validation_rows)["per_group"]]
                        state["validation_sha256"]=lane.digest(validation_rows)
                        identity["source_r6a"]=prior_r6["sha256"]
                        if fixed_control:identity["source_r6b"]=prior_r6b["sha256"]
                    else:
                        state["meta_strength_next"]=strength
                        state["meta_strength_history"]=[o["meta_strength"] for o in observations]
                capsule=survive_save_protection(stage/(a+"-protection"),identity,importance_maps,
                                                 anchor_weights,importance,state,origin="INHERITED_R5_MAPS_FIXED_R6B_CONTROL" if fixed_control else "INHERITED_R5_MAPS_R6B_LAYER_ADAPTATION" if r6b else "INHERITED_R5_MAPS_R6_ADAPTATION" if r6 else "ORIGINAL_R5_RUNTIME")
            outcomes[a]={"gradient_updates":accepted,"memory_gradient_evaluations":proposals*(8 if r4 else 2 if r3 else 1),
                         **({"r5_control_held":prior_r5["agents"][a]["current_held"],
                             "r5_control_retention":prior_r5["agents"][a]["retention"],
                             "gain_vs_r5":prior_r5["agents"][a]["current_held"]["mean"]-score["mean"],
                             "source_protection_manifest":prior_r5["agents"][a]["protection_capsule"]["manifest"],
                             "importance_reload_cpu_ns":setup_cpu,
                             **({"layer_strength_next":layer_state,"validation_initial":validation_initial,
                                 "validation_final":state["validation_final"],"validation_sha256":lane.digest(validation_rows),
                                 "r6a_control_held":prior_r6["agents"][a]["current_held"],
                                 "r6a_control_retention":prior_r6["agents"][a]["retention"]} if r6b else {"meta_strength_next":strength}),
                             "strength_trials":proposals if r6b else sum(len(o["meta_strength"]["variants"]) for o in observations),
                             "no_importance_recompute":True} if r6 else {}),
                         **({"protection_capsule":capsule,"importance_summary":importance_summary,"mas_gradient_evaluations":0 if r6 else 8,
                             "r4_control_held":prior_r4["agents"][a]["current_held"],
                             "r4_control_retention":prior_r4["agents"][a]["retention"],
                             "gain_vs_r4":prior_r4["agents"][a]["current_held"]["mean"]-score["mean"],
                             "importance_weighted_drift":sum(float((importance[k]*(v.detach().double()-anchor_weights[k].double()).square()).sum())
                                                             for k,v in m.named_parameters())} if r5 else {}),
                         **({"proposed_optimizer_steps":proposals,"rejected_steps":proposals-accepted,
                             "initial_fit":initial_fit,"final_fit":final_fit,"all_fit_nonincrease":True,
                             "r3_control_retention":prior_r3["agents"][a]["retention"],
                             "r3_control_held":prior_r3["agents"][a]["current_held"],
                             "gain_vs_r3":prior_r3["agents"][a]["current_held"]["mean"]-score["mean"],
                             "archive_origin":"ACCEPTED_CHILD" if accepted else "EXACT_PARENT_NO_ACCEPTED_STEP"} if r4 else {}),
                         **({"r2_control_retention":r2["agents"][a]["retention"],
                             "r2_control_held":r2["agents"][a]["current_held"],
                             "gain_vs_r2":r2["agents"][a]["current_held"]["mean"]-score["mean"],
                             "ego_independent_exam":False,
                             "corrected_layer_steps":sum(v["corrected"] for o in observations for v in o["adamw_displacement"].values()),
                             "zero_fallback_layer_steps":sum(v["zero_fallback"] for o in observations for v in o["adamw_displacement"].values())} if r3 else {}),
                         "tensor":final,"archive":archive,"archive_sha256":hashlib.sha256(packed).hexdigest(),
                         "manifest_sha256":receipt["manifest_sha256"],"archive_replay":True,
                         "optimizer_steps":g1.STEPS+accepted,"parent_tensor":rec["tensor"],
                         "retention":retention,"control_retention":ctrl["survive_retention"],
                         "current_held":score,"parent_held":baseline,"control_held":ctrl["held"],
                         "gain_vs_parent":baseline["mean"]-score["mean"],
                         "gain_vs_frozen_own":ctrl["held"]["mean"]-score["mean"],
                         "protected_before":protected_before,"protected_after":protected_after,
                         "protected_no_harm":protection,"training_cpu_ns":cpu,
                         "control_training_cpu_ns":ctrl["learning_efficiency"]["training_process_cpu_ns"],
                         "conflict_steps":sum(v["atlas_projection"]["conflict"] for v in observations),
                         "observations":observations,
                         "local_dual_pass":bool(accepted>0 and retention["passed"] and protection
                                                and score["mean"]<baseline["mean"]
                                                and score["mean"]<=(prior_r4["agents"][a]["current_held"]["mean"] if r5 else ctrl["held"]["mean"])
                                                and (not r6 or score["mean"]<=prior_r5["agents"][a]["current_held"]["mean"])
                                                and (not r6b or score["mean"]<=prior_r6["agents"][a]["current_held"]["mean"])),
                         "eligible_for_production":False}
        if r5:
            need(sum(x.stat().st_size for x in stage.rglob("*") if x.is_file())<=48*1024*1024,
                 "SURVIVE_CAPSULE_TOTAL_BOUND")
        if legacy_r5 is not None:
            need(t.filehash(t.PARENT)==champion and len(outcomes)==2,"SURVIVE_CAPSULE_CUSTODY")
            result=g1.save_json(stage/"result.json",{
                "schema":"janus.survive.protection.custody.r6.result",
                "source_r5":legacy_r5["sha256"],"source_g2":frozen["sha256"],
                "run":os.environ["GITHUB_RUN_ID"],"parent_replay_receipt":audit["sha256"],
                "agents":outcomes,"gradient_updates_new":0,"independent_exam":False,
                "authority":False,"production_promotion":False,"gs_delta":0,
                "scope":"RECONSTRUCTED_MAPS__NOT_ORIGINAL_BYTE_PROOF__NO_GENERATIONAL_EXAM"})
            stage.rename(dest)
            print("SURVIVE_R6 PROTECTION_CUSTODY",result["sha256"],flush=True)
            return
        need(t.filehash(t.PARENT)==champion and len(outcomes)==2
             and sum((stage/v["archive"]).stat().st_size for v in outcomes.values())<=12*1024*1024,
             "SURVIVE_R2_CUSTODY_BOUND")
        result=g1.save_json(stage/"result.json",{
            "schema":f"janus.survive.adaptive.plasticity.{version}.result",
            **({"source_r2":r2["sha256"],"ego_independent_exam":False,
                "optimizer_policy":"MOMENTS_RETAINED_FROM_PCGRAD__PARAMETER_DISPLACEMENT_CORRECTED"} if r3 else {}),
            "source_g2":frozen["sha256"],"source_g1":parent_result["sha256"],
            "plan":protocol["sha256"],"run":os.environ["GITHUB_RUN_ID"],
            **({"source_r3":prior_r3["sha256"],"proposed_optimizer_steps":2*proposals,
                "rejected_steps":sum(v["rejected_steps"] for v in outcomes.values()),
                "homeostasis_fit_only":True,"optimizer_policy":"ACCEPTED_PCGRAD_MOMENTS__REJECTED_FULL_ROLLBACK"} if r4 else {}),
            **({"source_r4":prior_r4["sha256"],"mas_gradient_evaluations":0 if r6 else 16,
                "generalization_scope":"HISTORICAL_PROBES_REUSED__NOT_INDEPENDENT"} if r5 else {}),
            **({"source_r5":prior_r5["sha256"],"method_inheritance":True,
                "scope_r6":"MATCHED_G1_PARENT_METHOD_REUSE__NO_INDEPENDENT_GENERATIONAL_EXAM",
                "strength_trials":sum(v["strength_trials"] for v in outcomes.values())} if r6 else {}),
            **({"source_r6a":prior_r6["sha256"],"validation_sha256":lane.digest(validation_rows),
                "optimization_fit_sha256":lane.digest(fit_rows),"comparison_scope":"HISTORICAL_DIFFERENT_FIT_BUDGET",
                "fit_line_search_evaluations":sum(len(o["homeostasis"]["trials"]) for v in outcomes.values() for o in v["observations"])} if r6b else {}),
            **({"source_r6b":prior_r6b["sha256"],"matched_control":True,
                "comparison_scope":"MATCHED_HISTORICAL_DIAGNOSTIC__NOT_INDEPENDENT",
                "matched_comparison":{a:{
                    "adaptive_held_nll":prior_r6b["agents"][a]["current_held"]["mean"],
                    "fixed_held_nll":v["current_held"]["mean"],
                    "adaptive_gain_vs_fixed":v["current_held"]["mean"]-prior_r6b["agents"][a]["current_held"]["mean"],
                    "adaptive_retention_pass":prior_r6b["agents"][a]["retention"]["passed"],
                    "fixed_retention_pass":v["retention"]["passed"],
                    "adaptive_updates":prior_r6b["agents"][a]["gradient_updates"],
                    "fixed_updates":v["gradient_updates"],
                    "adaptive_cpu_ns":prior_r6b["agents"][a]["training_cpu_ns"],
                    "fixed_cpu_ns":v["training_cpu_ns"],
                    "adaptive_runtime_profile":prior_r6b["runtime_profile"],
                    "fixed_runtime_profile":selected,
                    "cpu_comparison_scope":"DIFFERENT_RUNNERS_POSSIBLE__DESCRIPTIVE_ONLY"}
                    for a,v in outcomes.items()}} if fixed_control else {}),
            "agents":outcomes,"gradient_updates_new":sum(v["gradient_updates"] for v in outcomes.values()),
            "memory_gradient_evaluations":16*proposals if r4 else 32 if r3 else 16,
            "parent_replay_receipt":audit["sha256"],"runtime_profile":selected,
            "protected_corpus_matches_original":docs==q["documents"],
            "protected_corpus_sha256":lane.digest(docs),
            "scope":"HISTORICAL_MATCHED_INTERVENTION__NO_INDEPENDENT_FUTURE_EXAM",
            "authority":False,"production_promotion":False,"independent_exam":False,"gs_delta":0})
        stage.rename(dest)
        print("SURVIVE_"+version.upper(),result["sha256"],{a:v["local_dual_pass"] for a,v in outcomes.items()},flush=True)


# Explicit closed registry: future SURVIVE stages extend this table, not
# the scheduler or authority membrane. No arbitrary path or callable input.
KEY_RUNTIME_STAGES=(
    ("r2","SURVIVE_ADAPTIVE_PLASTICITY_R2",{}),
    ("r3","SURVIVE_ADAMW_LAYER_R3",{"r3":True}),
    ("r4","SURVIVE_HOMEOSTASIS_R4",{"r3":True,"r4":True}),
    ("r5","SURVIVE_GENERALIZATION_R5",{"r3":True,"r4":True,"r5":True}),
    ("r6","SURVIVE_ADAPTIVE_META_R6",{"r3":True,"r4":True,"r5":True,"r6":True}),
    ("r6b","SURVIVE_SELECTIVE_META_R6B",{"r3":True,"r4":True,"r5":True,"r6":True,"r6b":True}),
    ("r6b_control","SURVIVE_FIXED_META_CONTROL_R6B",
     {"r3":True,"r4":True,"r5":True,"r6":True,"r6b":True,"fixed_control":True}),
)
KEY_RUNTIME_RETRY_LIMIT=3


def key_runtime_retry_selection(*, published, allow_current_claim=False):
    """One eligible stage per cycle; identical selection at conductor and worker."""
    import re
    job="survive-key-runtime-retry" if published else "conduct"
    run_id=os.environ.get("GITHUB_RUN_ID","")
    need(os.environ.get("GITHUB_ACTIONS")=="true"
         and os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge"
         and os.environ.get("GITHUB_REF")=="refs/heads/main"
         and os.environ.get("GITHUB_RUN_ATTEMPT")=="1"
         and os.environ.get("GITHUB_JOB")==job
         and re.fullmatch(r"[0-9]{5,}",run_id),"SURVIVE_KEY_RETRY_SCOPE")
    def read(path):
        need(path.is_file() and not path.is_symlink()
             and 0<path.stat().st_size<=1_000_000,"SURVIVE_KEY_RETRY_RECEIPT_BOUND")
        obj=lane.published(path) if published else json.loads(path.read_bytes())
        lane.verify(obj)
        return obj
    if not (ROOT/"result.json").is_file():
        return None
    frozen=read(ROOT/"result.json");digest=frozen["sha256"]
    need(re.fullmatch(r"[0-9a-f]{64}",digest),"SURVIVE_KEY_RETRY_DIGEST")
    root=lane.STATE/"SURVIVE_PARENT_REPLAY_R1"/digest
    for version,directory,flags in KEY_RUNTIME_STAGES:
        result=lane.STATE/directory/digest/"result.json"
        if result.exists():
            continue
        # Only the earliest unfinished stage may be retried.
        source=root/(version+"-"+run_id+"-1.json")
        if not source.is_file():
            return None
        hold=read(source)
        need(hold["source_g2"]==digest and hold["run"]==run_id
             and hold["gradient_updates_new"]==0 and hold["exact_optimizer_rng_and_weights"] is True
             and hold["authority"] is False and hold["production_promotion"] is False,
             "SURVIVE_KEY_RETRY_HOLD_BIND")
        if hold["status"]!="HOLD_NO_EXACT_RUNTIME":
            return None
        prefix=version+"-"
        claims=list(root.glob(prefix+"*-1-key-claim.json"))
        audits=list(root.glob(prefix+"*-1-key-retry.json"))
        # Deduplicate the claim and replay audit for a single allocation.
        attempts={x.name.removesuffix("-key-claim.json").removesuffix("-key-retry.json")
                  for x in claims+audits
                  if re.fullmatch(re.escape(prefix)+r"[0-9]+-1-key-(claim|retry)\.json",x.name)}
        token=prefix+run_id+"-1"
        claim=root/(token+"-key-claim.json")
        if token in attempts:
            if not (allow_current_claim and published and claim.is_file()
                    and not (root/(token+"-key-retry.json")).exists()):
                return None
            # Claim exists only in the current worker's working tree.
            obj=json.loads(claim.read_bytes());lane.verify(obj)
            need(obj["source_hold"]==hold["sha256"] and obj["source_g2"]==digest
                 and obj["run"]==run_id and obj["stage"]==version
                 and obj["authority"] is False,"SURVIVE_KEY_RETRY_CLAIM_BIND")
        elif len(attempts)>=KEY_RUNTIME_RETRY_LIMIT:
            print("SURVIVE_KEY_RETRY_BUDGET_EXHAUSTED",version,flush=True)
            return None
        parent=read(g1.ROOT/"result.json")
        need(frozen["parent_result"]==parent["sha256"],"SURVIVE_KEY_RETRY_PARENT")
        return parent,frozen,version,flags,claim,hold
    return None


def key_runtime_retry_admission():
    return key_runtime_retry_selection(published=True)


def key_runtime_retry_claim():
    admission=key_runtime_retry_admission()
    if admission is None:
        return False
    _,frozen,version,_,claim,hold=admission
    need(not claim.exists(),"SURVIVE_KEY_RETRY_DUPLICATE_CLAIM")
    g1.save_json(claim,{"schema":"janus.survive.key.runtime.claim.r1",
        "source_g2":frozen["sha256"],"source_hold":hold["sha256"],"stage":version,
        "run":os.environ["GITHUB_RUN_ID"],"status":"ONE_HOSTED_ALLOCATION_CLAIMED",
        "gradient_updates_new":0,"authority":False,"production_promotion":False})
    print("SURVIVE_KEY_RETRY_CLAIM",version,flush=True)
    return True


def key_runtime_retry():
    admission=key_runtime_retry_selection(published=True,allow_current_claim=True)
    if admission is None:
        print("SURVIVE_KEY_RETRY_NO_ADMISSION",flush=True)
        return
    parent,frozen,version,flags,claim,_=admission
    need(claim.is_file(),"SURVIVE_KEY_RETRY_NO_CLAIM")
    print("SURVIVE_KEY_RETRY_STAGE",version,flush=True)
    survive_adaptive_research(parent,frozen,**flags)


def run(result):
    if (ROOT / "result.json").is_file():
        prior = lane.published(ROOT / "result.json")
        lane.verify(prior)
        need(prior["parent_result"] == result["sha256"], "G2_PARENT_BIND")
        print("HEREDITARY_G2 FROZEN", prior["sha256"], flush=True)
        # The bounded runtime search must not alter downstream organs.
        import torch
        saved_profile=(torch.get_num_threads(),torch.backends.mkldnn.enabled,
                       torch.backends.mha.get_fastpath_enabled(),
                       torch.are_deterministic_algorithms_enabled(),
                       torch.is_deterministic_algorithms_warn_only_enabled())
        try:
            survive_adaptive_research(result,prior)
            survive_adaptive_research(result,prior,r3=True)
            survive_adaptive_research(result,prior,r3=True,r4=True)
            survive_adaptive_research(result,prior,r3=True,r4=True,r5=True)
            survive_adaptive_research(result,prior,r3=True,r4=True,r5=True,r6=True)
            survive_adaptive_research(result,prior,r3=True,r4=True,r5=True,r6=True,r6b=True)
            survive_adaptive_research(result,prior,r3=True,r4=True,r5=True,r6=True,r6b=True,fixed_control=True)
            try:
                from tools.conductor_survive_r6c_r1 import run as survive_r6c
                survive_r6c(result,prior)
            except (ValueError,OSError,RuntimeError,KeyError,TypeError,subprocess.SubprocessError) as exc:
                print("SURVIVE_R6C HOLD",type(exc).__name__,str(exc)[:160],flush=True)
        finally:
            torch.set_num_threads(saved_profile[0])
            torch.backends.mkldnn.enabled=saved_profile[1]
            torch.backends.mha.set_fastpath_enabled(saved_profile[2])
            torch.use_deterministic_algorithms(saved_profile[3],warn_only=saved_profile[4])
        return
    need(not ROOT.exists(), "G2_PARTIAL_ARCHIVE")
    plan = lane.published(g1.ROOT / "plan.json")
    lane.verify(plan)
    lane.verify(result)
    need(result["schema"] == "janus.hereditary.civilization.r1.result"
         and result["plan"] == plan["sha256"]
         and result["run"] != os.environ["GITHUB_RUN_ID"]
         and result["production_promotion"] is False
         and result["independent_exam"] is False
         and plan["steps_per_arm"] == g1.STEPS and plan["lr"] == g1.LR
         and plan["risk_veto"] == g1.RISK
         and len(plan["agents"]) == 2 and set(plan["agents"]) == set(result["agents"]),
         "G2_G1_BIND")
    # An older manual cohort may lack the formation evidence. Do not fabricate it.
    if not isinstance(result.get("relationship_feedback"), list):
        print("HEREDITARY_G2 HOLD_NO_DIRECTIONAL_HISTORY", flush=True)
        return
    pair = tuple(plan["agents"])
    edges = {v["recipient"]:v for v in result["relationship_feedback"]}
    need(set(edges) == set(pair) and len(result["relationship_feedback"]) == 2
         and result["formation"] == plan["formation"], "G2_EDGES")
    from tools import conductor_live_experience_train_r1 as t
    from tools.conductor_organism_observation import gh_read
    publication = t.git("log", "--diff-filter=A", "--format=%H", "HEAD", "--",
                        g1.ROOT / "result.json").decode().splitlines()
    need(len(publication) == 1, "G2_PUBLICATION")
    commit = publication[0]
    meta = gh_read(f"repos/Hawkar-usls/Janus-Demiurge/commits/{commit}")
    need(isinstance(meta,dict) and meta.get("sha")==commit, "G2_PUBLICATION_API")
    cutoff = t.utc(meta["commit"]["committer"]["date"])
    forecast_observe(result,t,gh_read)
    # Owner-requested exact historical cohort recovery, never an admission.
    # Bounded read-only research lanes do not replace the current G2 models.
    try:
        from tools.atlas_nimb_population_67_r9 import run as population_67
        population_67(result,plan)
    except (ValueError,OSError,RuntimeError,KeyError,TypeError,subprocess.SubprocessError) as exc:
        print("ATLAS_POPULATION_67 HOLD",type(exc).__name__,str(exc)[:160],flush=True)
    try:
        from tools.atlas_repair_method_r9 import run as repair_method
        repair_method(result)
    except (ValueError,OSError,RuntimeError,KeyError,TypeError,subprocess.SubprocessError) as exc:
        print("ATLAS_REPAIR_METHOD HOLD",type(exc).__name__,str(exc)[:160],flush=True)
    # Shadow coalition ranking uses the existing sealed G3/G4 evidence.
    # It does not form or authorize teams in production.
    try:
        from tools.atlas_coalition_set_r9 import run as coalition_set
        coalition_set(result)
    except (ValueError,OSError,RuntimeError,subprocess.SubprocessError) as exc:
        print("ATLAS_COALITION_SET HOLD",type(exc).__name__,str(exc)[:160],flush=True)
    # Optional bounded research lane; failure is recorded, never a successful
    # training event and never an override of the G2 admission gate.
    try:
        from tools.atlas_graf_ttt_r9 import run as graf_ttt
        graf_ttt(result,cutoff,t)
    except (ValueError,OSError,RuntimeError,subprocess.SubprocessError) as exc:
        print("ATLAS_TTT HOLD",type(exc).__name__,str(exc)[:160],flush=True)
    for name in ("result.json","plan.json"):
        path = g1.ROOT / name
        need(t.git("rev-parse",f"{commit}:{path}")==t.git("rev-parse",f"HEAD:{path}"),
             "G2_FROZEN_PARENT")
    recovery, feedback = g1.published_recovery()
    need(recovery is not None and recovery["sha256"] == plan["recovery"]
         and feedback["sha256"] == plan["g4_feedback"], "G2_RECOVERY")
    # The successor uses only events created after durable G1 publication.
    previous_rows = plan["train"] + plan["held"]
    excluded = {r["root"] for r in previous_rows}
    features = {r["feature_sha256"] for r in previous_rows}
    inherited_context = min(recovery["agents"][a]["configuration"]["context_length"] for a in pair)
    elastic=plan.get("elastic_context")
    context=inherited_context if elastic is None else elastic["chosen"]
    need(type(context) is int and inherited_context<=context<=t.BOOTSTRAP_CAP,
         "G2_CONTEXT_BOUND")
    if elastic is not None:
        need(elastic["inherited"]==inherited_context and elastic["authority"] is False
             and set(elastic["agents"])==set(plan["candidate_pool"]), "G2_CONTEXT_BIND")
    encoding=plan.get("feature_encoding",g1.VERBOSE_ENCODING)
    data = g1.source_rows(context, t, excluded=excluded, excluded_features=features, after=cutoff,
                          encoding=encoding)
    # Custody is independently testable even when no new cohort exists.
    # A successful preflight is NOT a G2 training result.
    preflight_path=lane.STATE/"HEREDITARY_CIVILIZATION_G2_CUSTODY_R1"/(result["sha256"]+".json")
    if preflight_path.is_file():
        previous=lane.published(preflight_path)
        lane.verify(previous)
        need(previous["schema"]=="janus.hereditary.civilization.g2.custody.r1"
             and previous["parent_result"]==result["sha256"]
             and previous["parent_plan"]==plan["sha256"]
             and previous["parent_publication"]==commit
             and previous["gradient_updates_new"]==0
             and previous["authority"] is False
             and set(previous["agents"])==set(pair),"G2_CUSTODY_BIND")
        for a in pair:
            record=previous["agents"][a]
            original=result["agents"][a]["arms"][record["arm"]]
            archive=g1.ROOT/original["archive"]
            need(record["tensor"]==original["tensor"]
                 and record["archive_sha256"]==original["archive_sha256"]
                 and record["optimizer_steps"]==g1.STEPS
                 and record["optimizer_exact"] is True and record["rng_exact"] is True
                 and not archive.is_symlink() and 0<archive.stat().st_size<=g1.CAP
                 and hashlib.sha256(archive.read_bytes()).hexdigest()==record["archive_sha256"],
                 "G2_CUSTODY_REPLAY")
        if (data is None and forecast_paths(result)[0].is_file()
                and (COLLAPSE_ROOT/(result["sha256"]+".json")).is_file()):
            print("HEREDITARY_G2 CUSTODY_VERIFIED_PREVIOUS",previous["sha256"],flush=True)
            print("HEREDITARY_G2 HOLD_FRESH_POST_PUBLICATION_COHORT",commit,flush=True)
            return
    import torch
    import torch.nn.functional as F
    from janus_model import train_registry as n
    from janus_model.extensions import native_continuity as c
    from tools.demiurge_agent_r53 import tensors
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    ROOT.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="janus-g2-", dir=ROOT.parent) as tmp:
        work = Path(tmp)
        base_models = g1.historical_models(recovery, work, n)
        if elastic is not None:
            probe=torch.tensor([plan["train"][0]["feature"][:inherited_context]],dtype=torch.long)
            for a in pair:
                m=base_models[a]
                need(tensors(m)==elastic["agents"][a]["historical_tensor"], "G2_ORIGINAL_TENSOR")
                m,migration=t.elastic_parent(m,probe,context)
                need(tensors(m)==plan["parent_tensors"][a]
                     and tensors(m)==elastic["agents"][a]["candidate_tensor"], "G2_MIGRATED_PARENT")
                base_models[a]=m
        champion = t.filehash(t.PARENT)
        parents = {}
        custody = {}
        for a in pair:
            donor = next(b for b in pair if b!=a)
            row = result["agents"][a]
            edge = edges[a]
            need(edge["donor"] == donor and edge["recipient_parent"] == plan["parent_tensors"][a]
                 and edge["donor_parent"] == plan["parent_tensors"][donor]
                 and edge["observed_held_gain_vs_own"] == row["gain_vs_own"]
                 and edge["eligible_for_future_review"] is row["eligible_for_future_review"]
                 and set(row["arms"]) == set(g1.ARMS), "G2_EDGE_BIND")
            own_row, peer = (row["arms"][arm] for arm in g1.ARMS)
            need(math.isclose(own_row["held"]["mean"]-peer["held"]["mean"],row["gain_vs_own"],abs_tol=1e-12),
                 "G2_GAIN")
            # Preserve rejected peer states; choose only locally protected research
            # descendants. Neither is granted production authority.
            selected = "SELECTIVE_PEER" if row["eligible_for_future_review"] is True else "OWN"
            r = row["arms"][selected]
            if r["protected_no_harm"] is not True:
                print("HEREDITARY_G2 HOLD_PARENT_RETENTION",a,flush=True)
                return
            name = a+"-"+selected+".continuity.json.gz"
            path = g1.ROOT/name
            need(r["archive"]==name and r["restore_verified"] is True
                 and r["optimizer_steps"]==g1.STEPS and r["gradient_updates"]==g1.STEPS
                 and not path.is_symlink() and 0<path.stat().st_size<=g1.CAP
                 and t.git("rev-parse",f"{commit}:{path}")==t.git("rev-parse",f"HEAD:{path}"),
                 "G2_ARCHIVE_BIND")
            packed = path.read_bytes()
            need(hashlib.sha256(packed).hexdigest()==r["archive_sha256"],"G2_ARCHIVE_HASH")
            with gzip.open(path,"rb") as stream:
                raw=stream.read(c.MAX_FILE+1)
            need(0<len(raw)<=c.MAX_FILE,"G2_ARCHIVE_LIMIT")
            directory = work / (a+"-parent")
            directory.mkdir()
            (directory/"latest.json").write_bytes(raw)
            ident=json.loads(raw)["manifest"]["identity"]
            need(ident["parent"]==plan["parent_checkpoints"][a]
                 and ident["agent"]==a and ident["arm"]==selected and ident["plan"]==plan["sha256"]
                 and ident["steps"]==g1.STEPS and ident["optimizer_step_offset"]==0
                 and ident["lr"]==g1.LR and ident["config"]==base_models[a].config.to_dict(),
                 "G2_MANIFEST_BIND")
            model=copy.deepcopy(base_models[a])
            opt=torch.optim.AdamW(model.parameters(),lr=g1.LR,weight_decay=.01)
            g=torch.Generator()
            c.restore(directory,ident,r["manifest_sha256"],model,opt,g)
            need(tensors(model)==r["tensor"] and all(int(v["step"].item())==g1.STEPS for v in opt.state.values()),
                 "G2_RESTORED_TENSOR")
            # Check exact optimizer moments and all restored RNG states
            # against the sealed source, not merely the step counter.
            saved,_=c.read(directory,ident,r["manifest_sha256"])
            actual=opt.state_dict()
            expected=saved["optimizer"]
            need(actual["param_groups"]==expected["param_groups"]
                 and set(actual["state"])==set(expected["state"])
                 and all(set(actual["state"][i])==set(v)
                         and all(torch.equal(actual["state"][i][k],value) for k,value in v.items())
                         for i,v in expected["state"].items()),"G2_OPTIMIZER_EXACT")
            need(torch.equal(torch.get_rng_state(),saved["torch_rng"])
                 and torch.equal(g.get_state(),saved["batch_rng"])
                 and random.getstate()==saved["python_rng"],"G2_RNG_EXACT")
            custody[a]={"arm":selected,"tensor":tensors(model),
                        "archive_sha256":r["archive_sha256"],
                        "manifest":r["manifest_sha256"],
                        "optimizer_steps":g1.STEPS,"optimizer_exact":True,
                        "optimizer_parameter_states":len(actual["state"]),
                        "rng_exact":True,"context":context}
            # G1 observed only zero and 0.1 doses. Do not extrapolate to an
            # untested higher dose. Learn an admissible class mask from the
            # actual prior paired held losses, keeping the global veto.
            class_gain={}
            history_mask={}
            for k in g1.LABELS:
                lo=own_row["held"]["classes"][k]
                lp=peer["held"]["classes"][k]
                need(all(type(v) in (int,float) and math.isfinite(v) and v>=0
                         for v in (lo,lp)), "G2_CLASS_EVIDENCE")
                class_gain[k]=lo-lp
                history_mask[k]=bool(row["eligible_for_future_review"] is True
                                     and class_gain[k]>0)
            parents[a]={"model":model.eval(),"directory":directory,"identity":ident,
                        "manifest":r["manifest_sha256"],"tensor":r["tensor"],"arm":selected,
                        "archive_sha256":r["archive_sha256"],
                        "history_class_gain":class_gain,"history_mask":history_mask,
                        "history_source":result["sha256"]}
        need(t.filehash(t.PARENT)==champion,"G2_CUSTODY_CHAMPION_MUTATION")
        if not preflight_path.is_file():
            preflight_path.parent.mkdir(parents=True,exist_ok=True)
            receipt=g1.save_json(preflight_path,{
                "schema":"janus.hereditary.civilization.g2.custody.r1",
                "status":"EXACT_G1_STATE_RESTORED__NO_GRADIENTS",
                "run":os.environ["GITHUB_RUN_ID"],"parent_result":result["sha256"],
                "parent_plan":plan["sha256"],"parent_publication":commit,
                "agents":custody,"champion_sha256":champion,
                "gradient_updates_new":0,"authority":False,
                "production_promotion":False,"independent_exam":False,"gs_delta":0})
        else:
            receipt=lane.published(preflight_path)
            lane.verify(receipt)
            need(receipt["agents"]==custody,"G2_CUSTODY_RESTORE_MISMATCH")
        print("HEREDITARY_G2 CUSTODY_PASS",receipt["sha256"],flush=True)
        forecast_prepare(result,parents,receipt,encoding,context,t,torch)
        # Observe individuality even when the successor has no admissible
        # fresh cohort. Retain the same probe set for every subsequent arm.
        probe_rows=plan["held"]
        need(len({r["root"] for r in probe_rows})==len(probe_rows)
             and all(len(r["feature"])<=context for r in probe_rows),"COLLAPSE_PROBE_BIND")
        collapse_parent_profiles={a:collapse_probe(v["model"],probe_rows,torch) for a,v in parents.items()}
        collapse_parent=collapse_summary(collapse_parent_profiles,probe_rows,torch)
        collapse_path=COLLAPSE_ROOT/(result["sha256"]+".json")
        if not collapse_path.is_file():
            collapse_path.parent.mkdir(parents=True,exist_ok=True)
            g1.save_json(collapse_path,{"schema":"janus.atlas.r9.collapse.baseline.v1",
                "parent_result":result["sha256"],"parent_plan":plan["sha256"],
                "custody":receipt["sha256"],"run":os.environ["GITHUB_RUN_ID"],
                "parent_tensors":{a:v["tensor"] for a,v in parents.items()},
                "diagnostic":collapse_parent,"gradient_updates_new":0,
                "authority":False,"production_promotion":False,"independent_exam":False,"gs_delta":0})
        else:
            previous_collapse=lane.published(collapse_path);lane.verify(previous_collapse)
            need(previous_collapse["parent_result"]==result["sha256"]
                 and previous_collapse["parent_plan"]==plan["sha256"]
                 and previous_collapse["custody"]==receipt["sha256"]
                 and previous_collapse["parent_tensors"]=={a:v["tensor"] for a,v in parents.items()}
                 and previous_collapse["diagnostic"]["probe_sha256"]==collapse_parent["probe_sha256"],
                 "COLLAPSE_BASELINE_BIND")
        print("ATLAS_COLLAPSE BASELINE",collapse_parent["mean_js_nats"],flush=True)
        if data is None:
            print("HEREDITARY_G2 HOLD_FRESH_POST_PUBLICATION_COHORT",commit,flush=True)
            return
        queue, train, held = data
        own, docs = t.own_streams(work)
        anchor = n.tokens(n.DEFAULT_ANCHOR)
        def input_for(row):
            return torch.tensor([row["feature"]],dtype=torch.long),torch.tensor([int(row["target"]=="failure")])
        def logits(m,x):
            z,_=m(x)
            return z[:,-1,[t.LABEL["success"],t.LABEL["failure"]]]
        @torch.no_grad()
        def evaluate(m,rows):
            m.eval()
            by={k:[] for k in g1.LABELS}
            per_group=[]
            for row in rows:
                x,y=input_for(row)
                value=float(F.cross_entropy(logits(m,x),y))
                need(math.isfinite(value) and value>=0,"G2_EVAL_FINITE")
                by[row["target"]].append(value)
                per_group.append({"root":row["root"],"task":row["task"],"target":row["target"],"nll":value})
            return {"mean":math.fsum(v for a in by.values() for v in a)/len(rows),
                    "classes":{k:math.fsum(v)/len(v) for k,v in by.items()},
                    "per_group":per_group}
        def protect(m):
            return {"own":t.fixed_eval(m,own[1],min(128,context),g1.SEED+1),
                    "anchor":t.fixed_eval(m,anchor,min(128,context),g1.SEED+1)}
        before={a:protect(parents[a]["model"]) for a in pair}
        # Previously published probes are retention-only, never training inputs.
        old_held={a:evaluate(parents[a]["model"],probe_rows) for a in pair}
        # Same held groups and exact inherited parent, scored before updates.
        # Diagnostic only: never an input to training, donor choice or admission.
        frozen_held={a:evaluate(parents[a]["model"],held) for a in pair}
        fit_groups=len({row["root"] for row in train})
        need(fit_groups==len(train) and fit_groups==g1.STEPS,"G2_METROLOGY_GROUPS")
        parent_record={a:{k:v for k,v in parents[a].items() if k not in ("model","directory","identity")} for a in pair}
        allocation=resource_plan(pair,parents,train,result)
        new_plan=g1.save_json(work/"plan.json",{
            "schema":"janus.hereditary.civilization.g2.r1.plan",
            "parent_result":result["sha256"],"parent_plan":plan["sha256"],
            "parent_publication":commit,"source_queue":queue,"agents":list(pair),
            "parent_custody":receipt["sha256"],
            "feature_encoding":encoding,"inherited_context":context,
            "elastic_parent_plan":plan["sha256"] if elastic is not None else None,
            "parents":parent_record,"train":train,"held":held,"documents":docs,
            "steps":g1.STEPS,"lr":g1.LR,"risk":g1.RISK,
            "frozen_parent_held_diagnostic":frozen_held,
            "survive_retention_protocol":{"version":"PER_GROUP_G1_RETENTION_R1",
                "risk":g1.RISK,"probe_sha256":lane.digest(probe_rows),
                "parent_scores":old_held,"training_input":False,
                "production_promotion":False,"independent_exam":False},
            "efficiency_protocol":"SAME_HELD_PARENT_MINUS_CHILD__TRAIN_LOOP_PROCESS_CPU__NO_GENERATION_ACCELERATION_CLAIM",
            "resource_allocation":allocation,
            "peer_policy":{"version":POLICY,"OWN":0.,"COLD_PEER":PEER_DOSE,
                           "HISTORY_PEER":"same dose, only classes with positive historical matched held gain and passed recipient screen",
                           "class_masks":{a:parents[a]["history_mask"] for a in pair},
                           "class_mask_scope":"training label only; never held or inference labels"},
            "scope":"SAME_PAIR_HISTORY_POLICY_MATCHED__NOT_UNSEEN_TEAM_PREDICTION",
            "authority":False,"production_promotion":False,"independent_exam":False})
        outcomes={}
        collapse_children={arm:{} for arm in ARMS}
        for a in pair:
            parent=parents[a]
            teacher=parents[next(b for b in pair if b!=a)]["model"]
            rows={}
            for arm in ARMS:
                m=copy.deepcopy(parent["model"])
                opt=torch.optim.AdamW(m.parameters(),lr=g1.LR,weight_decay=.01)
                g=torch.Generator()
                c.restore(parent["directory"],parent["identity"],parent["manifest"],m,opt,g)
                need(tensors(m)==parent["tensor"],"G2_MATCHED_PARENT")
                m.train()
                trace=[];transfers=[]
                allowed={k:bool(arm=="COLD_PEER" or
                              (arm=="HISTORY_PEER" and parent["history_mask"][k]))
                         for k in g1.LABELS}
                class_usage={k:0 for k in g1.LABELS}
                peer_meter={"queries":0,"cpu_ns":0,"attention_pairs":0,"tasks":[]}
                ident={"parent":parent["tensor"],"parent_manifest":parent["manifest"],
                       "agent":a,"arm":arm,"plan":new_plan["sha256"],
                       "steps":g1.STEPS,"optimizer_step_offset":g1.STEPS,
                       "lr":g1.LR,"config":m.config.to_dict()}
                train_start=time.process_time_ns()
                for i,row in enumerate(train,1):
                    x,y=input_for(row)
                    z=logits(m,x)
                    loss=F.cross_entropy(z,y)
                    used=False
                    permitted=allowed[row["target"]]
                    if arm=="HISTORY_PEER" and allocation["active"]:
                        permitted=permitted and row["task"] in allocation["selected"][a]
                    weight=PEER_DOSE if permitted else 0.
                    if weight>0:
                        with torch.no_grad():
                            started=time.process_time_ns()
                            peer=logits(teacher,x)
                            peer_meter["cpu_ns"]+=max(1,time.process_time_ns()-started)
                            peer_meter["queries"]+=1
                            peer_meter["attention_pairs"]+=int(x.shape[1])**2
                            peer_meter["tasks"].append(row["task"])
                            gain=float(loss.detach()-F.cross_entropy(peer,y))
                        need(math.isfinite(gain),"G2_DONOR_FINITE")
                        if gain>0:
                            loss=loss+weight*F.kl_div(F.log_softmax(z,dim=-1),
                                                       F.softmax(peer,dim=-1),reduction="batchmean")
                            used=True
                            class_usage[row["target"]]+=1
                    value=n.maat_guarded_step(m,opt,z,loss,i,training_identity=lane.digest(ident))
                    transfers.append(used)
                    trace.append({"step":i,"batch_sha256":lane.digest(row),"loss_hex":float(value).hex()})
                training_cpu_ns=max(1,time.process_time_ns()-train_start)
                final=tensors(m)
                need(final!=parent["tensor"] and all(int(v["step"].item())==2*g1.STEPS for v in opt.state.values()),
                     "G2_NEW_UPDATES")
                protected=protect(m)
                retention=survive_retention(old_held[a],evaluate(m,probe_rows),g1.RISK)
                score=evaluate(m,held)
                collapse_children[arm][a]=collapse_probe(m,probe_rows,torch)
                baseline=frozen_held[a]
                gain=baseline["mean"]-score["mean"]
                paired=[]
                for p0,p1 in zip(baseline["per_group"],score["per_group"],strict=True):
                    need(all(p0[k]==p1[k] for k in ("root","task","target")),"G2_METROLOGY_PAIR")
                    paired.append({"root":p0["root"],"task":p0["task"],"target":p0["target"],
                                   "parent_nll":p0["nll"],"child_nll":p1["nll"],"gain":p0["nll"]-p1["nll"]})
                efficiency={"parent_held_nll":baseline["mean"],"child_held_nll":score["mean"],
                            "gain":gain,"gain_per_update":gain/g1.STEPS,
                            "gain_per_fit_group":gain/fit_groups,
                            "training_process_cpu_ns":training_cpu_ns,
                            "gain_per_training_cpu_second":gain/(training_cpu_ns/1e9),
                            "fit_groups":fit_groups,"held_groups":len(paired),"paired_groups":paired,
                            "scope":"LOCAL_HELD_DIAGNOSTIC__TRAIN_LOOP_INCLUDES_DONOR_CPU__NOT_INDEPENDENT_MAAT"}
                continuity=work/(a+"-"+arm)
                receipt=c.save(continuity,ident,m,opt,g,trace)
                restored=copy.deepcopy(parent["model"])
                ropt=torch.optim.AdamW(restored.parameters(),lr=g1.LR,weight_decay=.01)
                c.restore(continuity,ident,receipt["manifest_sha256"],restored,ropt,torch.Generator())
                need(tensors(restored)==final and all(int(v["step"].item())==2*g1.STEPS for v in ropt.state.values()),
                     "G2_CUSTODY_RESTORE")
                replay=survive_retention(old_held[a],evaluate(restored,probe_rows),g1.RISK)
                need(replay==retention,"SURVIVE_RESTORED_RETENTION_MISMATCH")
                raw=(continuity/"latest.json").read_bytes()
                name=a+"-"+arm+".continuity.json.gz"
                packed=gzip.compress(raw,compresslevel=6,mtime=0)
                (work/name).write_bytes(packed)
                need(gzip.decompress(packed)==raw,"G2_CUSTODY_ROUNDTRIP")
                rows[arm]={"tensor":final,"archive":name,"archive_sha256":hashlib.sha256(packed).hexdigest(),
                           "manifest_sha256":receipt["manifest_sha256"],"optimizer_steps":2*g1.STEPS,
                           "gradient_updates":g1.STEPS,"peer_dose":PEER_DOSE if arm!="OWN" else 0.,
                           "allowed_classes":allowed,"peer_steps_by_class":class_usage,
                           "peer_steps":sum(transfers),"peer_meter":peer_meter,
                           "held":score,"protected":protected,"learning_efficiency":efficiency,
                            "survive_retention":retention,"survive_archive_replay":True,
                           "protected_no_harm":all(protected[k]<=before[a][k]*(1+g1.RISK) for k in protected)}
            o,cold,h=(rows[k] for k in ARMS)
            # A refusal policy can be useful, but is not proof of successful transfer.
            different=h["peer_meter"]["tasks"]!=cold["peer_meter"]["tasks"]
            outcomes[a]={"arms":rows,"history_gain_vs_own":o["held"]["mean"]-h["held"]["mean"],
                         "history_gain_vs_cold":cold["held"]["mean"]-h["held"]["mean"],
                         "history_policy_differs_from_cold":different,
                         "history_actual_transfer":h["peer_steps"]>0,
                         "eligible_for_future_review":bool(different
                             and h["held"]["mean"]<min(o["held"]["mean"],cold["held"]["mean"])
                             and all(v["protected_no_harm"] for v in rows.values())
                             and h["survive_retention"]["passed"]
                             and all(h["held"]["classes"][k]<=min(o["held"]["classes"][k],cold["held"]["classes"][k])*(1+g1.RISK)
                                     for k in g1.LABELS))}
        need(t.filehash(t.PARENT)==champion and all(tensors(parents[a]["model"])==parents[a]["tensor"] for a in pair),
             "G2_PARENT_MUTATION")
        archives=sorted(work.glob("*.continuity.json.gz"))
        need(len(archives)==len(pair)*len(ARMS) and sum(p.stat().st_size for p in archives)<=CAP,"G2_ARCHIVE_BUDGET")
        resource_totals={arm:{key:sum(outcomes[a]["arms"][arm]["peer_meter"][key] for a in pair)
                              for key in ("queries","cpu_ns","attention_pairs")} for arm in ARMS}
        cold_cost=resource_totals["COLD_PEER"]["cpu_ns"]
        history_cost=resource_totals["HISTORY_PEER"]["cpu_ns"]
        collapse_arms={}
        for arm in ARMS:
            value=collapse_summary(collapse_children[arm],probe_rows,torch)
            collapse_arms[arm]={**value,
                "js_change_vs_parent":value["mean_js_nats"]-collapse_parent["mean_js_nats"],
                "protected_no_harm":all(outcomes[a]["arms"][arm]["protected_no_harm"] for a in pair),
                "fresh_held_class_nll":{a:outcomes[a]["arms"][arm]["held"]["classes"] for a in pair}}
        final=g1.save_json(work/"result.json",{
            "schema":"janus.hereditary.civilization.g2.r1.result",
            "parent_result":result["sha256"],"plan":new_plan["sha256"],"run":os.environ["GITHUB_RUN_ID"],
            "agents":outcomes,"gradient_updates_new":len(pair)*len(ARMS)*g1.STEPS,
            "scope":"MATCHED_NEW_LIVE_EVENTS__RELATIONSHIP_POLICY_ONLY",
            "relationship_policy":POLICY,
            "survive_retention_scope":"PER_AGENT_PREVIOUS_G1_PROBE_VETO__NO_TRAINING_ON_PROBES",
            "survive_retention_summary":{a:{arm:{"passed":v["survive_retention"]["passed"],
                "regressed_groups":v["survive_retention"]["regressed_groups"],
                "group_count":v["survive_retention"]["group_count"]}
                for arm,v in outcomes[a]["arms"].items()} for a in pair},
            "collapse_diagnostic":{"parent":collapse_parent,"arms":collapse_arms,
                "scope":"DESCRIPTIVE_ONLY__NO_NEW_ADMISSION_OR_COLLAPSE_THRESHOLD"},
            "learning_efficiency_scope":"SAME_PARENT_AND_HELD_GROUPS__NO_CROSS_GENERATION_ACCELERATION_CREDIT",
            "resource_allocation_status":allocation["status"],"resource_totals":resource_totals,
            "donor_forward_cpu_reduction":1-history_cost/cold_cost if cold_cost else None,
            "resource_scope":"DONOR_FORWARD_CPU_ONLY__JOINT_HISTORY_AND_ALLOCATION_POLICY__NOT_TOTAL_SPEEDUP",
            "authority":False,"production_promotion":False,"independent_exam":False,"gs_delta":0})
        # Prepare complete directory before atomic publication, never overwrite G1.
        stage=work/"publish"
        stage.mkdir()
        for p in [work/"plan.json",work/"result.json",*archives]:
            dest=stage/p.name
            dest.write_bytes(p.read_bytes())
            need(dest.read_bytes()==p.read_bytes(),"G2_READBACK")
        stage.rename(ROOT)
        print("HEREDITARY_G2",final["sha256"],{a:v["history_gain_vs_cold"] for a,v in outcomes.items()},flush=True)
