"""R6D: asynchronous, directed knowledge exchange over the existing R6C mesh.

Research only. Peer packets contain two logits per real fit task, never
weights, optimizer, held outcomes, or credentials. A packet producer and
its recipient may run in different Conductor cycles; no all-worker barrier.
"""
import argparse
import copy
import gzip
import json
import math
import os
import random
import tempfile
from pathlib import Path

from tools import conductor_closed_learning as lane
from tools import conductor_hereditary_civilization_r1 as g1
from tools import conductor_hereditary_successor_r1 as s
from tools import conductor_survive_r6c_r1 as r6c

ROOT=lane.STATE/"SURVIVE_ASYNC_R6D"
AGENTS=("SCOUT_DEMIHEAD_08","SCOUT_INAIHR_03")
ARMS=("OWN","SELECTIVE_PEER")
DOSE=.05
RISK=g1.RISK
need=s.need

def peer(agent):
    need(agent in AGENTS,"R6D_AGENT")
    return next(a for a in AGENTS if a!=agent)

def clean(obj):
    lane.verify(obj)
    need(obj["authority"] is False and obj["production_promotion"] is False
         and obj["independent_exam"] is False,"R6D_AUTHORITY")
    return obj

def source(t):
    if not (g1.ROOT/"result.json").is_file() or not (s.ROOT/"result.json").is_file():
        return None
    g2=clean(lane.published(s.ROOT/"result.json"))
    g=clean(lane.published(g1.ROOT/"result.json"))
    inputs=r6c.historical_inputs(g,g2)
    if inputs is None:return None
    p,q,_,_,_,b,_=inputs
    root=r6c.ROOT/g2["sha256"]/b["sha256"]
    if not (root/"comparison/result.json").is_file():return None
    old=clean(lane.published(root/"plan.json"))
    result=clean(lane.published(root/"comparison/result.json"))
    need(result["schema"]=="janus.survive.r6c.fresh.result.v1"
         and result["plan"]==old["sha256"] and result["source_g2"]==g2["sha256"]
         and set(result["agents"])==set(old["agents"])==set(AGENTS)
         and len(result["worker_receipts"])==6,"R6D_R6C_BIND")
    selected={}
    for a in AGENTS:
        candidates=[(row["current_held"]["mean"],arm,row)
                    for arm,row in result["agents"][a].items()
                    if arm in r6c.ARMS and row["local_dual_pass"] is True
                    and row["protected_no_harm"] is True and row["accepted"]>0]
        if not candidates:
            print("R6D HOLD_R6C_LOCAL_RETENTION",a,flush=True);return None
        _,arm,row=min(candidates,key=lambda z:(z[0],z[1]))
        selected[a]={"arm":arm,"tensor":row["tensor"],"archive":row["archive"],
                     "accepted":row["accepted"],"name":row["name"]}
    commit,cutoff=r6c.cutoff_for(root/"comparison/result.json",t)
    return root,old,result,p,q,selected,commit,cutoff

def plan_for(t,src,*,create=False):
    root,old,result,p,q,parents,commit,cutoff=src
    dest=ROOT/result["sha256"]
    path=dest/"plan.json"
    past=[*p["train"],*p["held"],*q["train"],*q["held"],
          *old["fit"],*old["validation"],*old["held"]]
    encoding=p.get("feature_encoding",g1.VERBOSE_ENCODING)
    context=q["inherited_context"]
    dependencies=("tools/conductor_survive_r6d_exchange_r1.py","tools/conductor_survive_r6c_r1.py",
          "tools/conductor_hereditary_civilization_r1.py","tools/conductor_hereditary_successor_r1.py",
          "tools/conductor_live_experience_train_r1.py","tools/native_selective_plasticity_r65g.py",
          "tools/conductor_closed_learning.py","tools/conductor_live_experience_intake_r1.py",
          "janus_model/extensions/native_portable.py","janus_model/extensions/native_continuity.py",
          "janus_model/train_registry.py","janus_model/model.py")
    source_code={name:t.git("rev-parse","HEAD:"+name).decode().strip() for name in dependencies}
    if not path.is_file():
        if not create:return None
        data=g1.source_rows(context,t,excluded={r["root"] for r in past},
             excluded_features={r["feature_sha256"] for r in past},after=cutoff,encoding=encoding,
             excluded_heads={(r["identity"]["repository"],r["identity"]["head"]) for r in past})
        if data is None:
            print("R6D HOLD_FRESH_EXCHANGE_COHORT",flush=True);return None
        queue,train,held=data
        validation=[next(r for r in train if r["target"]==label) for label in g1.LABELS]
        fit=[r for r in train if r not in validation]
        r6c.validate_partitions(p["train"],p["held"],past,fit,validation,held)
        times=r6c.validate_sources(fit+validation+held,cutoff,encoding,context,t)
        need(max(times[:8])<min(times[8:]),"R6D_TIME_SPLIT")
        dest.mkdir(parents=True,exist_ok=True)
        plan=g1.save_json(path,{"schema":"janus.survive.async.r6d.plan.v1",
            "source":result["sha256"],"source_plan":old["sha256"],"source_publication":commit,
            "queue":queue,"run":os.environ["GITHUB_RUN_ID"],"source_code":source_code,
            "parents":parents,"fit":fit,"validation":validation,"held":held,
            "arms":list(ARMS),"dose":DOSE,"risk":RISK,"context":context,"lr":g1.LR,
            "authority":False,"production_promotion":False,"independent_exam":False})
        print("R6D PLAN_FROZEN",plan["sha256"],flush=True)
        return None
    plan=clean(lane.published(path))
    need(plan["schema"]=="janus.survive.async.r6d.plan.v1"
         and plan["source"]==result["sha256"] and plan["source_plan"]==old["sha256"]
         and plan["source_publication"]==commit and plan["parents"]==parents
         and plan["source_code"]==source_code and plan["arms"]==list(ARMS)
         and plan["context"]==context and plan["dose"]==DOSE and plan["risk"]==RISK
         and plan["lr"]==g1.LR and plan["run"]!=os.environ["GITHUB_RUN_ID"],"R6D_PLAN_BIND")
    fit,validation,held=(plan[k] for k in ("fit","validation","held"))
    r6c.validate_partitions(p["train"],p["held"],past,fit,validation,held)
    times=r6c.validate_sources(fit+validation+held,cutoff,encoding,context,t)
    need(max(times[:8])<min(times[8:]),"R6D_TIME_SPLIT")
    return dest,plan

def ready_tasks(dest):
    """Only recipient-specific prerequisites; no barrier across both agents."""
    if (dest/"comparison/result.json").is_file():return []
    missing=[]
    for a in AGENTS:
        if not (dest/"packets"/a/"packet.json").is_file():
            missing.append({"kind":"packet","agent":a})
        if ((dest/"packets"/peer(a)/"packet.json").is_file()
                and not (dest/"learners"/a/"receipt.json").is_file()):
            missing.append({"kind":"learn","agent":a})
    if all((dest/"learners"/a/"receipt.json").is_file() for a in AGENTS):
        missing.append({"kind":"collect","agent":"ALL"})
    return missing

def committed(t,path,cap=16_000_000):
    need(path.is_file() and not path.is_symlink() and 0<path.stat().st_size<=cap
         and t.git("hash-object",str(path))==t.git("rev-parse","HEAD:"+str(path)),"R6D_COMMITTED")
    return path

def archive(t,folder,name,expected,identity):
    from janus_model.extensions import native_portable as portable
    meta=json.loads(committed(t,folder/(name+".json")).read_bytes())
    packet=committed(t,folder/(name+".bin.gz"))
    need(portable.verify(meta) and meta["schema"]=="janus.native.r65g.state.v1"
         and meta["authority"] is False and meta["sha256"]==expected["manifest"]
         and meta["identity"]==identity and expected["exact_roundtrip"] is True
         and t.filehash(packet)==expected["archive_sha256"],"R6D_ARCHIVE_BIND")
    with gzip.open(packet,"rb") as f:raw=f.read(portable.LIMIT+1)
    need(len(raw)==meta["payload_bytes"]<=portable.LIMIT
         and portable.digest(raw)==expected["payload"]==meta["payload_sha256"],"R6D_ARCHIVE_PAYLOAD")
    return portable.unpack(meta["tree"],raw)

def configure(result):
    import torch
    r=result["runtime_profile"]
    need(r["threads"] in (1,2) and type(r["mkldnn"]) is bool
         and type(r["mha_fastpath"]) is bool,"R6D_RUNTIME")
    torch.set_num_threads(r["threads"])
    torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.enabled=r["mkldnn"]
    torch.backends.mha.set_fastpath_enabled(r["mha_fastpath"])
    from janus_model.extensions import native_continuity as c
    current=c.fingerprint()
    need(all(current[k]==result["runtime"][k] for k in ("torch","python","machine","threads",
         "interop_threads","deterministic","mkldnn")),"R6D_EXACT_RUNTIME")

def parent(t,src,plan,a):
    import torch
    from janus_model import train_registry as n
    from tools.demiurge_agent_r53 import tensors
    root,old,result,p,q,parents,_,_=src
    rec=parents[a]
    folder=root/"comparison"
    meta=json.loads(committed(t,folder/(rec["name"]+".json")).read_bytes())
    ident=meta["identity"]
    need(ident["agent"]==a and ident["arm"]==rec["arm"] and ident["plan"]==old["sha256"]
         and ident["parent"]==q["parents"][a]["tensor"],"R6D_PARENT_LINEAGE")
    state=archive(t,folder,rec["name"],rec["archive"],ident)
    recovery,_=g1.published_recovery()
    need(recovery is not None and recovery["sha256"]==p["recovery"],"R6D_RECOVERY")
    config=copy.deepcopy(recovery["agents"][a]["configuration"])
    config["context_length"]=plan["context"]
    with torch.random.fork_rng(devices=[]):
        model=n.JanusTinyTransformer(n.JanusModelConfig.from_dict(config))
    model.load_state_dict(state["model"],strict=True)
    need(tensors(model)==rec["tensor"],"R6D_PARENT_TENSOR")
    offset=g1.STEPS+rec["accepted"]
    need(len(state["trace"])==rec["accepted"] and len(state["optimizer"]["state"])==len(list(model.parameters()))
         and all(int(v["step"].item())==offset for v in state["optimizer"]["state"].values()),
         "R6D_OPTIMIZER_OFFSET")
    return model,state,offset

def restore(model,state):
    import torch
    from tools.conductor_candidate_continuity_r12 import exact_state
    model.load_state_dict(state["model"],strict=True)
    opt=torch.optim.AdamW(model.parameters(),lr=g1.LR,weight_decay=.01)
    opt.load_state_dict(copy.deepcopy(state["optimizer"]))
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    gen=torch.Generator();gen.set_state(state["batch_rng"])
    need(exact_state(dict(model.state_dict()),state["model"]) and exact_state(opt.state_dict(),state["optimizer"])
         and random.getstate()==state["python_rng"] and torch.equal(torch.get_rng_state(),state["torch_rng"])
         and torch.equal(gen.get_state(),state["batch_rng"]),"R6D_EXACT_PARENT")
    return opt,gen

def logits(model,row,t):
    import torch
    z,_=model(torch.tensor([row["feature"]],dtype=torch.long))
    return z[:,-1,[t.LABEL["success"],t.LABEL["failure"]]]

def task_logits(model,rows,t):
    import torch
    model.eval()
    with torch.no_grad():
        data=[{"task":r["task"],"feature":r["feature_sha256"],
               "logits":[float(v).hex() for v in logits(model,r,t).flatten()]} for r in rows]
    return data

def bind_packet(packet,plan,donor):
    clean(packet)
    need(packet["schema"]=="janus.survive.async.r6d.packet.v1"
         and packet["plan"]==plan["sha256"] and packet["source"]==plan["source"]
         and packet["sender"]==donor and packet["recipient"]==peer(donor)
         and packet["sender_tensor"]==plan["parents"][donor]["tensor"]
         and packet["archive"]==plan["parents"][donor]["archive"]["manifest"]
         and len(packet["rows"])==len(plan["fit"])==r6c.STEPS,"R6D_PACKET_BIND")
    for row,fit in zip(packet["rows"],plan["fit"],strict=True):
        need(set(row)=={"task","feature","logits"} and row["task"]==fit["task"]
             and row["feature"]==fit["feature_sha256"] and len(row["logits"])==2
             and all(isinstance(v,str) and len(v)<=32 and math.isfinite(float.fromhex(v))
                     for v in row["logits"]),"R6D_PACKET_FEATURE")
    return packet

def snapshot(model,opt,gen):
    import torch
    return {"model":copy.deepcopy(dict(model.state_dict())),"optimizer":copy.deepcopy(opt.state_dict()),
            "python_rng":random.getstate(),"torch_rng":torch.get_rng_state().clone(),
            "batch_rng":gen.get_state().clone()}

def scores(model,rows,t):
    import torch
    import torch.nn.functional as F
    model.eval()
    with torch.no_grad():
        values=[{"root":r["root"],"task":r["task"],"target":r["target"],
                 "nll":float(F.cross_entropy(logits(model,r,t),torch.tensor([int(r["target"]=="failure")])))}
                for r in rows]
    need(all(math.isfinite(v["nll"]) for v in values),"R6D_NLL")
    return {"per_group":values,"mean":math.fsum(v["nll"] for v in values)/len(values)}

def no_harm(before,after):
    return s.survive_retention(before,after,RISK)["passed"]

def protection(t,src,plan,work):
    from janus_model import train_registry as n
    _,old,_,p,q,_,_,_=src
    # Historical held rows are retention probes only; new held is excluded.
    rows=[*p["train"],*p["held"],*q["train"],*q["held"],*old["fit"],*old["validation"],*old["held"]]
    dedup={(r["root"],r["task"],r["target"]):r for r in rows}
    ref,_=r6c.cutoff_for(s.ROOT/"plan.json",t)
    streams,docs=t.own_streams(work,ref=ref)
    if docs!=q["documents"]:streams,docs=t.own_streams(work,ref=ref+"^")
    need(docs==q["documents"],"R6D_PROTECTED_CORPUS")
    anchor=n.tokens(n.DEFAULT_ANCHOR)
    def protected(model):
        return {k:t.fixed_eval(model,v,min(128,plan["context"]),g1.SEED+1)
                for k,v in (("own",streams[1]),("anchor",anchor))}
    return list(dedup.values()),protected

def run_worker(t,src,dest,plan,kind,a):
    import torch
    import torch.nn.functional as F
    from janus_model import train_registry as n
    from tools.demiurge_agent_r53 import tensors
    from tools.native_selective_plasticity_r65g import save_research_state
    from tools.conductor_candidate_continuity_r12 import exact_state
    configure(src[2])
    champion=t.filehash(t.PARENT)
    common={"plan":plan["sha256"],"source":plan["source"],"run":os.environ["GITHUB_RUN_ID"],
            "authority":False,"production_promotion":False,"independent_exam":False}
    with tempfile.TemporaryDirectory(prefix="r6d-") as tmp:
        work=Path(tmp);stage=work/"stage";stage.mkdir()
        if kind=="packet":
            model,_,_=parent(t,src,plan,a)
            packet=g1.save_json(stage/"packet.json",{**common,"schema":"janus.survive.async.r6d.packet.v1",
                "sender":a,"recipient":peer(a),"sender_tensor":plan["parents"][a]["tensor"],
                "archive":plan["parents"][a]["archive"]["manifest"],"rows":task_logits(model,plan["fit"],t)})
            bind_packet(packet,plan,a)
            target=dest/"packets"/a
        elif kind=="learn":
            path=dest/"packets"/peer(a)/"packet.json"
            packet=bind_packet(lane.published(committed(t,path,16384)),plan,peer(a))
            need(packet["run"]!=os.environ["GITHUB_RUN_ID"],"R6D_CROSS_RUN_DELIVERY")
            model,initial,offset=parent(t,src,plan,a)
            memory,protected=protection(t,src,plan,work)
            base=scores(model,memory,t);base_v=scores(model,plan["validation"],t);base_p=protected(model)
            rows={}
            for arm in ARMS:
                opt,gen=restore(model,initial)
                trace=[];observations=[]
                for ordinal,(row,teacher) in enumerate(zip(plan["fit"],packet["rows"],strict=True),1):
                    before=snapshot(model,opt,gen)
                    previous=scores(model,memory,t);prior_v=scores(model,plan["validation"],t)
                    old=scores(model,[row],t)["mean"]
                    with torch.random.fork_rng(devices=[]):
                        torch.manual_seed(g1.SEED+ordinal);model.train()
                        z=logits(model,row,t);y=torch.tensor([int(row["target"]=="failure")])
                        loss=F.cross_entropy(z,y);donor=torch.tensor([[float.fromhex(v) for v in teacher["logits"]]],dtype=z.dtype)
                        use=False;dot=0.
                        if arm=="SELECTIVE_PEER" and float(F.cross_entropy(donor,y))<float(loss.detach()):
                            kl=F.kl_div(z.log_softmax(-1),donor.softmax(-1),reduction="batchmean")
                            params=list(model.parameters())
                            own=torch.autograd.grad(loss,params,retain_graph=True)
                            other=torch.autograd.grad(kl,params,retain_graph=True)
                            dot=float(sum((u*v).sum() for u,v in zip(own,other,strict=True)))
                            need(math.isfinite(dot),"R6D_COMPATIBILITY")
                            if dot>0:loss=loss+DOSE*kl;use=True
                        n.maat_guarded_step(model,opt,z,loss,ordinal,
                            training_identity=lane.digest({"plan":plan["sha256"],"agent":a,"arm":arm}))
                    after=scores(model,memory,t);v=scores(model,plan["validation"],t)
                    accept=(scores(model,[row],t)["mean"]<old and no_harm(base,after)
                            and no_harm(previous,after) and no_harm(base_v,v) and no_harm(prior_v,v))
                    if accept:
                        trace.append({"task":row["task"],"ordinal":ordinal,"peer_applied":use})
                    else:
                        opt,gen=restore(model,before)
                        need(exact_state(dict(model.state_dict()),before["model"]),"R6D_ROLLBACK")
                    observations.append({"task":row["task"],"accepted":accept,"peer_proposed":use,"gradient_dot":dot})
                after_p=protected(model)
                state=snapshot(model,opt,gen)
                need(all(int(v["step"].item())==offset+len(trace) for v in state["optimizer"]["state"].values()),
                     "R6D_STEP_ACCOUNTING")
                state["trace"]=trace;state["method"]={"parent_trace":initial["trace"],"packet":packet["sha256"]}
                ident={"plan":plan["sha256"],"agent":a,"arm":arm,"parent":plan["parents"][a]["tensor"],
                       "packet":packet["sha256"],"config":model.config.to_dict()}
                name=arm
                custody=save_research_state(stage,name,ident,state)
                rows[arm]={"archive":custody,"identity":ident,"tensor":tensors(model),
                    "accepted":len(trace),"rejected":len(plan["fit"])-len(trace),
                    "peer_accepted":sum(v["peer_applied"] for v in trace),"trace":trace,
                    "observations":observations,"protected_before":base_p,"protected_after":after_p,
                    "protected_no_harm":all(after_p[k]<=base_p[k]*(1+RISK) for k in base_p)}
            g1.save_json(stage/"receipt.json",{**common,"schema":"janus.survive.async.r6d.learner.v1",
                "agent":a,"packet":packet["sha256"],"packet_bytes":path.stat().st_size,"arms":rows})
            target=dest/"learners"/a
        else:
            need(kind=="collect" and a=="ALL","R6D_MODE")
            memory,protected=protection(t,src,plan,work);results={}
            for a in AGENTS:
                model,initial,offset=parent(t,src,plan,a)
                packet=bind_packet(lane.published(dest/"packets"/a/"packet.json"),plan,a)
                need(packet["rows"]==task_logits(model,plan["fit"],t),"R6D_DONOR_REPLAY")
                recipient=bind_packet(lane.published(dest/"packets"/peer(a)/"packet.json"),plan,peer(a))
                receipt=clean(lane.published(dest/"learners"/a/"receipt.json"))
                need(receipt["schema"]=="janus.survive.async.r6d.learner.v1" and receipt["agent"]==a
                     and receipt["plan"]==plan["sha256"] and receipt["source"]==plan["source"]
                     and receipt["packet"]==recipient["sha256"] and set(receipt["arms"])==set(ARMS),"R6D_LEARNER_BIND")
                baseline=scores(model,plan["held"],t);old=scores(model,memory,t);base_p=protected(model)
                report={}
                for arm in ARMS:
                    row=receipt["arms"][arm]
                    expected={"plan":plan["sha256"],"agent":a,"arm":arm,"parent":plan["parents"][a]["tensor"],
                              "packet":recipient["sha256"],"config":model.config.to_dict()}
                    need(row["identity"]==expected,"R6D_CHILD_ID")
                    state=archive(t,dest/"learners"/a,arm,row["archive"],expected)
                    child=copy.deepcopy(model);child.load_state_dict(state["model"],strict=True)
                    need(tensors(child)==row["tensor"] and state["trace"]==row["trace"]
                         and len(state["trace"])==row["accepted"]
                         and row["accepted"]+row["rejected"]==len(plan["fit"])
                         and row["peer_accepted"]==sum(v["peer_applied"] for v in state["trace"])
                         and (arm!="OWN" or row["peer_accepted"]==0)
                         and state["method"]["parent_trace"]==initial["trace"]
                         and state["method"]["packet"]==recipient["sha256"]
                         and all(int(v["step"].item())==offset+row["accepted"] for v in state["optimizer"]["state"].values()),
                         "R6D_CHILD_BIND")
                    retained=no_harm(old,scores(child,memory,t))
                    after_p=protected(child)
                    preserved=all(after_p[k]<=base_p[k]*(1+RISK) for k in base_p)
                    held=scores(child,plan["held"],t)
                    report[arm]={**row,"held":held,"retention":retained,"protected_replay":preserved}
                own,sel=(report[x] for x in ARMS)
                results[a]={"parent_held":baseline,"arms":report,"gain_vs_own":own["held"]["mean"]-sel["held"]["mean"],
                    "local_dual_pass":bool(sel["peer_accepted"]>0 and sel["retention"] and sel["protected_replay"]
                         and sel["held"]["mean"]<min(baseline["mean"],own["held"]["mean"])),
                    "packet":recipient["sha256"],"receipt":receipt["sha256"]}
            g1.save_json(stage/"result.json",{**common,"schema":"janus.survive.async.r6d.result.v1",
                "agents":results,"gradient_updates_new":sum(r["accepted"] for v in results.values() for r in v["arms"].values()),
                "peer_updates":sum(v["arms"]["SELECTIVE_PEER"]["peer_accepted"] for v in results.values()),
                "scope":"MATCHED_RESEARCH_ONLY__INDEPENDENT_MAAT_REQUIRED","gs_delta":0})
            target=dest/"comparison"
        need(t.filehash(t.PARENT)==champion,"R6D_NATIVE_UNCHANGED")
        r6c.publish_directory(stage,target)
        print("R6D",kind,a,target,flush=True)

def main():
    from tools import conductor_live_experience_train_r1 as t
    cli=argparse.ArgumentParser();cli.add_argument("role",choices=("admit","worker"))
    cli.add_argument("--out",type=Path);cli.add_argument("--kind");cli.add_argument("--agent")
    args=cli.parse_args()
    need(os.environ.get("GITHUB_ACTIONS")=="true" and os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge"
         and os.environ.get("GITHUB_REF")=="refs/heads/main" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1"
         and os.environ.get("GITHUB_JOB")==args.role,"R6D_SCOPE")
    src=source(t);bound=None if src is None else plan_for(t,src,create=args.role=="admit")
    if args.role=="admit":
        need(args.out is not None,"R6D_OUTPUT")
        if bound is None:
            args.out.write_text(json.dumps({"include":[],"directory":None}))
        else:
            dest,plan=bound
            args.out.write_text(json.dumps({"include":ready_tasks(dest),"directory":dest.as_posix()}))
    else:
        need(bound is not None,"R6D_PLAN_HOLD")
        dest,plan=bound
        need({"kind":args.kind,"agent":args.agent} in ready_tasks(dest),"R6D_TASK_NOT_READY")
        run_worker(t,src,dest,plan,args.kind,args.agent)

if __name__=="__main__":main()
