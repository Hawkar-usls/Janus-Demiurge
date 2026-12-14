"""Native historical personalization trial. All policy choices precede the exam job."""
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch
from torch.nn import functional as F
from tools import atlas_arcus_graf_swarm_r1 as r1
from tools import atlas_miras_calm_async_r2 as r2
from tools import conductor_agape_learned_r31 as agape
from tools.atlas_arcus_graf_swarm_r1 import (
    T, WIDTH, check, continuity, digest, losses, native, scout, swarm, verified,
)
from tools.atlas_miras_calm_async_r2 import read, save, raw, cols, RUN, COMMIT

P = json.loads(Path("protocol/ATLAS_PERSONAL_R3.json").read_bytes())
A = P["agents"]
TMP = Path("runtime/personal-r3")
OUT = Path("demiurge/conductor/state/EXTERNAL_EVOLUTION_PERSONAL_R3")/RUN
DOSES = tuple(agape.DOSES)+(.30,.50)
RISK = .0005
H = swarm.sha
HOST = H(Path("/proc/sys/kernel/random/boot_id").read_bytes())


def others(a):
    return [b for b in A if b!=a]


def corpus(a,stage):
    spec = A[a]["documents"][stage]
    path = Path("sources")/a/spec["path"]
    check(path.is_file() and not path.is_symlink(), "FILE")
    data = path.read_bytes()
    check(len(data)==spec["size"] and
          hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()==spec["blob"], "BLOB")
    clean = scout.corpus.scrub(data.decode("utf-8",errors="replace")).encode()
    return r1.batches(torch.tensor(list(clean),dtype=torch.long),P["windows"][stage],spread=True)


def inherit(model,a,profile=None):
    if A[a]["origin"]=="FIRST_ASSOCIATIVE_MEMORY":
        check(a=="SCOUT_DEMIHEAD_08", "IDENTITY")
        return torch.zeros(T,WIDTH),torch.zeros(T,WIDTH),dict(mode="FIRST_MEMORY")
    folder = r2.ROOT/P["source_run"]
    receipt = read(folder/"result.json")
    data = (folder/(a+".f32")).read_bytes()
    request = receipt["domains"][a]["policy"]["request"]
    check(receipt["sha256"]==P["seal"] and verified(request) and request["sender"]==a
          and H(data)==request["candidate"]==A[a]["origin"], "R2")
    w = r1.unpack(data)[0]
    (initial,_,_,_),parent = r2.parent(a)
    check(parent==request["parent"], "R1")
    tr,_,_ = r2.windows(a)
    _,z,k,y = r2.observe(model,r2.cut(tr,96,128))
    replay,vel = r1.update(initial,torch.zeros_like(initial),k,r1.targets(z,y))
    info = dict(max_abs=float((w-replay).abs().max()),replay_sha=H(raw(replay)),
                exact=raw(w)==raw(replay),profile=profile or "default",velocity=H(raw(vel)))
    if profile:
        save(TMP/(profile+".json"),**info)
        if info["exact"]:
            (TMP/(profile+".f32")).write_bytes(raw(vel))
        return
    attempts = [info]
    if info["exact"]:
        return w,vel,dict(mode="EXACT_REPLAY",attempts=attempts)
    flags = Path("/proc/cpuinfo").read_text()
    for name,settings in [
        ("native_frozen",{}),
        ("avx2",{"ATEN_CPU_CAPABILITY":"avx2","MKL_ENABLE_INSTRUCTIONS":"AVX2"}),
        ("aten_avx2",{"ATEN_CPU_CAPABILITY":"avx2"}),
        ("mkl_avx2",{"MKL_ENABLE_INSTRUCTIONS":"AVX2"}),
        ("generic",{"ATEN_CPU_CAPABILITY":"default"})]:
        if "avx2" in name and "avx2" not in flags:
            continue
        subprocess.run([sys.executable,"-m","tools.atlas_personal_r3","replay",a],
                       env={**os.environ,**settings,"ATLAS_PROFILE":name},check=True,timeout=70)
        entry = read(TMP/(name+".json"))
        attempts.append(entry)
        if entry["exact"] and entry["replay_sha"]==H(raw(w)):
            return w,matrix(TMP/(name+".f32"),entry["velocity"]),dict(mode="EXACT_REPLAY",attempts=attempts)
    return w,torch.zeros_like(w),dict(mode="EXACT_WEIGHTS_ONLY_VELOCITY_RESET",attempts=attempts)


def envelope(a,kind):
    return dict(sender=a,kind=kind,run=RUN,commit=COMMIT,base=P["checkpoint"],protocol=digest(P))


def stamp(a,kind,folder,**fields):
    t = int(time.time())
    return save(folder/"record.json",**envelope(a,kind),host=HOST,issued=t,expires=t+1200,**fields)


def admit(rec,a,kind,now,seen):
    check(verified(rec) and rec["authority"] is False
          and all(rec.get(k)==v for k,v in envelope(a,kind).items()),"BIND")
    check(rec["issued"]<=now+5 and now<rec["expires"]==rec["issued"]+1200,"EXPIRED")
    check(rec["sha256"] not in seen,"REPLAY")
    seen.add(rec["sha256"])


def take(path,sender,kind):
    r = read(path/"record.json")
    now = int(time.time())
    seen = set()
    admit(r,sender,kind,now,seen)
    check(r["host"]!=HOST,"LOCAL_ECHO")
    for t,history,msg in [(now,seen,"REPLAY"),(r["expires"],set(),"EXPIRED")]:
        try:
            admit(r,sender,kind,t,history)
        except ValueError as exc:
            check(str(exc)==msg,"REJECT")
        else:
            raise ValueError("UNGUARDED")
    return r


def matrix(path,sha):
    data = path.read_bytes()
    check(len(data)==T*WIDTH*4 and H(data)==sha, "MATRIX")
    m = torch.frombuffer(bytearray(data),dtype=torch.float32).reshape(T,WIDTH)
    check(torch.isfinite(m).all().item(), "NONFINITE")
    return m


def prepare(model,a):
    TMP.mkdir(parents=True,exist_ok=True)
    w,v,history = inherit(model,a)
    print("CONTINUITY",a,history,flush=True)
    _,z,k,y = r2.observe(model,corpus(a,"train"))
    w,v = r1.update(w,v,k,r1.targets(z,y))
    _,z,k,y = r2.observe(model,corpus(a,"rank"))
    e = losses(z+k@w,y)
    needs = [float(e[(y//16)==g].sum()) for g in range(16)]
    groups = sorted(range(16),key=lambda i:(-needs[i],i))[:4]
    folder = TMP/"evidence"
    folder.mkdir(parents=True,exist_ok=False)
    for name,m in [("private",w),("velocity",v)]:
        (folder/(name+".f32")).write_bytes(raw(m))
    stamp(a,"ask",TMP/"ask",groups=groups,origin=A[a]["origin"],private=H(raw(w)),
          velocity=H(raw(v)),needs=needs,updates=64,replayed=history["mode"]=="EXACT_REPLAY",continuity=history)


def serve(a):
    own = read(TMP/"ask/record.json")
    w = matrix(TMP/"evidence/private.f32",own["private"])
    for b in others(a):
        src = TMP/"incoming"/("ask-"+b)
        if not src.exists():
            continue
        req = take(src,b,"ask")
        data = raw(w[:,cols(req["groups"])])
        folder = TMP/"reply"/b
        stamp(a,"reply",folder,recipient=b,ask=req["sha256"],private=own["private"],
              groups=req["groups"],part=H(data),size=len(data))
        (folder/"part.f32").write_bytes(data)


def receive(a,req):
    parts,headers = {},{}
    for b in others(a):
        folder = TMP/"incoming"/("reply-"+b+"-"+a)
        if not folder.exists():
            continue
        r = take(folder,b,"reply")
        data = (folder/"part.f32").read_bytes()
        check(r["recipient"]==a and r["ask"]==req["sha256"] and r["groups"]==req["groups"]
              and r["part"]==H(data) and r["size"]==len(data)==T*64*4,"REPLY")
        parts[b] = torch.frombuffer(bytearray(data),dtype=torch.float32).reshape(T,64)
        check(torch.isfinite(parts[b]).all().item(),"FINITE")
        headers[b] = r
    return parts,headers


def metrics(o,w):
    _,z,k,y = o
    return r2.nll(z+k@w,y)


def proposals(w,groups,parts,rank,tune,veto,train):
    # Every comparison changes only a single 16-column part.
    own = [metrics(d,w) for d in (rank,tune,veto,train)]
    decisions = []
    for pos,group in enumerate(groups):
        sl = slice(group*16,(group+1)*16)
        delta = {b:p[:,16*pos:16*(pos+1)]-w[:,sl] for b,p in parts.items()}
        ds = {b:float(d.square().sum()) for b,d in delta.items()}
        scale = max(sum(ds.values())/max(1,len(ds)),1e-12)
        scores = {}
        for b,d in delta.items():
            test = w.clone()
            test[:,sl] += d
            gain = own[0]-metrics(rank,test)
            scores[b] = dict(gain=gain,distance_sq=ds[b],attention=math.exp(-ds[b]/scale),
                             fomo=max(0.,gain)/(math.sqrt(ds[b])+1e-12))
        for row in scores.values():
            row["priority"] = row["attention"]*row["fomo"]
        ranked = sorted((b for b,v in scores.items() if v["priority"]>0),
                        key=lambda b:(-scores[b]["priority"],b))
        decision = dict(group=group,scores=scores,donor=None,dose=0.,reason="NO_POSITIVE_DONOR",trials=[])
        if ranked:
            b = ranked[0]
            for dose in DOSES:
                trial = w.clone()
                trial[:,sl] += dose*delta[b]
                benefit = own[1]-metrics(tune,trial)
                risk = metrics(train,trial)/own[3]-1
                decision["trials"].append(dict(dose=dose,gain=benefit,risk=risk))
            ok = [r for r in decision["trials"] if r["gain"]>0 and r["risk"]<=RISK]
            decision["reason"] = "TUNE_OR_PROTECTION"
            if ok:
                best = max(ok,key=lambda r:r["gain"])
                trial = w.clone()
                trial[:,sl] += best["dose"]*delta[b]
                decision["veto_gain"] = own[2]-metrics(veto,trial)
                decision["reason"] = "VETO"
                if decision["veto_gain"]>0:
                    decision.update(donor=b,dose=best["dose"],reason="ACCEPT")
        decisions.append(decision)
    candidate = combine(w,parts,decisions,"chosen")
    gain = own[2]-metrics(veto,candidate)
    risk = metrics(train,candidate)/own[3]-1
    if gain<=0 or risk>RISK:
        for r in decisions:
            if r["donor"]:
                r.update(reason="JOINT_VETO",proposal=[r["donor"],r["dose"]],donor=None,dose=0.)
    return dict(decisions=decisions,joint_proposal_gain=gain,joint_proposal_risk=risk)


def combine(w,parts,decisions,mode):
    out = w.clone()
    for j,r in enumerate(decisions):
        sl = slice(r["group"]*16,r["group"]*16+16)
        if mode=="chosen":
            weights = {r["donor"]:r["dose"]} if r["donor"] else {}
        elif mode=="mean":
            weights = {b:1/(len(parts)+1) for b in parts}
        elif mode in ("attention","fomo"):
            mass = sum(v[mode] for v in r["scores"].values())
            weights = {b:.5*v[mode]/mass for b,v in r["scores"].items()} if mass>0 else {}
        else:
            weights = {mode:.5}
        for b,weight in weights.items():
            out[:,sl] += weight*(parts[b][:,j*16:j*16+16]-w[:,sl])
    return out

def first(model,x):
    n = x.shape[1]
    mask = torch.full((n,n),-torch.inf).triu(1)
    h = model.token(x)+model.pos(torch.arange(n))[None]
    return model.blocks.layers[0](h,src_mask=mask),mask


def adapter():
    layer = torch.nn.Linear(T,T)
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.zero_()
    return layer


def train_exit(model,a,folder):
    x,y = corpus(a,"train")
    h,_ = first(model,x)
    teacher = model(x)[0].softmax(-1)
    branch = adapter()
    opt = torch.optim.AdamW(branch.parameters(),lr=.004)
    rng = torch.Generator().manual_seed(31673)
    trace = []
    with torch.enable_grad():
        for step in range(1,49):
            ix = torch.randperm(len(x),generator=rng)[:8]
            f = h[ix]
            u = f+branch(f)
            early = model.lm_head(model.norm(u))
            skip = bool(torch.rand((),generator=rng)<.25)
            if skip:
                final = early
            else:
                z = model.blocks.layers[1](u,src_mask=torch.full((T,T),-torch.inf).triu(1))
                final = model.lm_head(model.norm(z))
            ce = losses(final,y[ix]).mean()
            aux = losses(early,y[ix]).mean()
            kl = F.kl_div(early.log_softmax(-1),teacher[ix],reduction="sum")/(T*len(ix))
            value = native.maat_guarded_step(branch,opt,early,.5*ce+.3*aux+.2*kl,step)
            trace.append([step,skip,value])
    path = folder/"exit.pt"
    torch.save(dict(adapter=branch.state_dict(),optimizer=opt.state_dict(),rng=rng.get_state()),path)
    saved = torch.load(path,map_location="cpu",weights_only=True)
    check(all(torch.equal(t,saved["adapter"][k]) for k,t in branch.state_dict().items())
          and all(int(s["step"])==48 for s in saved["optimizer"]["state"].values()),"EXIT_SAVE")
    return branch.eval(),dict(sha256=H(path.read_bytes()),trace=trace)


LENGTHS = tuple(range(16,T+1,16))


def prefix(model,x,branch,threshold,quota=None):
    h,mask = first(model,x)
    if branch is None:
        full = model.blocks.layers[1](h,src_mask=mask)
        return model.lm_head(model.norm(full[:,-1])),torch.zeros(len(x),dtype=torch.bool)
    f = h[:,-1]
    logits = model.lm_head(model.norm(f+branch(f)))
    if quota is None:
        p = logits.softmax(-1).topk(2).values
        accept = (p[:,0]-p[:,1])>=threshold
    else:
        accept = quota
    if not accept.all():
        deep = model.blocks.layers[1](h[~accept],src_mask=mask)
        logits[~accept] = model.lm_head(model.norm(deep[:,-1]))
    return logits,accept


def trials(model,pair,branch,threshold=2.,rate=None):
    x,y = pair
    outputs,flags = [],[]
    for j,n in enumerate(LENGTHS):
        quota = None
        if rate is not None:
            i = torch.arange(len(x))+j*len(x)
            quota = ((i+1)*rate).floor()>(i*rate).floor()
        z,s = prefix(model,x[:,:n],branch,threshold,quota)
        outputs.append(z)
        flags.append(s)
    return torch.cat(outputs),torch.cat(flags),torch.cat([y[:,n-1] for n in LENGTHS])


def exit_calibration(model,branch,tune,veto):
    def series(pair):
        z,_,y = trials(model,pair,None)
        early,_,_ = trials(model,pair,branch,0.)
        probs = early.softmax(-1).topk(2).values
        margin = probs[:,0]-probs[:,1]
        costs = F.cross_entropy(early,y,reduction="none")-F.cross_entropy(z,y,reduction="none")
        return margin,costs,early.argmax(1)!=z.argmax(1)
    def score(data,t):
        gap,delta,err = data
        selected = gap>=t
        return dict(threshold=t,rate=float(selected.float().mean()),cost=float((delta*selected).mean()),
                    disagreement=float((err & selected).float().mean()))
    def safe(r):
        return r["cost"]<=.002 and r["disagreement"]<=.005
    data = series(tune)
    options = [score(data,t) for t in (2.,.99,.95,.9,.8,.7,.6,.5,.4,.3,.2,.1,0.)]
    best = max(filter(safe,options),key=lambda r:r["rate"])
    guard = score(series(veto),best["threshold"])
    return dict(tune=best,veto=guard,threshold=best["threshold"] if safe(guard) else 2.,
                quota=best["rate"] if safe(guard) else 0.)


def choose(model,a):
    req = read(TMP/"ask/record.json")
    folder = TMP/"evidence"
    w = matrix(folder/"private.f32",req["private"])
    parts,headers = receive(a,req)
    rank,tune,veto,train = [corpus(a,s) for s in ("rank","tune","veto","train")]
    decision = proposals(w,req["groups"],parts,*(r2.observe(model,p) for p in (rank,tune,veto,train)))
    branch,trace = train_exit(model,a,folder)
    policy = exit_calibration(model,branch,tune,veto)
    chosen = combine(w,parts,decision["decisions"],"chosen")
    lock = save(folder/"policy.json",request=req,replies=headers,policy=decision,
                chosen=H(raw(chosen)),exit_policy=policy,exit_training=trace,locked=time.time_ns())
    print("ATLAS_LOCK",a,lock["sha256"],policy,
          [(r["group"],r["donor"],r["dose"],r["reason"]) for r in decision["decisions"]])


def benchmark(model,pair,branch,policy):
    threshold = policy["threshold"]
    variants = {"dense":(None,), "raw_early":(adapter(),0.), "trained_early":(branch,0.),
                "fixed":(branch,2.,policy["quota"]),
                "adaptive":(branch,threshold) if threshold<=1 else (None,)}
    baseline = trials(model,pair,None)[0]
    results = {}
    for key,args in variants.items():
        pred,exits,y = trials(model,pair,*args)
        check(torch.isfinite(pred).all().item(),"EXIT_FINITE")
        results[key] = dict(nll=float(F.cross_entropy(pred,y)),count=len(y),skips=int(exits.sum()),
                            disagreements=int((pred.argmax(1)!=baseline.argmax(1)).sum()),times=[])
    keys = list(variants)
    for i in range(5):
        for key in keys[i:]+keys[:i]:
            start = time.process_time_ns()
            trials(model,pair,*variants[key])
            results[key]["times"].append(time.process_time_ns()-start)
    for r in results.values():
        r["median_ns"] = statistics.median(r["times"])
    return results


def combined(model,pair,branch,threshold,memory):
    # Same 512 target positions as the early-exit benchmark.
    x,y = pair
    outputs = []
    for n in LENGTHS:
        h,mask = first(model,x[:,:n])
        f = h[:,-1]
        u = f+branch(f)
        p = model.lm_head(model.norm(u)).softmax(-1).topk(2).values
        deep = p[:,0]-p[:,1]<threshold
        if deep.any():
            u[deep] = model.blocks.layers[1](h[deep],src_mask=mask)[:,-1]
        key = model.norm(u)
        outputs.append(model.lm_head(key)+F.normalize(key,dim=-1)@memory)
    targets = torch.cat([y[:,n-1] for n in LENGTHS])
    return float(F.cross_entropy(torch.cat(outputs),targets))


def audit(model):
    OUT.mkdir(parents=True,exist_ok=False)
    locks,weights,adapters,results = {},{},{},{}
    seen = set()
    for a in A:
        folder = Path("incoming")/("evidence-"+a)
        lock = read(folder/"policy.json")
        req = lock["request"]
        admit(req,a,"ask",req["issued"],seen)
        check(req["origin"]==A[a]["origin"],"OWNER")
        locks[a] = lock
        weights[a] = matrix(folder/"private.f32",req["private"])
        matrix(folder/"velocity.f32",req["velocity"])
        path = folder/"exit.pt"
        check(path.stat().st_size<2**20 and H(path.read_bytes())==lock["exit_training"]["sha256"],"ADAPTER")
        adapters[a] = adapter()
        adapters[a].load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["adapter"])
        for filename in ("private.f32","velocity.f32","exit.pt","policy.json"):
            src = (folder/filename).read_bytes()
            target = OUT/(a+"-"+filename)
            target.write_bytes(src)
            check(src==target.read_bytes(),"PERSIST")
    hosts = {v["request"]["host"] for v in locks.values()}
    check(len(hosts)==3 and HOST not in hosts, "DISTINCT_HOSTS")
    for a,lock in locks.items():
        req = lock["request"]
        parts = {}
        for b,reply in lock["replies"].items():
            check(b in others(a),"SENDER")
            admit(reply,b,"reply",reply["issued"],seen)
            expected = locks[b]["request"]
            col = weights[b][:,cols(req["groups"])]
            check(reply["private"]==expected["private"] and reply["host"]==expected["host"]
                  and reply["ask"]==req["sha256"] and reply["recipient"]==a
                  and reply["groups"]==req["groups"] and H(raw(col))==reply["part"],"DONOR")
            parts[b] = col
        decisions = lock["policy"]["decisions"]
        w = weights[a]
        arms = {m:combine(w,parts,decisions,m) for m in ("chosen","mean","fomo","attention",*parts)}
        check(H(raw(arms["chosen"]))==lock["chosen"], "CHOICE")
        arms["private"] = w
        arms["full_mean"] = sum(weights.values())/len(weights)
        pair = corpus(a,"exam")
        obs = r2.observe(model,pair)
        base = r2.nll(obs[1],obs[-1])
        scores = {name:metrics(obs,current) for name,current in arms.items()}
        scores["dense"] = base
        eval_exit = benchmark(model,pair,adapters[a],lock["exit_policy"])
        selected = [r for r in decisions if r["dose"]>0]
        results[a] = dict(policy=lock["sha256"],request=req,reply_count=len(parts),
                          decisions=decisions,accepted=len(selected),exam_tokens=pair[1].numel(),
                          held_nll=scores,exit=eval_exit,exit_policy=lock["exit_policy"],
                          target_sha256=H(raw(pair[1])),
                          private_prefix_nll=combined(model,pair,adapters[a],2.,w),
                          selected_prefix_nll=combined(model,pair,adapters[a],2.,arms["chosen"]),
                          combined_prefix_nll=combined(model,pair,adapters[a],lock["exit_policy"]["threshold"],arms["chosen"]))
        print("ATLAS_EXAM",a,scores,eval_exit,flush=True)
    count = sum(v["reply_count"] for v in results.values())
    save(OUT/"result.json",schema="janus.atlas.personal.r3.result",agents=results,run=RUN,commit=COMMIT,
         protocol=digest(P),parent=P["seal"],distinct_peers=len(hosts),validated_replies=count,
         status="HISTORICAL_COMPLETE" if count==6 else "PARTIAL_DONORS_HOLD",
         independent_exam=False,production_promotion=False,gs_delta=0)


@torch.no_grad()
def main(mode,a=None):
    check(os.environ["GITHUB_REPOSITORY"]==swarm.SOURCE and os.environ["GITHUB_REF"]=="refs/heads/main"
          and os.environ["GITHUB_RUN_ATTEMPT"]=="1" and (a in A or mode=="audit"), "SCOPE")
    manifest = json.loads(Path("scout_swarm/SCOUT_SWARM_MANIFEST-v1.json").read_bytes())
    eligible = {item["id"]:item["target_repo"] for item in manifest["agents"]}
    check(all(eligible[k]=="Hawkar-usls/"+v["repo"] for k,v in A.items()), "MANIFEST")
    check(len({v["blob"] for row in A.values() for v in row["documents"].values()})==15, "OVERLAP")
    continuity.configure()
    scout.OUT.mkdir(parents=True,exist_ok=True)
    if mode=="serve":
        serve(a)
        return
    model,_ = native.load_checkpoint(scout.PARENT,expected_sha256=P["checkpoint"])
    model.eval()
    if mode=="replay":
        if os.environ["ATLAS_PROFILE"]=="native_frozen":
            model.requires_grad_(False)
        inherit(model,a,os.environ["ATLAS_PROFILE"])
        return
    check(r1.arcus.plan_context(T,list(LENGTHS),attention_pairs=T*T,
          checkpoint_limit=model.config.context_length)["chosen"]==T,"ARCUS")
    if mode=="prepare":
        prepare(model,a)
    elif mode=="choose":
        model.requires_grad_(False)
        choose(model,a)
    elif mode=="audit":
        audit(model)
    else:
        raise ValueError("MODE")
    check(continuity.filehash(scout.PARENT)==P["checkpoint"], "BASE")


if __name__=="__main__":
    main(*sys.argv[1:])
