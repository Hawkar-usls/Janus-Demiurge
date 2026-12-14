"""Two-generation historical test of directed help on real JANUS documents."""
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import resource
import statistics
import sys
import time

import torch
from tools import atlas_personal_r3 as prev
from tools import atlas_kenshi_specialist_archive_r1 as kenshi
from tools import temporal_allocation_original_akinator_r32 as inquiry
from tools.atlas_personal_r3 import (
    T, WIDTH, H, check, continuity, digest, losses, native, scout, swarm, verified,
    read, save, raw, RUN, COMMIT, r1, r2, matrix, agape,
)

P = json.loads(Path("protocol/ATLAS_COALITIONS_R4.json").read_bytes())
A = tuple(P["agents"])
GEN = int(os.environ["GENERATION"])
ROOT = Path("demiurge/conductor/state/EXTERNAL_EVOLUTION_COALITIONS_R4")/RUN
DEST = ROOT/f"g{GEN}"
PRE = ROOT/"g1"
ARMS = ("history","cold") if GEN==2 else ("cold",)
N = 68
GROUPS = [tuple(g) for i in (1,2,3) for g in itertools.combinations(A,i)]
PARTITIONS = [[(a,) for a in A], [A]]+[[g,tuple(a for a in A if a not in g)] for g in GROUPS if len(g)==2]


def peers(a):
    return [b for b in A if b!=a]


def key(g):
    return "+".join(g)


def src(a,stage):
    return P["agents"][a]["docs"][GEN-1][stage]


def document(a,stage):
    q = src(a,stage)
    base = "exam" if stage.startswith("exam") else "fit"
    path = Path("sources")/base/a/q["path"]
    check(path.is_file() and not path.is_symlink(),"DOCUMENT")
    b = path.read_bytes()
    check(len(b)==q["size"] and hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()==q["blob"],"BLOB")
    data = scout.corpus.scrub(b.decode("utf8",errors="replace")).encode()
    return r1.batches(torch.tensor(list(data),dtype=torch.long),P["windows"][stage],spread=True)


def collect(model,a,stage,seen):
    x,y = document(a,stage)
    ids = [H(raw(row)) for row in y]
    check(not seen.intersection(ids) and len(set(ids))==len(ids),"TARGET_OVERLAP")
    seen.update(ids)
    _,z,k,_ = r2.observe(model,(x,y))
    return x,z,k,y


def persist(name,t):
    check(t.shape==(T,WIDTH) and torch.isfinite(t).all().item(),"TENSOR")
    data = raw(t)
    f = DEST/name
    with f.open("xb") as out:
        out.write(data)
    check(torch.equal(matrix(f,H(data)),t),"READBACK")
    return H(data)


def load_parent():
    if GEN==1:
        folder = prev.OUT.parent/P["run"]
        old = read(folder/"result.json")
        check(old["sha256"]==P["seal"] and old["run"]==P["run"] and old["validated_replies"]==6,"R3")
        entries = {a:old["agents"][a]["request"] for a in A}
        check(old["validated_replies"]==6 and all(verified(v) and v["sender"]==a and
              v["base"]==P["checkpoint"] for a,v in entries.items()),"PARENT")
        return folder,old["sha256"],entries,{},set()
    old = read(PRE/"result.json")
    lock = read(PRE/"plan.json")
    check(old["run"]==RUN and old["commit"]==COMMIT and old["generation"]==1
          and old["plan"]==lock["sha256"] and lock["parent"]==P["seal"]
          and old["protocol"]==digest(P) and old["production_promotion"] is False,"G1")
    check(old["host"]!=prev.HOST,"SAME_BOOT")
    return PRE,old["sha256"],lock["states"],old["experience"],set(old["target_hashes"])


def private_update(a,parent,entry,obs):
    w = matrix(parent/(a+"-private.f32"),entry["private"])
    v = matrix(parent/(a+"-velocity.f32"),entry["velocity"])
    _,z,k,y = obs
    next_w,next_v = r1.update(w,v,k,r1.targets(z,y))
    check(not torch.equal(w,next_w),"NO_STEP")
    return next_w,dict(previous_private=entry["private"],previous_velocity=entry["velocity"],
               private=persist(a+"-private.f32",next_w),velocity=persist(a+"-velocity.f32",next_v),
               updates=len(y))


def error(obs,w):
    _,z,k,y = obs
    return losses(z+k@w,y)


def adapt(a,b,w,d,obs,arm,prior):
    warm = bool(prior and prior["used"]>0 and prior["actual_gain"]>0)
    initial = matrix(PRE/prior["file"],prior["mask"]) if warm else torch.full_like(w,.5)
    check(bool(((initial>=0)&(initial<=1)).all()),"MASK")
    diff = d-w
    before = float(error(obs,w+initial*diff).mean())
    with torch.enable_grad():
        m = torch.nn.Parameter(initial.clone())
        opt = torch.optim.Adam([m],lr=.04)
        for _ in range(16):
            opt.zero_grad(set_to_none=True)
            loss = error(obs,w+m*diff).mean()
            loss.backward()
            check(torch.isfinite(loss).item() and torch.isfinite(m.grad).all().item(),"ALA_NUMERIC")
            opt.step()
            with torch.no_grad():
                m.clamp_(0,1)
    name = f"{arm}-{a}-from-{b}.f32"
    result = w+m.detach()*diff
    return result,dict(mask=persist(name,m.detach()),file=name,warm_start=warm,
                       mean=float(m.detach().mean()),before=before,after=float(error(obs,result).mean()),
                       inherited=prior["mask"] if warm else None)


def contexts(obs,w):
    x,z,k,_ = obs
    conf = (z+k@w).softmax(-1).amax(-1)
    return (x//16)*4+(conf*4).long().clamp(max=3)


def fit_gains(obs,w,adapted,prior):
    ctx = contexts(obs,w)
    own = error(obs,w)
    estimates = {}
    for b,v in adapted.items():
        gain = own-error(obs,v)
        panels = []
        for j in range(3):
            ix = ctx[j::3].flatten()
            y = gain[j::3].flatten().double()
            count = torch.bincount(ix,minlength=N).double()
            sums = torch.bincount(ix,weights=y,minlength=N)
            if b in prior:
                n = torch.tensor(prior[b]["counts"],dtype=torch.float64)
                credit = torch.tensor(prior[b]["sums"],dtype=torch.float64)
                extra = .5*n.clamp(max=16)
                sums += extra*(credit/n.clamp(min=1))
                count += extra
            panels.append(((sums+16*y.mean())/(count+16)).tolist())
        estimates[b] = panels
    return estimates


def decide(a,g,panels):
    if len(g)==1:
        return [a]*N
    # Legacy AKINATOR's three labels are positional slots only. No LoRA or semantic labels.
    slots = ("EVAL","CLOCK","CORPUS")
    mapping = dict(zip(slots,[a]+peers(a)))
    cal = dict(letter_offsets=dict(A=0.,B=0.,C=0.),prior_receipts=[])
    result = []
    for i in range(N):
        trials = []
        for j in range(3):
            scores = {s:(0. if b==a else panels[b][j][i]*10000 if b in g else -1000.)
                      for s,b in mapping.items()}
            trials.append(dict(scores=scores,order=slots[j:]+slots[:j],selected=max(scores,key=scores.get)))
        winner,_ = inquiry.consensus(trials,cal)
        who = mapping.get(winner,a)
        check(who in g,"CROSS_TEAM")
        result.append(who)
    return result


def route(obs,a,w,adapted,lookup):
    c = contexts(obs,w)
    ordered = [a]+peers(a)
    idx = torch.tensor([ordered.index(x) for x in lookup])[c]
    e = torch.stack([error(obs,w)]+[error(obs,adapted[b]) for b in peers(a)],dim=-1)
    actual = e.gather(2,idx.unsqueeze(-1)).squeeze(-1)
    return actual,idx,c,e


def offer(a,weights,docs,arm,history):
    w = weights[a]
    prior = history.get(a,{}) if arm=="history" else {}
    assets,adapted = {},{}
    for b in peers(a):
        adapted[b],assets[b] = adapt(a,b,w,weights[b],docs["ala"],arm,prior.get(b))
    panels = fit_gains(docs["defer"],w,adapted,prior)
    solo = float(error(docs["form"],w).mean())
    protected = float(error(docs["local"],w).mean())
    bids = {}
    for g in GROUPS:
        if a not in g:
            continue
        lookup = decide(a,g,panels)
        e,idx,_,_ = route(docs["form"],a,w,adapted,lookup)
        tr = route(docs["local"],a,w,adapted,lookup)[0]
        gain = solo-float(e.mean())
        risk = float(tr.mean())/protected-1
        bids[key(g)] = dict(gain=gain,risk=risk,eligible=len(g)==1 or (gain>0 and risk<=prev.RISK),
                            consulted=int((idx!=0).sum()),lookup=lookup)
    return dict(assets=assets,bids=bids,panels=panels,private_form=solo,
                inherited_observations={b:prior[b]["used"] for b in prior})


def assemble(bids):
    def profile(g):
        return {a:bids[a]["bids"][key(g)] for a in g}
    allowed = [g for g in GROUPS if all(q["eligible"] for q in profile(g).values())]
    rows = []
    for teams in PARTITIONS:
        values = {a:r["gain"] for g in teams for a,r in profile(g).items()}
        blocks = [key(g) for g in allowed if all(v["gain"]>values[a]+1e-12 for a,v in profile(g).items())]
        eligible = all(g in allowed for g in teams)
        rows.append(dict(id="|".join(map(key,teams)),teams=teams,utility=values,
                    eligible=eligible,blocking=blocks,stable=eligible and not blocks,
                    cell="STABLE" if eligible and not blocks else "OTHER",quality=math.fsum(values.values())))
    # Reuse KENSHI selection after choosing the least-connected exact tie.
    stable = [r for r in rows if r["stable"]]
    if stable:
        max_gain = max(r["quality"] for r in stable)
        best = [r for r in stable if r["quality"]==max_gain]
        smallest = max(len(r["teams"]) for r in best)
        selected = kenshi.elites([r for r in best if len(r["teams"])==smallest])["STABLE"]
    else:
        selected = rows[0]
    return dict(all_partitions=rows,chosen=selected,stable_count=len(stable))


def plan(model):
    folder,parent,entries,history,seen = load_parent()
    DEST.mkdir(parents=True,exist_ok=False)
    data,states,weights = {},{},{}
    for a in A:
        data[a] = {s:collect(model,a,s,seen) for s in ("local","ala","defer","form")}
        weights[a],states[a] = private_update(a,folder,entries[a],data[a]["local"])
    arms = {}
    for arm in ARMS:
        bids = {a:offer(a,weights,data[a],arm,history) for a in A}
        teams = assemble(bids)
        arms[arm] = dict(bids=bids,formation=teams)
        print("COALITION",GEN,arm,teams["chosen"],flush=True)
    save(DEST/"plan.json",schema="janus.cooperation.plan.r4",generation=GEN,run=RUN,commit=COMMIT,
         protocol=digest(P),host=prev.HOST,parent=parent,states=states,arms=arms,target_hashes=sorted(seen))

def assess(a,lock,weights,docs,arm):
    bids = lock["arms"][arm]["bids"][a]
    team = next(g for g in lock["arms"][arm]["formation"]["chosen"]["teams"] if a in g)
    w = weights[a]
    adapted,experience = {},{}
    for b in peers(a):
        s = bids["assets"][b]
        m = matrix(DEST/s["file"],s["mask"])
        adapted[b] = w+m*(weights[b]-w)
        experience[b] = dict(mask=s["mask"],file=s["file"],counts=[0]*N,sums=[0.]*N,used=0)
    lookup = bids["bids"][key(team)]["lookup"]
    results = []
    for obs in docs:
        actual,idx,c,e = route(obs,a,w,adapted,lookup)
        own = e[:,:,0]
        scores = dict(private=float(own.mean()),selected=float(actual.mean()),
                      equal=float(error(obs,sum(weights.values())/len(weights)).mean()),
                      all_adapted=float(error(obs,(sum(adapted.values())+w)/3).mean()))
        for i,b in enumerate(peers(a),1):
            mask = idx==i
            exp = experience[b]
            bins = c[mask]
            credit = (own-actual)[mask].double()
            exp["used"] += int(mask.sum())
            cnt = torch.bincount(bins,minlength=N)
            sums = torch.bincount(bins,weights=credit,minlength=N)
            exp["counts"] = [x+int(y) for x,y in zip(exp["counts"],cnt)]
            exp["sums"] = [x+float(y) for x,y in zip(exp["sums"],sums)]
            scores["raw_"+b] = float(error(obs,weights[b]).mean())
            scores["adapted_"+b] = float(e[:,:,i].mean())
        cf = {k:float(route(obs,a,w,adapted,r["lookup"])[0].mean()) for k,r in bids["bids"].items()}
        results.append(dict(nll=scores,coalitions=cf,targets=actual.numel(),assisted=int((idx>0).sum())))
    total = sum(r["targets"] for r in results)
    means = {k:statistics.mean(r["nll"][k] for r in results) for k in results[0]["nll"]}
    for b,exp in experience.items():
        exp["actual_gain"] = math.fsum(exp["sums"])/total
        exp["accepted_for_warm_start"] = exp["used"]>0 and exp["actual_gain"]>0
        check(exp["used"]==sum(exp["counts"]) and (b in team or exp["used"]==0),"CREDIT")
    check(abs(math.fsum(v["actual_gain"] for v in experience.values())-
              (means["private"]-means["selected"]))<1e-6,"ATTRIBUTION")
    return dict(team=team,documents=results,mean_nll=means,called=sum(v["used"] for v in experience.values()),
                tokens=total,private_gain=means["private"]-means["selected"]),experience


def exam(model):
    lock = read(DEST/"plan.json")
    check(lock["protocol"]==digest(P) and lock["commit"]==COMMIT and lock["run"]==RUN
          and lock["generation"]==GEN and lock["host"]==prev.HOST,"PLAN")
    weights = {}
    for a in A:
        state = lock["states"][a]
        weights[a] = matrix(DEST/(a+"-private.f32"),state["private"])
        matrix(DEST/(a+"-velocity.f32"),state["velocity"])
    seen = set(lock["target_hashes"])
    docs = {a:[collect(model,a,s,seen) for s in ("exam1","exam2")] for a in A}
    reports = {}
    for arm in ARMS:
        outcomes,history = {},{}
        for a in A:
            outcomes[a],history[a] = assess(a,lock,weights,docs[a],arm)
        reports[arm] = dict(outcomes=outcomes,history=history)
        print("HELD",GEN,arm,json.dumps({a:[v["team"],v["called"],v["private_gain"]] for a,v in outcomes.items()}),flush=True)
    effect = {}
    if GEN==2:
        for a in A:
            cold,warm = (reports[k]["outcomes"][a] for k in ("cold","history"))
            check(cold["mean_nll"]["private"]==warm["mean_nll"]["private"],"PAIR")
            effect[a] = cold["mean_nll"]["selected"]-warm["mean_nll"]["selected"]
    check(read(DEST/"plan.json")==lock,"POLICY_MUTATION")
    save(DEST/"result.json",schema="janus.cooperation.exam.r4",plan=lock["sha256"],generation=GEN,
         commit=COMMIT,run=RUN,host=prev.HOST,protocol=digest(P),experience=reports[ARMS[0]]["history"],
         reports=reports,inheritance_gain=effect,target_hashes=sorted(seen),cpu_s=time.process_time(),
         rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,gs_delta=0,
         production_promotion=False,independent_exam=False)


@torch.no_grad()
def main(mode):
    check(GEN in (1,2) and os.environ["GITHUB_REPOSITORY"]==swarm.SOURCE and
          os.environ["GITHUB_REF"]=="refs/heads/main" and os.environ["GITHUB_RUN_ATTEMPT"]=="1","SCOPE")
    check(tuple(prev.A)==A and tuple(agape.DOSES)==(0.,.05,.15) and prev.RISK==.0005,"AGAPE")
    board = json.loads(Path("scout_swarm/orchestrator/KENSHI_SWARM_BLACKBOARD-v1.json").read_bytes())
    check(board["status"]=="ACTIVE" and board["mapping"]["SCOUT_IDENTITY"]=="LOCAL_AGENT_IDENTITY",
          "BLACKBOARD")
    check(P["checkpoint"]==prev.P["checkpoint"] and all(P["agents"][a]["repo"]==prev.A[a]["repo"]
          and P["agents"][a]["ref"]==prev.A[a]["ref"] for a in A),"ROLE")
    used = [s["blob"] for a in A for d in P["agents"][a]["docs"] for s in d.values()]
    used += [s["blob"] for a in A for s in prev.A[a]["documents"].values()]
    check(len(set(used))==len(used)==51,"DOCUMENT_REUSE")
    continuity.configure()
    model,_ = native.load_checkpoint(scout.PARENT,expected_sha256=P["checkpoint"])
    model.eval().requires_grad_(False)
    if mode=="plan":
        plan(model)
    elif mode=="exam":
        exam(model)
    else:
        raise ValueError("MODE")
    check(continuity.filehash(scout.PARENT)==P["checkpoint"],"CANONICAL")


if __name__=="__main__":
    main(sys.argv[1])
