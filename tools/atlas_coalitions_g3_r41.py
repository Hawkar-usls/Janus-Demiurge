"""Third generation: measured R3 donor rules as an optional prior."""
import json
import os
from pathlib import Path
import sys

import torch
from tools import atlas_coalitions_r4 as co
from tools.atlas_coalitions_r4 import (
    A, GROUPS, GEN, RUN, COMMIT, DEST, T, WIDTH, prev, read, save, check, digest, H, raw,
    matrix, peers, continuity, native, scout, swarm, verified,
)

S = json.loads(Path("protocol/ATLAS_COALITIONS_G3_R41.json").read_bytes())
ARMS = ("cold","history","bounded_cold","bounded_history")
REMOVED = {}


def take(model,a,stage,seen):
    doc = S["documents"][a][stage]
    group = "exam" if stage.startswith("exam") else "fit"
    f = Path("sources")/group/a/doc["path"]
    check(not f.is_symlink() and f.is_file(), "PATH")
    data = f.read_bytes()
    check(len(data)==doc["size"] and co.hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()==doc["blob"], "DOCUMENT")
    stream = torch.tensor(list(scout.corpus.scrub(data.decode()).encode()),dtype=torch.long)
    x,y = (v.clone() for v in co.r1.batches(stream,S["windows"][stage],spread=True))
    ids = [H(raw(r)) for r in y]
    if stage.startswith("exam") and (len(set(ids))!=len(ids) or seen.intersection(ids)):
        # Replace only repeated windows, on the same 128-byte grid. No prediction read.
        grid = stream.unfold(0,T+1,T)
        reserved = set(ids)|seen
        accepted = set()
        removed = []
        for i,h in enumerate(ids):
            if h in seen or h in accepted:
                for j,row in enumerate(grid):
                    alt = H(raw(row[1:]))
                    if alt in reserved:
                        continue
                    reserved.add(alt)
                    removed.append(dict(index=i,prior=h,replacement=alt,grid=j))
                    x[i] = row[:-1]
                    y[i] = row[1:]
                    ids[i] = alt
                    break
            accepted.add(ids[i])
        REMOVED[a+"/"+stage] = removed
    check(len(set(ids))==len(ids) and not seen.intersection(ids)
          and ids==[H(raw(row)) for row in y] and torch.equal(x[:,1:],y[:,:-1]),"TARGET_REUSE")
    seen.update(ids)
    _,z,k,_ = co.r2.observe(model,(x,y))
    return x,z,k,y


def ancestral(a,b):
    old = read(prev.OUT.parent/co.P["run"]/"result.json")
    check(old["sha256"]==co.P["seal"],"R3")
    entry = old["agents"][a]
    winners = [r for r in entry["decisions"] if r["donor"] and r["dose"]>0]
    gain = entry["held_nll"]["private"]-entry["held_nll"]["chosen"]
    if len(winners)!=1 or winners[0]["donor"]!=b or gain<=0:
        return None,None
    row = winners[0]
    m = torch.zeros(T,WIDTH)
    start = 16*row["group"]
    m[:,start:start+16] = row["dose"]
    return m,dict(donor=b,group=row["group"],dose=row["dose"],past_gain=gain)


def bid(a,w,obs,assets,arm):
    chosen,mixed,options = {},{},{}
    for b in peers(a):
        m = matrix(DEST/assets[b]["file"],assets[b]["mask"])
        rivals = {"ALA":m,"HALF":torch.full_like(m,.5)}
        archived,meta = ancestral(a,b)
        if arm.endswith("history") and meta:
            rivals["R3"] = archived
        scales = {}
        if arm.startswith("bounded"):
            protected = co.error(obs["local"],w[a]).double().mean().item()
            for k,m in list(rivals.items()):
                for dose in (1.,.5,.3,*reversed(prev.agape.DOSES)):
                    candidate = w[a]+(dose*m)*(w[b]-w[a])
                    risk = float(co.error(obs["local"],candidate).double().mean())/protected-1
                    if risk<=prev.RISK:
                        scales[k] = dict(scale=dose,risk=risk)
                        rivals[k] = m*dose
                        break
                check(k in scales,"NO_SAFE_DOSE")
        choices = {k:w[a]+v*(w[b]-w[a]) for k,v in rivals.items()}
        costs = {k:float(co.error(obs["defer"],v).double().mean()) for k,v in choices.items()}
        best = min(costs,key=costs.get)
        name = f"{arm}-{a}-from-{b}.f32"
        chosen[b] = dict(file=name,mask=co.persist(name,rivals[best]),method=best,scales=scales,
                         prior=meta if arm.endswith("history") else None,costs=costs)
        mixed[b] = choices[best]
    panels = co.fit_gains(obs["defer"],w[a],mixed,{})
    base = {k:co.error(obs[k],w[a]).double() for k in ("form","local")}
    for g in GROUPS:
        if a not in g:
            continue
        choices = {"SOLO":[a]*co.N,"CONTEXT":co.decide(a,g,panels)}
        for b in g:
            if b!=a:
                choices[b] = [b]*co.N
        rows = {}
        for name,lookup in choices.items():
            e,idx,_,_ = co.route(obs["form"],a,w[a],mixed,lookup)
            tr = co.route(obs["local"],a,w[a],mixed,lookup)[0]
            gain = float((base["form"]-e.double()).mean())
            risk = float(tr.double().mean()/base["local"].mean()-1)
            rows[name] = dict(gain=gain,risk=risk,consulted=int((idx!=0).sum()))
        best = max((k for k,r in rows.items() if r["risk"]<=prev.RISK),key=lambda k:rows[k]["gain"])
        options[co.key(g)] = dict(**rows[best],eligible=len(g)==1 or rows[best]["gain"]>0,
                                  lookup=choices[best],selected=best,candidates=rows)
    return dict(assets=chosen,bids=options,panels=panels)


def plan(model):
    old = co.ROOT.parent/S["g2_run"]/"g2"
    result,lock = read(old/"result.json"),read(old/"plan.json")
    check(result["sha256"]==S["g2_seal"] and result["plan"]==lock["sha256"]
          and result["protocol"]==digest(co.P) and result["generation"]==2,"G2_PARENT")
    seen = set(result["target_hashes"])
    DEST.mkdir(parents=True,exist_ok=False)
    w,docs,states,assets = {},{},{},{}
    for a in A:
        docs[a] = {s:take(model,a,s,seen) for s in ("local","ala","defer","form")}
        w[a],states[a] = co.private_update(a,old,lock["states"][a],docs[a]["local"])
    for a in A:
        assets[a] = {b:co.adapt(a,b,w[a],w[b],docs[a]["ala"],"base",None)[1] for b in peers(a)}
    arms = {}
    for arm in ARMS:
        bids = {a:bid(a,w,docs[a],assets[a],arm) for a in A}
        arms[arm] = dict(bids=bids,formation=co.assemble(bids))
        print("COALITION",GEN,arm,arms[arm]["formation"]["chosen"],flush=True)
    save(DEST/"plan.json",generation=GEN,run=RUN,commit=COMMIT,protocol=digest(S),states=states,
         parent=result["sha256"],r3=co.P["seal"],arms=arms,ala=assets,target_hashes=sorted(seen))


def exam(model):
    lock = read(DEST/"plan.json")
    check(lock["protocol"]==digest(S) and lock["run"]==RUN and lock["commit"]==COMMIT,"LOCK")
    w = {a:matrix(DEST/(a+"-private.f32"),lock["states"][a]["private"]) for a in A}
    seen = set(lock["target_hashes"])
    docs = {a:[take(model,a,s,seen) for s in ("exam1","exam2")] for a in A}
    reports = {}
    for arm in ARMS:
        outcomes,history = {},{}
        for a in A:
            outcomes[a],history[a] = co.assess(a,lock,w,docs[a],arm)
            outcomes[a]["paired_gain"] = sum(row["actual_gain"] for row in history[a].values())
        reports[arm] = dict(outcomes=outcomes,history=history)
        print("HELD",GEN,arm,json.dumps({a:[v["team"],v["called"],v["paired_gain"]] for a,v in outcomes.items()}),flush=True)
    effect = {a:reports["history"]["outcomes"][a]["paired_gain"]-reports["cold"]["outcomes"][a]["paired_gain"] for a in A}
    bounded_effect = {a:reports["bounded_history"]["outcomes"][a]["paired_gain"]-reports["bounded_cold"]["outcomes"][a]["paired_gain"] for a in A}
    save(DEST/"result.json",removed=REMOVED,bounded_inheritance_gain=bounded_effect,generation=GEN,plan=lock["sha256"],commit=COMMIT,run=RUN,protocol=digest(S),
         reports=reports,experience=reports["bounded_history"]["history"],inheritance_gain=effect,
         target_hashes=sorted(seen),independent_exam=False,production_promotion=False,gs_delta=0)


@torch.no_grad()
def main(mode):
    check(GEN==3 and os.environ["GITHUB_REPOSITORY"]==swarm.SOURCE and os.environ["GITHUB_REF"]=="refs/heads/main"
          and os.environ["GITHUB_RUN_ATTEMPT"]=="1","SCOPE")
    files = [r["blob"] for a in A for r in S["documents"][a].values()]
    files += [r["blob"] for a in A for d in co.P["agents"][a]["docs"] for r in d.values()]
    files += [r["blob"] for a in A for r in prev.A[a]["documents"].values()]
    check(len(set(files))==len(files)==69,"OVERLAP")
    continuity.configure()
    model,_ = native.load_checkpoint(scout.PARENT,expected_sha256=co.P["checkpoint"])
    model.eval().requires_grad_(False)
    {"plan":plan,"exam":exam}[mode](model)
    check(continuity.filehash(scout.PARENT)==co.P["checkpoint"],"BASE")


if __name__=="__main__":
    main(sys.argv[1])
