"""G4: hereditary cooperation, paired cold and donor-permuted controls."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import torch
from tools import atlas_coalitions_r4 as co
from tools import atlas_coalitions_g3_r41 as g3

S=json.loads(Path("protocol/ATLAS_COALITIONS_G4_R42.json").read_bytes())
A,DEST=co.A,co.DEST
ARMS=tuple(S["arms"])
PARENT=co.ROOT.parent/S["parent_run"]/"g3"
co.PRE=PARENT
REMOVED={}

def parent():
    old,lock=co.read(PARENT/"result.json"),co.read(PARENT/"plan.json")
    co.check(old["sha256"]==S["parent_seal"] and old["plan"]==lock["sha256"]
             and old["generation"]==3 and old["run"]==S["parent_run"]
             and old["production_promotion"] is False,"G3_PARENT")
    for a in A:
        for k in ("private","velocity"):
            co.matrix(PARENT/(a+"-"+k+".f32"),lock["states"][a][k])
        for b,h in old["experience"][a].items():
            co.matrix(PARENT/h["file"],h["mask"])
            co.check(h["used"]==sum(h["counts"]) and len(h["counts"])==co.N
                     and len(h["sums"])==co.N,"G3_CREDIT")
    return old,lock

def take(model,a,stage,seen):
    d=S["documents"][a][stage]
    f=Path("sources")/("exam" if stage.startswith("exam") else "fit")/a/d["path"]
    co.check(f.is_file() and not f.is_symlink(),"FILE")
    data=f.read_bytes()
    co.check(len(data)==d["size"] and hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()==d["blob"],"BLOB")
    stream=torch.tensor(list(co.scout.corpus.scrub(data.decode("utf-8",errors="replace")).encode()),dtype=torch.long)
    n=S["windows"][stage]
    x,y=(v.clone() for v in co.r1.batches(stream,n,spread=True))
    ids=[co.H(co.raw(row)) for row in y]
    reserved=set(ids)|seen
    accepted=set()
    replacements=[]
    grid=stream.unfold(0,co.T+1,co.T)
    for i,h in enumerate(ids):
        if h in seen or h in accepted:
            for j,row in enumerate(grid):
                alt=co.H(co.raw(row[1:]))
                if alt in reserved: continue
                reserved.add(alt)
                x[i],y[i]=row[:-1],row[1:]
                ids[i]=alt
                replacements.append(dict(index=i,prior=h,replacement=alt,grid=j))
                break
        accepted.add(ids[i])
    co.check(len(set(ids))==len(ids)==n and not seen.intersection(ids)
             and ids==[co.H(co.raw(row)) for row in y]
             and torch.equal(x[:,1:],y[:,:-1]),"TARGET_REUSE")
    if replacements: REMOVED[a+"/"+stage]=replacements
    seen.update(ids)
    _,z,k,_=co.r2.observe(model,(x,y))
    return x,z,k,y

def priors(a,arm,old):
    peers=co.peers(a)
    if arm=="bounded_cold": return {}
    mapping=peers if arm=="bounded_history" else list(reversed(peers))
    return {b:dict(old["experience"][a][p],original_donor=p) for b,p in zip(peers,mapping)
            if old["experience"][a][p]["accepted_for_warm_start"]
            and old["experience"][a][p]["actual_gain"]>0
            and old["experience"][a][p]["used"]>0}

def offer(a,w,obs,arm,old):
    prior=priors(a,arm,old)
    assets,mixed,options={}, {}, {}
    protected=float(co.error(obs["local"],w[a]).double().mean())
    for b in co.peers(a):
        _,fit=co.adapt(a,b,w[a],w[b],obs["ala"],"fit_"+arm,prior.get(b))
        mask=co.matrix(DEST/fit["file"],fit["mask"])
        candidates={"ALA":mask,"HALF":torch.full_like(mask,.5)}
        projected={}
        for key,m in candidates.items():
            for dose in (1.,.5,.3,.15,.05,0.):
                candidate=w[a]+dose*m*(w[b]-w[a])
                risk=float(co.error(obs["local"],candidate).double().mean())/protected-1
                if risk<=S["risk"]:
                    projected[key]=(dose*m,candidate,dose,risk,float(co.error(obs["defer"],candidate).double().mean()))
                    break
            co.check(key in projected,"NO_SAFE_DOSE")
        best=min(projected,key=lambda k:projected[k][4])
        m,mixed[b],dose,risk,_=projected[best]
        name=f"{arm}-{a}-from-{b}.f32"
        assets[b]=dict(file=name,mask=co.persist(name,m),method=best,dose=dose,risk=risk,fit=fit,
                       prior_donor=prior.get(b,{}).get("original_donor"),
                       candidate_costs={k:dict(dose=v[2],risk=v[3],loss=v[4]) for k,v in projected.items()})
    panels=co.fit_gains(obs["defer"],w[a],mixed,prior)
    ordered=[a]+co.peers(a)
    def stack(stage):
        o=obs[stage]
        return co.contexts(o,w[a]),torch.stack([co.error(o,w[a])]+[co.error(o,mixed[b]) for b in co.peers(a)],dim=-1)
    cf,ef=stack("form")
    cl,el=stack("local")
    def score(lookup):
        idx=torch.tensor([ordered.index(x) for x in lookup])
        fi,li=idx[cf],idx[cl]
        gain=float((ef[:,:,0]-ef.gather(2,fi.unsqueeze(-1)).squeeze(-1)).double().mean())
        risk=float(el.gather(2,li.unsqueeze(-1)).squeeze(-1).double().mean())/protected-1
        count=int((fi!=0).sum())
        return dict(gain=gain,risk=risk,consulted=count,eligible=risk<=S["risk"] and count<=S["form_consultation_cap"]*fi.numel())
    for g in co.GROUPS:
        if a not in g: continue
        lookups={"SOLO":[a]*co.N}
        if len(g)>1:
            bases={"CONTEXT":co.decide(a,g,panels),**{b:[b]*co.N for b in g if b!=a}}
            for mode,lookup in bases.items():
                eligible=[i for i,b in enumerate(lookup) if b!=a]
                ranked=sorted(eligible,key=lambda i:(-sum(panels[lookup[i]][j][i] for j in range(3)),i))
                for frac in (.25,.5,.75,1.):
                    keep=set(ranked[:math.ceil(frac*len(ranked))])
                    lookups[mode+":"+str(frac)]=[b if i in keep else a for i,b in enumerate(lookup)]
        rows={name:score(lookup) for name,lookup in lookups.items()}
        best=max((k for k,r in rows.items() if r["eligible"]),key=lambda k:(rows[k]["gain"],-rows[k]["consulted"]))
        options[co.key(g)]=dict(**{k:v for k,v in rows[best].items() if k!="eligible"},
                                eligible=len(g)==1 or rows[best]["gain"]>0,
                                lookup=lookups[best],selected=best,candidates=rows)
    return dict(assets=assets,bids=options,panels=panels)

def plan(model):
    old,lock=parent()
    seen=set(old["target_hashes"])
    DEST.mkdir(parents=True,exist_ok=False)
    docs,w,states={}, {}, {}
    for a in A:
        docs[a]={s:take(model,a,s,seen) for s in ("local","ala","defer","form")}
        w[a],states[a]=co.private_update(a,PARENT,lock["states"][a],docs[a]["local"])
    arms={}
    for arm in ARMS:
        bids={a:offer(a,w,docs[a],arm,old) for a in A}
        arms[arm]=dict(bids=bids,formation=co.assemble(bids))
        print("FORMATION",arm,arms[arm]["formation"]["chosen"],flush=True)
    co.save(DEST/"plan.json",generation=4,run=co.RUN,commit=co.COMMIT,protocol=co.digest(S),
            parent=old["sha256"],states=states,arms=arms,target_hashes=sorted(seen),removed=REMOVED)

def exam(model):
    old,_=parent()
    lock=co.read(DEST/"plan.json")
    co.check(lock["protocol"]==co.digest(S) and lock["run"]==co.RUN and lock["commit"]==co.COMMIT
             and lock["parent"]==old["sha256"] and lock["generation"]==4,"LOCK")
    w={a:co.matrix(DEST/(a+"-private.f32"),lock["states"][a]["private"]) for a in A}
    seen=set(lock["target_hashes"])
    docs={a:[take(model,a,s,seen) for s in ("exam1","exam2")] for a in A}
    reports={}
    for arm in ARMS:
        outcomes,history={},{}
        for a in A:
            o,h=co.assess(a,lock,w,docs[a],arm)
            o["paired_gain"]=math.fsum(v["actual_gain"] for v in h.values())
            o["per_document_gain"]=[r["nll"]["private"]-r["nll"]["selected"] for r in o["documents"]]
            o["consultation_fraction"]=o["called"]/o["tokens"]
            for b,v in h.items():
                v["accepted_for_warm_start"]=bool(v["accepted_for_warm_start"] and min(o["per_document_gain"])>=0)
            outcomes[a],history[a]=o,h
        reports[arm]=dict(outcomes=outcomes,history=history)
        print("HELD",arm,json.dumps({a:[v["paired_gain"],v["consultation_fraction"]] for a,v in outcomes.items()}),flush=True)
    def effect(control):
        return {a:reports["bounded_history"]["outcomes"][a]["paired_gain"]-reports[control]["outcomes"][a]["paired_gain"] for a in A}
    for a in A:
        co.check(len({reports[k]["outcomes"][a]["mean_nll"]["private"] for k in ARMS})==1,"PAIR")
    co.check(co.read(DEST/"plan.json")==lock,"MUTATION")
    co.save(DEST/"result.json",generation=4,run=co.RUN,commit=co.COMMIT,protocol=co.digest(S),
            plan=lock["sha256"],parent=old["sha256"],reports=reports,
            inheritance_gain=effect("bounded_cold"),donor_specific_gain=effect("bounded_shuffled"),
            experience=reports["bounded_history"]["history"],target_hashes=sorted(seen),removed=REMOVED,
            independent_exam=False,production_promotion=False,gs_delta=0)

@torch.no_grad()
def main(mode):
    co.check(co.GEN==4 and os.environ["GITHUB_REPOSITORY"]==co.swarm.SOURCE
             and os.environ["GITHUB_REF"]=="refs/heads/main" and os.environ["GITHUB_RUN_ATTEMPT"]=="1","SCOPE")
    co.check(S["risk"]==co.prev.RISK==.0005,"RISK")
    old=[r["blob"] for a in A for d in co.P["agents"][a]["docs"] for r in d.values()]
    old += [r["blob"] for a in A for r in co.prev.A[a]["documents"].values()]
    old += [r["blob"] for a in A for r in g3.S["documents"][a].values()]
    fresh=[r["blob"] for a in A for r in S["documents"][a].values()]
    co.check(len(set(old+fresh))==len(old+fresh)==87,"DOCUMENT_REUSE")
    co.continuity.configure()
    model,_=co.native.load_checkpoint(co.scout.PARENT,expected_sha256=co.P["checkpoint"])
    model.eval().requires_grad_(False)
    {"plan":plan,"exam":exam}[mode](model)
    co.check(co.continuity.filehash(co.scout.PARENT)==co.P["checkpoint"],"CANONICAL")

if __name__=="__main__":
    main(sys.argv[1])
