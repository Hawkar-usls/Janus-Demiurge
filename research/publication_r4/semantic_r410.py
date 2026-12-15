"""R4.10 protected semantic generalization. Development-only, no production authority."""
import json,math,random,re,sqlite3,tempfile,hashlib,itertools
from pathlib import Path
from identifiability import samples,init,fit,acc,weights,rank
from scoped_memory import digest
from component_smoke import fetch
from efficiency import corpus,adapt

# Marker forms in test families are deliberately absent from training.
ROLES={"volume":("initial","loss","gain"),"energy":("power","duration")}
TRAIN={"initial":["starts","initially"],"loss":["loses","removed"],"gain":["gains","added"],"power":["powered","wattage"],"duration":["lasting","duration"]}
MORPH={"initial":["starting","initial"],"loss":["losing","removal"],"gain":["gaining","addition"],"power":["powering","watts"],"duration":["lasts","durations"]}
NOVEL={"initial":["baseline","opening"],"loss":["subtract","depletion"],"gain":["increase","influx"],"power":["rating","consumption"],"duration":["elapsed","interval"]}
def make(seed,n,family,domain):
    rng=random.Random(seed);out=[]
    forms=TRAIN if family in ("train","fit","known_reordered","ordered") else MORPH if family=="morphology" else NOVEL
    roles=ROLES[domain]
    for i in range(n):
        vals=[rng.randint(5,20),rng.randint(1,4),rng.randint(1,4)] if domain=="volume" else [rng.randint(5,50),rng.randint(1,4)]
        if domain=="volume" and i%4==0:vals[2]=vals[1]
        parts=[(role,rng.choice(forms[role]),str(v)+(" L" if domain=="volume" else "")) for role,v in zip(roles,vals)]
        if family=="ambiguous":parts=[(role,"unknown",v) for role,_,v in parts]
        if family not in ("ordered",):rng.shuffle(parts)
        # New surface syntax for morphology and unseen synonyms. Candidate extraction
        # is supplied by fixture, not a general parser.
        text=("Measurements: " if family in ("train","fit","known_reordered","ordered") else "From the notebook — ")+(" ; ".join(f"{m} {v}" if family in ("train","fit","known_reordered","ordered") else f"{v} ({m})" for _,m,v in parts))+"."
        candidates=[];cursor=0
        for role,m,v in parts:
            at=text.index(v,cursor);end=at+len(v)
            candidates.append(dict(marker=m,literal=v,span=[at,end]));cursor=end
        out.append(dict(id=f"{domain}-{family}-{i}",domain=domain,family=family,text=text,candidates=candidates,key=[next(j for j,p in enumerate(parts) if p[0]==role) for role in roles]))
    return out
def feats(s):
    s="^"+s+"$"
    return sorted({s[i:i+n] for n in (2,3) for i in range(len(s)-n+1)})
def pointer():
    parent=fit(init(),samples(100,256,0),24,1);h=weights(parent);old=samples(1003,256,0);before=acc(parent,old)
    train=sum((make(1010+i,192,"train",d) for i,d in enumerate(ROLES)),[])
    vocab=sorted({f for t in train for c in t["candidates"] for f in feats(c["marker"])})
    W={r:{f:0. for f in vocab} for roles in ROLES.values() for r in roles};rng=random.Random(9410)
    def probability(role,t):
        ff=[feats(c["marker"]) for c in t["candidates"]];z=[sum(W[role].get(f,0.) for f in fs) for fs in ff];m=max(z);e=[math.exp(v-m) for v in z];return [x/sum(e) for x in e],ff
    updates=0
    for epoch in range(10):
        order=list(train);rng.shuffle(order)
        for t in order:
            for role,k in zip(ROLES[t["domain"]],t["key"]):
                p,ff=probability(role,t)
                for j,fs in enumerate(ff):
                    for f in fs:W[role][f]-=.06*(p[j]-int(j==k))
                updates+=1
    def predict(t):
        p=[probability(r,t)[0] for r in ROLES[t["domain"]]]
        return [max(range(len(a)),key=a.__getitem__) for a in p],min(max(a) for a in p)
    # The guard is deliberately restricted to exact known marker families.
    # No authority to interpret unseen words from similarity alone.
    def guard(t,ids,confidence):
        if len(set(ids))!=len(ids) or confidence<.8:return None
        for role,j in zip(ROLES[t["domain"]],ids):
            c=t["candidates"][j];a,b=c["span"]
            if c["marker"] not in TRAIN[role] or t["text"][a:b]!=c["literal"]:return None
        return ids
    validation=sum((make(1020+i,96,"fit",d) for i,d in enumerate(ROLES)),[])
    vc=sum(guard(t,*predict(t))==t["key"] for t in validation)
    admitted=vc>=184 and h==weights(parent) and before==acc(parent,old)
    # Matched intervention: fixed positional selection vs learned pointer on same input.
    # Predictor fit on separate validation cases, grouping observable known marker coverage.
    # Fit includes ordered/unknown scenarios, not just shuffled.
    fitrows=[]
    for i,d in enumerate(ROLES):
        for j,f in enumerate(("ordered","fit","morphology","ambiguous")):fitrows+=make(1040+i*10+j,32,f,d)
    def group(t):
        known=all(c["marker"] in sum(TRAIN.values(),[]) for c in t["candidates"])
        return t["domain"]+":"+("known" if known else "unknown")
    def compare(t):
        b=list(range(len(t["key"])));p,conf=predict(t);g=guard(t,p,conf) if admitted else None
        # Both strategies pass through same scope/semantic guard.
        bg=guard(t,b,1.)
        target=None if t["family"]=="ambiguous" else t["key"]
        return b,p,conf,bg,g,int(g==target)-int(bg==target)
    stats={}
    for t in fitrows:
        s=stats.setdefault(group(t),[0,0,0]);change=compare(t)[-1];s[change+1]+=1
    rows=[]
    for i,d in enumerate(ROLES):
        for j,f in enumerate(("ordered","known_reordered","morphology","novel","ambiguous")):
            for t in make(1100+i*10+j,64,f,d):
                st=stats.get(group(t),[0,0,0]);score=(st[2]-st[0])/(sum(st)+3)
                route=sum(st)>=16 and score>.10
                b,p,conf,bg,g,delta=compare(t)
                rows.append(dict(t,baseline=b,learned=p,confidence=conf,baseline_guarded=bg,pointer_guarded=g,raw_gain=int(p==t["key"])-int(b==t["key"]),guarded_gain=delta,utility_estimate=score,policy_choose=route,policy_decision=g if route else bg))
    summary={}
    for f in ("ordered","known_reordered","morphology","novel","ambiguous"):
        rr=[x for x in rows if x["family"]==f];target=lambda x:None if f=="ambiguous" else x["key"]
        summary[f]=dict(n=len(rr),baseline_raw=sum(x["baseline"]==x["key"] for x in rr),learned_raw=sum(x["learned"]==x["key"] for x in rr),baseline_correct=sum(x["baseline_guarded"]==target(x) for x in rr),guarded_correct=sum(x["pointer_guarded"]==target(x) for x in rr),policy_correct=sum(x["policy_decision"]==target(x) for x in rr),holds=sum(x["pointer_guarded"] is None for x in rr),false_admissions=sum(x["pointer_guarded"] is not None and x["pointer_guarded"]!=target(x) for x in rr),gain=sum(x["guarded_gain"]>0 for x in rr),harm=sum(x["guarded_gain"]<0 for x in rr),neutral=sum(x["guarded_gain"]==0 for x in rr),chosen=sum(x["policy_choose"] for x in rr))
    return dict(summary=summary,rows=rows,train_n=len(train),validation_n=len(validation),validation_correct=vc,updates=updates,features=len(vocab),pointer_parameters=sum(len(x) for x in W.values()),core_parameters=41,core_unchanged=weights(parent)==h,old_skill_before=before,old_skill_after=acc(parent,old),core_sha256=h,pointer_sha256=digest(W),candidate_admitted=admitted,utility_fit_n=len(fitrows),utility_fit=stats,scope="learned character n-gram pointer on supplied candidates/domain, authored language families, known-vocabulary gate, no actual language model or native TACHYON; both interventions computed, policy counterfactual only")
def atomic(db):
    c=sqlite3.connect(db,isolation_level=None);c.executescript("PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON; CREATE TABLE meta(v INTEGER); INSERT INTO meta VALUES(0); CREATE TABLE nodes(id TEXT PRIMARY KEY, active INTEGER NOT NULL CHECK(active IN (0,1))); CREATE TABLE edges(p TEXT REFERENCES nodes(id),c TEXT REFERENCES nodes(id),PRIMARY KEY(p,c)); INSERT INTO nodes VALUES('p',1),('child',1),('grandchild',1),('independent',1); INSERT INTO edges VALUES('p','child'),('child','grandchild');")
    def state(conn):return dict(conn.execute("SELECT id,active FROM nodes"))
    def version(conn):return conn.execute("SELECT v FROM meta").fetchone()[0]
    def revoke(conn,expected,fail=False):
        conn.execute("BEGIN IMMEDIATE")
        try:
            if version(conn)!=expected:raise ValueError("STALE_CAS")
            conn.execute("WITH RECURSIVE affected(id) AS (SELECT 'p' UNION SELECT edges.c FROM edges JOIN affected ON edges.p=affected.id) UPDATE nodes SET active=0 WHERE id IN (SELECT id FROM affected)")
            if fail:raise RuntimeError("SIMULATED_ABORT")
            conn.execute("UPDATE meta SET v=v+1");conn.commit()
        except Exception:conn.rollback();raise
    out=[]
    def ck(n,got,want):assert got==want,(n,got,want);out.append(dict(case=n,actual=got))
    original=state(c)
    try:revoke(c,0,True)
    except RuntimeError:pass
    ck("rollback_nodes",state(c),original);ck("rollback_version",version(c),0)
    reader=sqlite3.connect(db,isolation_level=None);reader.execute("BEGIN");ck("reader_snapshot_before",state(reader),original)
    revoke(c,0);expected={"p":0,"child":0,"grandchild":0,"independent":1}
    ck("atomic_cascade",state(c),expected);ck("generation",version(c),1);ck("old_snapshot_is_old",state(reader),original)
    reader.commit();ck("new_snapshot",state(reader),expected)
    try:revoke(reader,0)
    except ValueError as e:ck("stale_cas",str(e),"STALE_CAS")
    else:raise AssertionError("stale")
    reader.close();c.close();c=sqlite3.connect(db)
    ck("reopen_persistence",state(c),expected);ck("reopen_generation",version(c),1)
    ck("integrity",c.execute("PRAGMA integrity_check").fetchone()[0],"ok");c.close()
    return dict(passed=len(out),controls=out,scope="isolated SQLite WAL, rollback injection and two connections; no crash/power loss or native persistent registry integration; old snapshots explicitly stale")
def metrology():
    # Exact counterexample. Two witnesses share a latent bias, equal observations.
    independent=[[1,0],[1,0]];shared=[[1,1],[1,1]];extended=shared+[[0,1]]
    a=(0,3);b=(3,0);obs=lambda rows,p:[sum(x*y for x,y in zip(r,p)) for r in rows]
    assert obs(shared,a)==obs(shared,b) and obs(extended,a)!=obs(extended,b)
    controls=[]
    for n,rows,w in [("shared",shared,1),("extra_duplicate",shared+[[2,2]],1),("independent_bias",extended,2)]:
        got=rank(rows);assert got==w;controls.append(dict(case=n,rank=got,unknowns=2))
    # Shared bias cannot be authenticated away. External reference is required, not assumed obtained.
    return dict(controls=controls,original_equal=obs(shared,a),extended_a=obs(extended,a),extended_b=obs(extended,b),external_witness_obtained=False,decision="HOLD_EXTERNAL_CALIBRATION",scope="exact constructed linear model, no empirical identification or real calibration")
def shadow(root):
    # Actual pinned native read-only API called on isolated Git fixture, never running production.
    tmp=root/"modules";tmp.mkdir();registry=root/"corpus";registry.mkdir()
    mods={k:fetch(k,tmp) for k in ("memory","topa","aura","smotryashchiy")}
    doc=dict(id="r410-fixture",text="A synthetic instrument report, not real evidence.",kind="measurement",root="r1",domain="d1",value=True,valid=True,fresh=True)
    task=dict(id="R410-SHADOW",stratum="uncertainty",question="Is this one report independent corroboration?",query="synthetic instrument report",docs=[doc])
    docs,commit=corpus([task],registry);path=list(docs)
    packet,advice,trace=adapt(task,path,docs,registry,commit,mods,"K")
    assert json.loads(packet)==[doc] and trace["compact_lossless_verified"] and trace["watcher"]["verdict"]=="HOLD"
    assert trace["topa"][0]["world_truth_implied"] is False
    # Check source mutation fail-closed through real native packet API.
    (registry/path[0]).write_text('{"tampered":true}',encoding="utf-8")
    rejected=False
    try:adapt(task,path,docs,registry,commit,mods,"K")
    except (ValueError,RuntimeError):rejected=True
    assert rejected
    return dict(compact_verified=True,watcher=trace["watcher"]["verdict"],topa_world_truth_implied=False,aura_request_sha256=trace["aura_request_sha256"],source_tamper_rejected=rejected,source_commit=commit,trace=trace,scope="actual original pinned module APIs on synthetic git corpus; no running native JANUS or real HRain projection, no writes to production")
def main():
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);p=pointer();m=atomic(root/"isolated.sqlite");e=metrology();s=shadow(root)
        print(json.dumps(dict(status="R410_DEVELOPMENT_SHADOW_ONLY",pointer=p,memory=m,metrology=e,shadow=s,native_admission="HOLD",external_custody=False,main_exam_outputs=0),sort_keys=True),flush=True)
if __name__=="__main__":main()
