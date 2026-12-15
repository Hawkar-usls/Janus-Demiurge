"""R4.9 integration sandbox: trained pointer, immutable core, scoped revocation,
authenticated fixture calibration, robust evidence choice. No production authority."""
import hashlib,hmac,json,math,random,re,itertools,copy
from fractions import Fraction as F
from identifiability import samples,init,fit,acc,weights,rank
from scoped_memory import digest

ROLES=("initial","loss","gain")
WORDS=("starts","initial","loses","removed","gains","added","unknown")
MARKERS={"initial":("starts","initial"),"loss":("loses","removed"),"gain":("gains","added")}
def cases(seed,n,mode):
    r=random.Random(seed)
    for i in range(n):
        values=[r.randint(3,15),r.randint(1,3),r.randint(1,3)]
        if i%4==0:values[2]=values[1]
        parts=[(role,r.choice(MARKERS[role]),value) for role,value in zip(ROLES,values)]
        if mode=="ood":parts=[(role,"unknown",v) for role,_,v in parts]
        if mode!="ordered":r.shuffle(parts)
        q="Volume task: "+"; ".join(f"{word} {v} L" for _,word,v in parts)+"."
        cand=[dict(word=m[1],literal=m[2],span=list(m.span(2))) for m in re.finditer(r"(\w+) (\d+ L)",q)]
        yield dict(text=q,candidates=cand,key=[next(j for j,p in enumerate(parts) if p[0]==role) for role in ROLES],mode=mode)
def pointer():
    parent=fit(init(),samples(100,256,0),24,1);h=weights(parent)
    old=samples(903,256,0);old_before=acc(parent,old)
    w=[[0.0]*len(WORDS) for _ in ROLES];r=random.Random(949)
    train=list(cases(901,256,"shuffled"))
    def features(c):return WORDS.index(c["word"]) if c["word"] in WORDS else 6
    def probs(row,c):
        scores=[row[features(x)] for x in c];m=max(scores);e=[math.exp(s-m) for s in scores];z=sum(e)
        return [v/z for v in e]
    updates=0
    for epoch in range(12):
        order=list(train);r.shuffle(order)
        for t in order:
            for i,k in enumerate(t["key"]):
                for j,p in enumerate(probs(w[i],t["candidates"])):
                    w[i][features(t["candidates"][j])] -= .12*(p-int(j==k))
                updates+=1
    def predict(t):
        pp=[probs(row,t["candidates"]) for row in w]
        ids=[max(range(len(p)),key=lambda j:p[j]) for p in pp]
        return ids, min(max(p) for p in pp)
    def verify(t,ids,confidence):
        if len(set(ids))!=3 or confidence<.8:return None
        for i,j in enumerate(ids):
            c=t["candidates"][j]
            if c["word"] not in MARKERS[ROLES[i]]:return None
            lo,hi=c["span"]
            if t["text"][lo:hi]!=c["literal"]:return None
        return ids
    # Freeze weights and threshold before independent-seed validation and test.
    valid=list(cases(902,128,"shuffled"));va=sum(verify(t,*predict(t))==t["key"] for t in valid)
    admitted=va>=120 and weights(parent)==h and acc(parent,old)==old_before
    rows=[]
    for mode,n,seed in [("ordered",64,904),("shuffled",128,905),("ood",64,906)]:
        for i,t in enumerate(cases(seed,n,mode)):
            p,conf=predict(t);out=verify(t,p,conf) if admitted else None
            baseline=[0,1,2]
            # Raw selection correctness measured separately from guarded admission.
            rows.append(dict(id=f"{mode}-{i}",mode=mode,text=t["text"],candidates=t["candidates"],key=t["key"],baseline=baseline,learned=p,confidence=conf,decision=out,raw_gain=int(p==t["key"])-int(baseline==t["key"])))
    summary={}
    for mode in ("ordered","shuffled","ood"):
        rr=[x for x in rows if x["mode"]==mode]
        summary[mode]=dict(n=len(rr),baseline_correct=sum(x["baseline"]==x["key"] for x in rr),learned_correct=sum(x["learned"]==x["key"] for x in rr),admitted_correct=sum(x["decision"]==x["key"] for x in rr),false_admissions=sum(x["decision"] is not None and x["decision"]!=x["key"] for x in rr),holds=sum(x["decision"] is None for x in rr),gain=sum(x["raw_gain"]==1 for x in rr),harm=sum(x["raw_gain"]==-1 for x in rr),neutral=sum(x["raw_gain"]==0 for x in rr))
    return dict(summary=summary,rows=rows,train_n=256,validation_n=128,validation_correct=va,updates=updates,core_parameters=41,pointer_parameters=21,core_sha256=h,pointer_sha256=digest(w),old_skill_before=old_before,old_skill_after=acc(parent,old),core_unchanged=weights(parent)==h,candidate_admitted=admitted,scope="trained softmax pointer on fixed lexical features, not transformer attention or native JANUS; test seeds distinct but known marker vocabulary, OOD unknown markers; old core evaluated separately, no integrated routing claim")

def memory():
    records={};revoked=set();pins={}
    def add(name,parents,requirements):
        merged={}
        for p in parents:
            if p not in records or not active(p):raise ValueError("PARENT_UNAVAILABLE")
            for k,v in records[p]["requires"].items():
                if k in merged and merged[k]!=v:raise ValueError("CONFLICT")
                merged[k]=v
        for k,v in requirements.items():
            if k in merged and merged[k]!=v:raise ValueError("CONFLICT")
            merged[k]=v
        if name in records:raise ValueError("IMMUTABLE_ID")
        body=dict(id=name,parents={p:pins[p] for p in parents},requires=merged)
        records[name]=body;pins[name]=digest(body)
    def active(name,seen=None):
        if name not in records or name in revoked or digest(records[name])!=pins[name]:return False
        seen=set() if seen is None else seen
        if name in seen:return False
        return all(pins.get(p)==h and active(p,seen|{name}) for p,h in records[name]["parents"].items())
    add("p1",[],{"constant_power":True});add("child",["p1"],{"unit":"Wh"});add("grandchild",["child"],{"calibrated":True});add("unrelated",[],{"volume":True})
    out=[]
    def ck(name,got,want):
        assert got==want,(name,got,want);out.append(dict(case=name,actual=got,expected=want))
    ck("before",active("grandchild"),True);ck("inherits",records["grandchild"]["requires"],{"constant_power":True,"unit":"Wh","calibrated":True})
    revoked.add("p1");ck("parent_revoked",active("p1"),False);ck("child_revoked_transitively",active("child"),False);ck("grandchild_revoked_transitively",active("grandchild"),False);ck("unrelated_retained",active("unrelated"),True)
    add("p2",[],{"constant_power":True,"revised":True});add("child2",["p2"],{"unit":"Wh"})
    ck("replacement_new_lineage",active("child2"),True);ck("old_not_resurrected",active("child"),False)
    records["child2"]["requires"].pop("constant_power");ck("tamper",active("child2"),False)
    try:add("bad",["p2"],{"constant_power":False})
    except ValueError:ck("conflicting_scope",True,True)
    else:raise AssertionError("conflict")
    return dict(controls=out,passed=len(out),scope="in-memory DAG; revocation state local, no persistent transaction or external authority")

def calibration():
    # Public test-only HMAC keys, independently pinned issuer/root pairs in fixture.
    keys={"A":b"fixture-key-A","B":b"fixture-key-B","C":b"fixture-key-C"}
    roots={"A":"root1","B":"root2","C":"root1"}
    def sign(issuer,bound,epoch=9):
        b=dict(issuer=issuer,root=roots[issuer],bound=bound,epoch=epoch,subject="contrast")
        return dict(b,mac=hmac.new(keys[issuer],digest(b).encode(),"sha256").hexdigest())
    def accept(rs):
        valid=[]
        for x in rs:
            b={k:v for k,v in x.items() if k!="mac"};i=b.get("issuer")
            if i not in keys or roots[i]!=b.get("root") or b.get("epoch")!=9 or b.get("subject")!="contrast" or type(b.get("bound")) is not int or b["bound"]<0:return "HOLD_AUTH"
            if not hmac.compare_digest(x.get("mac",""),hmac.new(keys[i],digest(b).encode(),"sha256").hexdigest()):return "HOLD_AUTH"
            valid.append(b)
        if len({b["root"] for b in valid})<2:return "HOLD_SHARED_ROOT"
        return "AUTHENTICATED_FIXTURE_ONLY"
    a,b,c=sign("A",1),sign("B",1),sign("C",1)
    checks=[("different_roots",[a,b],"AUTHENTICATED_FIXTURE_ONLY"),("shared_root",[a,c],"HOLD_SHARED_ROOT"),("duplicate",[a,a],"HOLD_SHARED_ROOT"),("missing",[a],"HOLD_SHARED_ROOT"),("tampered",[a,dict(b,bound=3)],"HOLD_AUTH"),("stale",[a,sign("B",1,8)],"HOLD_AUTH"),("forged_root",[a,dict(c,root="root2")],"HOLD_AUTH")]
    rows=[]
    for n,r,w in checks:
        got=accept(r);assert got==w;rows.append(dict(case=n,decision=got))
    # Correctly authenticated claims can still be physically false; common hidden bias 3.
    # y=s+b+noise, declared |b|<=1, |noise|<=1/2.
    r=random.Random(949);false=0;recovered=0
    for _ in range(32):
        y=[F(3)+F(r.randint(-1,1),2) for _ in range(2)]
        lo=max(x-F(3,2) for x in y)
        false+=lo>0
        # Independent fixture reference with known bound around actual offset.
        z=F(3)+F(r.randint(-1,1),2)
        low=max(x-z-1 for x in y)
        recovered+=low<=0
    return dict(controls=rows,passed=len(rows),signed_false_calibration_false_positives=false,independent_reference_zero_compatible=recovered,n=32,scope="test-only HMAC shared secrets public in source, not real signatures or independent external witnesses; synthetic reference assumed accurate, no physical truth or calibrated sensors")

def evidence():
    base=[([1,1],F(1,5),0)]
    pool=[("redundant",[2,2],F(1,5),1),("cheap_noisy",[0,1],F(1),2),("nominal_precise",[0,1],F(3,5),5),("robust_direct",[1,0],F(3,10),7)]
    def solve(rows):
        a=sum(F(v[0]**2)/sd**2 for v,sd,c in rows);b=sum(F(v[0]*v[1])/sd**2 for v,sd,c in rows);d=sum(F(v[1]**2)/sd**2 for v,sd,c in rows);det=a*d-b*b
        return None if not det else [d/det,a/det]
    def search(base,pool):
        out=[]
        for k in range(len(pool)+1):
            for subset in itertools.combinations(pool,k):
                v=solve(base+[(r,sd,c) for _,r,sd,c in subset])
                out.append(dict(ids=[x[0] for x in subset],cost=sum(x[3] for x in subset),variances=list(map(str,v)) if v else None,admissible=bool(v and max(v)<=F(1,4))))
        return min((x for x in out if x["admissible"]),key=lambda x:(x["cost"],len(x["ids"]),x["ids"])),out
    nom=[(n,r,F(1,4) if n=="nominal_precise" else sd,c) for n,r,sd,c in pool]
    n,_=search(base,nom);b,rows=search(base,pool)
    assert n["cost"]==5 and b["cost"]==7
    return dict(nominal=n,robust=b,subsets=rows,variance_cap="1/4",scope="known independent Gaussian errors with upper bounds on SD, worst-case information; not robust to hidden covariance or bias")
def main():
    p=pointer();m=memory();c=calibration();e=evidence()
    # No automatic promotion: independent custody + real measurement + native adapter + calibrated utility absent.
    admission=dict(pointer_fixture=p["candidate_admitted"],memory_fixture=m["passed"]==10,calibration_fixture=c["passed"]==7,physical_calibration_independent=False,native_adapter=False,external_custody=False,utility_calibrated=False,production_authority=False,decision="HOLD_NATIVE_INTEGRATION")
    print(json.dumps(dict(status="R49_SHADOW_FIXTURES_ONLY",pointer=p,memory=m,calibration=c,evidence=e,admission=admission),sort_keys=True),flush=True)
if __name__=="__main__":main()
