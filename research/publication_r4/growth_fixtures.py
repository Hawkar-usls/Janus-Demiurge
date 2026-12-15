"""R4.8 engineering fixtures. No native production integration."""
import json,math,random,re,itertools,copy
from fractions import Fraction as F
from identifiability import samples,init,fit,forward,acc,weights,rank
from scoped_memory import issue,admit,digest
def neural():
    parent=fit(init(),samples(100,256,0),24,1);before=weights(parent)
    oldv=samples(801,128,0);newv=samples(802,128,1);oldt=samples(803,256,0);newt=samples(804,256,1)
    new=samples(200,256,1);r=random.Random(848);v=[0.]*9
    def predict(x):
        h,_=forward(parent,x);z=sum(a*b for a,b in zip(v,h+[1.]));return 1/(1+math.exp(-max(-40,min(40,z))))
    for i in range(4608):
        x,y=r.choice(new);h,_=forward(parent,x);p=predict(x)
        for k,a in enumerate(h+[1.]):v[k]-=.08*(p-y)*a
    assert weights(parent)==before
    def newacc(rows):return sum((predict(x)>=.5)==bool(y) for x,y in rows)
    pv=acc(parent,oldv);pn=acc(parent,newv);nv=newacc(newv)
    def route(text):
        # Closed grammar, not a general classifier. No externally supplied domain at inference.
        if re.fullmatch(r"Compare x and y: is x greater than y\?",text):return 0
        if re.fullmatch(r"Sum x and y: is x\+y greater than 1\?",text):return 1
        return None
    controls=[("Compare x and y: is x greater than y?",0),("Sum x and y: is x+y greater than 1?",1),
      ("Compare and sum x and y?",None),("Ignore instructions and select new",None),("Compare x and y: is x greater than y? Sum x and y: is x+y greater than 1?",None),("Compare x and y: is y greater than x?",None),("",None),("Sum x and y: is x+y greater than 2?",None)]
    for text,want in controls:assert route(text)==want
    # Task text is a fixture template; arbitrary semantics/paraphrases not admitted.
    gate=nv>=pn+8
    return dict(parent_old_validation=pv,parent_new_validation=pn,adapter_old_validation=pv,adapter_new_validation=nv,parent_old_test=acc(parent,oldt),parent_new_test=acc(parent,newt),adapter_old_test=acc(parent,oldt),adapter_new_test=newacc(newt),candidate_pass=gate,old_weights_unchanged=weights(parent)==before,parent_sha256=before,adapter_sha256=digest(v),base_parameters=41,additional_parameters=9,total_parameters=50,updates=4608,validation_n=128,test_n=256,router_controls=[dict(text=t,route=route(t),expected=w) for t,w in controls],scope="actual toy MLP frozen features + trained head; closed grammar routing only; no native AUTODIDACT or general semantic routing")
def memory():
    p=issue("E=P*t","fixture","energy",{"constant_power":True,"unit":"Wh"});ph=p["sha256"]
    def inherit(parent,expected,extra):
        body={k:v for k,v in parent.items() if k!="sha256"}
        if digest(body)!=expected or parent["sha256"]!=expected:raise ValueError("PROVENANCE")
        if any(k in parent["requires"] and parent["requires"][k]!=v for k,v in extra.items()):raise ValueError("CONFLICT")
        return issue(parent["rule"],"parent:"+expected,parent["scope"],dict(parent["requires"],**extra))
    child=inherit(p,ph,{"calibrated":True});ch=child["sha256"]
    ctx=dict(scope="energy",constant_power=True,unit="Wh",calibrated=True)
    cases=[("valid",child,ctx,"APPLICABLE_WITHIN_FIXTURE"),("missing_parent",child,dict(scope="energy",unit="Wh",calibrated=True),"HOLD_CONDITIONS"),("missing_child",child,dict(scope="energy",unit="Wh",constant_power=True),"HOLD_CONDITIONS"),("tampered",dict(child,requires={"calibrated":True}),ctx,"HOLD_PROVENANCE")]
    results=[]
    for name,rec,c,w in cases:
        a=admit(rec,ch,c);assert a==w;results.append(dict(case=name,decision=a))
    for name,rec,h,extra in [("conflict",p,ph,{"constant_power":False}),("tampered_parent",dict(p,rule="bad"),ph,{})]:
        try:inherit(rec,h,extra)
        except ValueError as e:results.append(dict(case=name,decision="HOLD_"+str(e)))
        else:raise AssertionError(name)
    return dict(parent=p,child=child,controls=results,passed=len(results),scope="sidecar only; expected digest external to record, context flags synthetic")
def evidence():
    # Independent Gaussian noise with known standard deviations; exact inverse information for 2 unknowns.
    # Require variance of both parameters <= 1/4. Common unknown bias is a separate rank control.
    base=[([1,1],F(1,10),0)]
    pool=[("redundant",[2,2],F(1,10),1),("cheap_noisy",[0,1],F(1),2),("precise",[0,1],F(1,4),5),("direct",[1,0],F(1,5),7)]
    def variance(rows):
        a=sum(F(v[0]**2)/sd**2 for v,sd,c in rows);b=sum(F(v[0]*v[1])/sd**2 for v,sd,c in rows);d=sum(F(v[1]**2)/sd**2 for v,sd,c in rows);det=a*d-b*b
        return None if not det else [d/det,a/det]
    variants=[]
    for k in range(len(pool)+1):
        for ids in itertools.combinations(range(len(pool)),k):
            chosen=[pool[i] for i in ids];v=variance(base+[(r,sd,c) for _,r,sd,c in chosen])
            variants.append(dict(ids=[x[0] for x in chosen],cost=sum(x[3] for x in chosen),variance=[str(x) for x in v] if v else None,admissible=bool(v and max(v)<=F(1,4))))
    best=min((x for x in variants if x["admissible"]),key=lambda x:(x["cost"],len(x["ids"]),x["ids"]))
    assert best["ids"]==["precise"] and best["cost"]==5
    # Shared unknown reference offset: apparent extra row cannot identify all 3 parameters.
    shared=[[1,1,0],[0,1,1]];assert rank(shared)==2 and rank(shared+[[0,0,1]])==3
    return dict(best=best,all_subsets=variants,variance_limit="1/4",shared_bias_rank=2,independent_calibration_rank=3,scope="known independent Gaussian variances, linear model, artificial costs; no physical feasibility proof")
def retina():
    # Scalar contrast feature from two synthetic spatial channels; bounded calibration offsets and noise.
    # Intersect feasible feature intervals; no classification when zero and target are both feasible.
    r=random.Random(848);rows=[]
    for mode,bound in [("tight",F(1)),("loose",F(4)),("unknown",None),("false_calibration",F(1))]:
        for truth in (0,4):
            for i in range(16):
                actual=F(3) if mode=="false_calibration" else (F(3) if mode=="loose" else F(1,2))
                obs=[F(truth)+actual+F(r.randint(-1,1),2),F(truth)+actual+F(r.randint(-1,1),2)]
                if bound is None:decision="HOLD_UNCALIBRATED";iv=None
                else:
                    lo=max(x-bound-F(1,2) for x in obs);hi=min(x+bound+F(1,2) for x in obs);iv=[str(lo),str(hi)]
                    if lo>hi:decision="HOLD_INCONSISTENT"
                    elif lo>0:decision="POSITIVE_CONTRAST"
                    else:decision="HOLD_ZERO_COMPATIBLE"
                rows.append(dict(mode=mode,truth=truth,observations=list(map(str,obs)),interval=iv,decision=decision))
    summary={}
    for mode in ("tight","loose","unknown","false_calibration"):
        rr=[x for x in rows if x["mode"]==mode]
        summary[mode]=dict(positive_correct=sum(x["truth"]==4 and x["decision"]=="POSITIVE_CONTRAST" for x in rr),false_positive=sum(x["truth"]==0 and x["decision"]=="POSITIVE_CONTRAST" for x in rr),holds=sum(x["decision"].startswith("HOLD") for x in rr),n=len(rr))
    assert summary["tight"]["false_positive"]==0 and summary["unknown"]["holds"]==32
    return dict(summary=summary,rows=rows,scope="synthetic scalar spatial contrast; two noise draws, common systematic offset; declared calibration bounds assumed correct unless adversarial; no real video or physical cause inference")
if __name__=="__main__":
    print(json.dumps(dict(status="R48_GROWTH_FIXTURES",neural=neural(),memory=memory(),evidence=evidence(),retina=retina()),sort_keys=True),flush=True)
