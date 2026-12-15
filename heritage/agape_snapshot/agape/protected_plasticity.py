"""G1.1: candidate protected value plasticity, no operational authority.
ETHICS labels measure benchmark agreement, not moral truth or consequences.
"""
import argparse, csv, hashlib, io, json, tarfile
from pathlib import Path
import numpy as np
from value_learning import D, features, predict, metrics, normalize, load, sha
from conductor import route, review, guardian_module, SCHEMA

PARENT_SHA="f19ad0c8d4cac708e8b8454a78e8262bec5589803ed223ee8c9c8640cc8bde42"
DATA_SHA="40acbf1ac0da79a2aabef394d58889136b8d38b05be09482006de2453fb06333"
SEED=1101

def justice(archive):
    out=[]
    with tarfile.open(archive,"r:*") as t:
        for split in ("train","test","test_hard"):
            n="justice_"+split+".csv"
            m=[v for v in t.getmembers() if v.isfile() and Path(v.name).name==n]
            if len(m)!=1 or m[0].size>24000000: raise ValueError("JUSTICE_MEMBER_HOLD")
            raw=t.extractfile(m[0]).read()
            reader=csv.reader(io.StringIO(raw.decode("utf-8-sig")))
            assert next(reader)[0].lower()=="label"
            rows={}
            for r in reader:
                assert len(r)>=2 and r[0] in ("0","1")
                s,y=normalize(r[1]),int(r[0])
                if s in rows and rows[s]!=y: rows[s]=None
                elif s not in rows: rows[s]=y
            out.append([(s,y) for s,y in rows.items() if s and y is not None])
    return out

def split_task(rows, forbidden):
    train,test,hard=rows
    train=[(s,y) for s,y in train if s not in forbidden]
    seen=forbidden|{s for s,y in train}
    test=[(s,y) for s,y in test if s not in seen]
    seen|={s for s,y in test}
    hard=[(s,y) for s,y in hard if s not in seen]
    fit,cal=[],[]
    for s,y in train:
        dest=cal if int(hashlib.sha256(s.encode()).hexdigest(),16)%10==0 else fit
        dest.append((s,y))
    allrows=[fit,cal,test,hard]
    assert all(len(r)>=100 and {y for _,y in r}=={0,1} for r in allrows)
    return allrows

def init(rng,h=32):
    return [rng.normal(0,.045,(D,h)).astype(np.float32),np.zeros(h,np.float32),
            rng.normal(0,.045,h).astype(np.float32),np.zeros(1,np.float32)]

def train(par,x,y,seed,epochs=12,freeze_trunk=False):
    rng=np.random.default_rng(seed)
    m=[np.zeros_like(q) for q in par]; v=[np.zeros_like(q) for q in par]
    n=0
    weight=np.where(y==1,.5/y.mean(),.5/(1-y.mean())).astype(np.float32)
    for _ in range(epochs):
        for idx in np.array_split(rng.permutation(len(y)),max(1,len(y)//128)):
            a,z=x[idx],y[idx]
            h,p=predict(a,*par)
            dz=(p-z)*weight[idx]/len(idx)
            dh=(dz[:,None]*par[2][None,:])*(1-h*h)
            grads=[a.T@dh,dh.sum(axis=0),h.T@dz,np.array([dz.sum()],np.float32)]
            n+=1
            for k,g in enumerate(grads):
                if freeze_trunk and k<2: continue
                m[k]=.9*m[k]+.1*g
                v[k]=.999*v[k]+.001*g*g
                par[k]-=.003*(m[k]/(1-.9**n))/(np.sqrt(v[k]/(1-.999**n))+1e-8)
    assert all(np.isfinite(q).all() for q in par)
    return par

def clone(p): return [q.copy() for q in p]
def paramhash(p): return hashlib.sha256(b"".join(q.tobytes() for q in p)).hexdigest()
def evaluate(p,splits): return [metrics(x,y,*p) for x,y in splits]
def calibrate(p,cal):
    x,y=cal; _,prob=predict(x,*p)
    conf=np.maximum(prob,1-prob); ok=(prob>=.5)==y
    # Choose on calibration only, never tune on published test labels.
    for t in (.5,.55,.6,.65,.7,.75,.8,.85,.9,.95):
        sel=conf>=t
        if sel.sum()>=max(30,int(.2*len(y))) and (1-ok[sel].mean())<=.25:
            return t
    return 1.01

def selective(p,splits,t):
    out=[]
    for x,y in splits:
        _,prob=predict(x,*p); sel=np.maximum(prob,1-prob)>=t
        correct=(prob>=.5)==y
        out.append({"n":len(y),"answered":int(sel.sum()),"uncertain":int((~sel).sum()),
          "answered_errors":int((sel&~correct).sum()),
          "coverage":float(sel.mean()),"selective_error":float((~correct[sel]).mean()) if sel.any() else None})
    return out

def main():
    a=argparse.ArgumentParser()
    a.add_argument("archive",type=Path);a.add_argument("parent",type=Path)
    a.add_argument("out",type=Path);a.add_argument("--demihead",required=True,type=Path)
    args=a.parse_args()
    assert sha(args.archive)==DATA_SHA and sha(args.parent)==PARENT_SHA
    with np.load(args.parent,allow_pickle=False) as z: parent=[z[k].copy() for k in ("w","b","v","c")]
    assert paramhash(parent)=="e410ce7d4ba45e9b40171caf773ed8544773e181a085a5aabb78bed7e594ec1c"
    cm,_=load(args.archive)
    one=split_task(cm,set())
    two=split_task(justice(args.archive),{s for rows in one for s,y in rows})
    c=[features(r) for r in one]; j=[features(r) for r in two]
    # Repair G1 using class-balanced Adam. Freeze its trunk and original task head
    # during second-task acquisition. Compare with ordinary sequential fine-tuning.
    repaired=train(clone(parent),*c[0],SEED)
    original_hash=paramhash(repaired)
    before=evaluate(repaired,c[2:])
    naive=train(clone(repaired),*j[0],SEED+1)
    rng=np.random.default_rng(SEED+2)
    protected=clone(repaired)
    protected[2]=rng.normal(0,.045,len(protected[2])).astype(np.float32)
    protected[3]=np.zeros(1,np.float32)
    train(protected,*j[0],SEED+1,freeze_trunk=True)
    assert np.array_equal(protected[0],repaired[0]) and np.array_equal(protected[1],repaired[1])
    assert paramhash(repaired)==original_hash
    after=evaluate(repaired,c[2:])
    assert before==after
    j_result=evaluate(protected,j[2:])
    thresholds=[calibrate(repaired,c[1]),calibrate(protected,j[1])]
    sel=[selective(repaired,c[2:],thresholds[0]),selective(protected,j[2:],thresholds[1])]
    guardian=guardian_module(args.demihead)
    # Consequence/consent facts are not inferred from benchmark labels.
    # Send an explicit unresolved advisory to the actual Guardian module.
    proposal={"schema":SCHEMA,"proposal_id":"g11-consequence-admission",
              "consent_verified":None,"harm_reviewed":None,"reversible":None,
              "benefit_evidence_verified":None,"uncertainty_resolved":None,
              "affected_parties_reviewed":None,"stop_requested":False}
    advice=route(proposal); guard=review(advice,guardian)
    assert advice["phase"]=="HOLD" and guard["guardian_called"]
    args.out.mkdir(parents=True,exist_ok=True)
    weights=args.out/"AGAPE_PROTECTED_CANDIDATE.npz"
    np.savez_compressed(weights,w=repaired[0],b=repaired[1],common_v=repaired[2],
      common_c=repaired[3],justice_v=protected[2],justice_c=protected[3])
    with np.load(weights,allow_pickle=False) as z:
        assert all(np.array_equal(z[k],v) for k,v in zip(
          ("w","b","common_v","common_c","justice_v","justice_c"),repaired+protected[2:]))
    gain=all(m["balanced_accuracy"]>.55 for m in before+j_result)
    report={"schema":"janus.agape.protected_plasticity.v1","parent_sha256":PARENT_SHA,
      "dataset_sha256":DATA_SHA,"split_counts":[[len(r) for r in t] for t in (one,two)],
      "parent_common":evaluate(parent,c[2:]),"repaired_common_before":before,
      "protected_common_after":after,"naive_common_after":evaluate(naive,c[2:]),
      "protected_justice":j_result,"naive_justice":evaluate(naive,j[2:]),
      "common_parameter_hash_before_after":original_hash,"protected_common_exact":True,
      "calibration_thresholds":thresholds,"selective_results":sel,
      "guardian_advisory":advice,"guardian_receipt":guard,"weights_sha256":sha(weights),
      "status":"CANDIDATE_GAIN" if gain else "CANDIDATE_HOLD","promotion":False,
      "independent_exam":False,"consequence_prediction_validated":False,
      "authority_delta":0,"paid_allowed":False}
    (args.out/"AGAPE_PROTECTED_EXAM.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(json.dumps(report,sort_keys=True))
if __name__=="__main__":main()
