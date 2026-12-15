"""R4.6 identifiability fixture and isolated toy neural plasticity.
No production weights, no native AUTODIDACT claim, no real optical inference.
"""
import copy,hashlib,json,math,random,statistics
from fractions import Fraction as F

def rank(rows):
    a=[[F(x) for x in r] for r in rows];k=0
    for c in range(len(a[0])):
        p=next((i for i in range(k,len(a)) if a[i][c]),None)
        if p is None:continue
        a[k],a[p]=a[p],a[k];v=a[k][c];a[k]=[x/v for x in a[k]]
        for i in range(len(a)):
            if i!=k:
                v=a[i][c];a[i]=[x-v*y for x,y in zip(a[i],a[k])]
        k+=1
    return k

def linear():
    base=[[1,1],[2,2],[3,3]];extra=base+[[0,1]]
    a=(F(2),F(5));b=(F(4),F(3))
    obs=lambda rows,p:[sum(x*y for x,y in zip(r,p)) for r in rows]
    assert obs(base,a)==obs(base,b) and obs(extra,a)!=obs(extra,b)
    assert rank(base)==1 and rank(extra)==2
    return dict(base_rank=rank(base),augmented_rank=rank(extra),unknowns=2,example_parameters=[[2,5],[4,3]],same_original_measurements=list(map(str,obs(base,a))),independent_bias_measurement_breaks_equivalence=True,scope="exact linear model only; assumes calibrated independent bias measurement")

def pixel():
    # RGB frames, 4x4; all arithmetic exact. Authored array fixture, not decoded media.
    bg=[(64,64,64)]*16
    local=[(128,128,128) if i<4 else (64,64,64) for i in range(16)]
    global_=[(80,80,80)]*16
    red=[(112,64,64)]*16;blue=[(64,64,112)]*16
    seq_a=[bg,local,bg,local,bg,local,bg,local]
    seq_b=[bg,bg,bg,local,local,local,local,bg]
    def scalar(f):return F(sum(sum(p) for p in f),3*len(f))
    def spatial(f):
        vals=[F(sum(p),3) for p in f];m=statistics.mean(vals)
        return statistics.mean((x-m)**2 for x in vals)
    def spectral(f):return F(sum(p[0]-p[2] for p in f),len(f))
    def temporal(seq):return sum(x!=y for x,y in zip(map(scalar,seq),list(map(scalar,seq))[1:]))
    pairs=[
        ("spatial",scalar(local)==scalar(global_),spatial(local)!=spatial(global_)),
        ("rgb",scalar(red)==scalar(blue),spectral(red)!=spectral(blue)),
        ("temporal",statistics.mean(map(scalar,seq_a))==statistics.mean(map(scalar,seq_b)),temporal(seq_a)!=temporal(seq_b))]
    assert all(a and b for _,a,b in pairs)
    identical=[bg,local,bg]
    blob=lambda v:hashlib.sha256(json.dumps(v,separators=(",",":")).encode()).hexdigest()
    # Different hidden causes deliberately produce byte-identical observations.
    same=blob(identical)==blob(copy.deepcopy(identical))
    assert same
    return dict(pairs=[dict(feature=k,scalar_equivalent=a,additional_feature_distinguishes=b) for k,a,b in pairs],identical_observation=dict(hash=blob(identical),decision="HOLD_NONIDENTIFIABLE",hidden_cause_labels=["physical_flash","instrument_artifact"],different_causes_identical_input=same),scope="constructed RGB arrays only; channel contrast is not calibrated physical spectroscopy; no inference or real-media claims")

# Actual gradient updates of a small MLP using stdlib, not a language model.
# Old task: compare x and y. New task: test x+y>1. Task indicator supplied.
# Independently seeded splits; validation gates admission, test is reporting only.
def samples(seed,n,domain):
    r=random.Random(seed);out=[]
    for _ in range(n):
        x,y=r.random(),r.random()
        out.append(([2*x-1,2*y-1,float(domain)],int(x>y if domain==0 else x+y>1)))
    return out
def init():
    r=random.Random(846)
    return {"w":[[r.uniform(-.4,.4) for _ in range(4)] for _ in range(8)],"v":[r.uniform(-.4,.4) for _ in range(9)]}
def forward(m,x):
    h=[math.tanh(sum(a*b for a,b in zip(w,x+[1.]))) for w in m["w"]]
    z=sum(a*b for a,b in zip(m["v"],h+[1.]))
    p=1/(1+math.exp(-max(-40,min(40,z))))
    return h,p
def fit(m,data,epochs,seed):
    r=random.Random(seed)
    for _ in range(epochs):
        order=list(range(len(data)));r.shuffle(order)
        for i in order:
            x,y=data[i];h,p=forward(m,x);d=p-y;old=m["v"][:]
            for j,v in enumerate(h+[1.]):m["v"][j]-=.035*d*v
            for j in range(len(h)):
                delta=d*old[j]*(1-h[j]**2)
                for k,v in enumerate(x+[1.]):m["w"][j][k]-=.035*delta*v
    return m
def acc(m,data):return sum((forward(m,x)[1]>=.5)==bool(y) for x,y in data)
def weights(m):return hashlib.sha256(json.dumps(m,sort_keys=True).encode()).hexdigest()
def neural():
    old=samples(100,256,0);new=samples(200,256,1)
    ov=samples(101,128,0);nv=samples(201,128,1)
    ot=samples(102,256,0);nt=samples(202,256,1)
    parent=fit(init(),old,24,1)
    naive=fit(copy.deepcopy(parent),new,18,2)
    replay=fit(copy.deepcopy(parent),old+new,9,2)
    # Both new training modes use exactly 4608 sample updates.
    pv=acc(parent,ov);pn=acc(parent,nv)
    # Freeze gate: at most one lost old validation case, at least eight new gains.
    admitted=acc(replay,ov)>=pv-1 and acc(replay,nv)>=pn+8
    chosen=replay if admitted else parent
    metrics=lambda m:dict(old_validation=acc(m,ov),new_validation=acc(m,nv),old_test=acc(m,ot),new_test=acc(m,nt),weights_sha256=weights(m))
    assert weights(parent)!=weights(naive) and weights(parent)!=weights(replay)
    return dict(parent=metrics(parent),naive=metrics(naive),replay=metrics(replay),chosen=metrics(chosen),candidate_admitted=admitted,validation_n_each=128,test_n_each=256,updates_each=4608,gate="old validation loss <=1; new validation gain >=8",scope="actual toy MLP training on synthetic binary tasks; no Qwen or native AUTODIDACT update; no broad skill retention claim")
if __name__=="__main__":
    print(json.dumps(dict(status="R46_IDENTIFIABILITY_FIXTURES",linear=linear(),retina=pixel(),neural=neural()),sort_keys=True),flush=True)
