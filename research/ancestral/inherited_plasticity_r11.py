"""R1.1: paired inherited-plasticity reference exam. Standard library only.
Synthetic mode tests protocol; historical mode requires an exact private checkpoint.
Never prints weights or retention text. No production admission."""
import argparse, hashlib, json, math, random, statistics, pathlib

HISTORICAL_SHA = "e2512f86e8455c6e9b37138c19b3a75e9c7f8012557889675d6640ab8a66a67a"
VOCAB = 25
DIM = 16
LR = 0.1
BUDGET = 512
SEEDS = list(range(1101, 1109))
POINTS = (0, 64, 128, 256, 512)
def sha(b): return hashlib.sha256(b).hexdigest()
def canonical(obj): return json.dumps(obj, sort_keys=True, separators=(",",":"), allow_nan=False).encode()
def validate(m):
    assert len(m["embed"]) == VOCAB and all(len(x)==DIM for x in m["embed"])
    assert len(m["w"]) == DIM and all(len(x)==VOCAB for x in m["w"])
    assert len(m["b"]) == VOCAB
    assert all(math.isfinite(x) for row in m["embed"]+m["w"]+[m["b"]] for x in row)
    return m
def clone(m): return validate(json.loads(canonical(m)))
def fresh(seed):
    r=random.Random(seed)
    return validate(dict(embed=[[r.gauss(0,.02) for _ in range(DIM)] for _ in range(VOCAB)],
      w=[[r.gauss(0,.02) for _ in range(VOCAB)] for _ in range(DIM)],b=[0.0]*VOCAB))
def probs(m,i):
    z=[sum(m["embed"][i][k]*m["w"][k][j] for k in range(DIM))+m["b"][j] for j in range(VOCAB)]
    mx=max(z); e=[math.exp(x-mx) for x in z]; s=sum(e)
    return [x/s for x in e]
def step(m,i,j):
    d=probs(m,i); d[j]-=1
    grad=[sum(d[t]*m["w"][k][t] for t in range(VOCAB)) for k in range(DIM)]
    for t in range(VOCAB):
        m["b"][t]-=LR*d[t]
        for k in range(DIM): m["w"][k][t]-=LR*m["embed"][i][k]*d[t]
    for k in range(DIM): m["embed"][i][k]-=LR*grad[k]
def loss(m,pairs):
    return statistics.mean(-math.log(max(probs(m,i)[j],1e-300)) for i,j in pairs)
def stream(seed,n):
    r=random.Random(seed)
    return [(i,(i+(1 if r.random()<.8 else 3))%VOCAB) for i in (r.randrange(VOCAB) for _ in range(n))]
def trajectory(initial,train,test,retention):
    m=clone(initial); history=[]; start=loss(m,retention)
    for n in range(BUDGET+1):
        if n in POINTS: history.append(dict(updates=n,test_nll=loss(m,test),retention_nll=loss(m,retention)))
        if n<BUDGET: step(m,*train[n])
    area=sum((b["updates"]-a["updates"])*(a["test_nll"]+b["test_nll"])/2 for a,b in zip(history,history[1:]))/BUDGET
    return dict(history=history,auc_nll=area,retention_delta=loss(m,retention)-start,final_sha=sha(canonical(m)))
def resume_test(initial,train):
    full=clone(initial)
    for pair in train: step(full,*pair)
    half=clone(initial)
    for pair in train[:128]: step(half,*pair)
    payload=canonical(dict(model=half,cursor=128,stream_sha=sha(canonical(train))))
    restored=json.loads(payload)
    assert restored["stream_sha"]==sha(canonical(train))
    for pair in train[restored["cursor"]:]: step(restored["model"],*pair)
    return canonical(full)==canonical(restored["model"])
def historical(path,retention_path):
    raw=pathlib.Path(path).read_bytes()
    if sha(raw)!=HISTORICAL_SHA: raise ValueError("historical checkpoint hash mismatch")
    d=json.loads(raw)
    m=validate({k:d[k] for k in ("embed","w","b")})
    # Caller supplies original retention descriptions as integer pairs; no text logged.
    pairs=json.loads(pathlib.Path(retention_path).read_bytes())
    if not pairs or not all(len(p)==2 and all(type(i)==int and 0<=i<VOCAB for i in p) for p in pairs):
        raise ValueError("invalid retention pairs")
    return m,pairs,sha(raw)
def main():
    p=argparse.ArgumentParser();p.add_argument("--checkpoint");p.add_argument("--retention");p.add_argument("--output",default="r11_report.json")
    a=p.parse_args()
    if bool(a.checkpoint)!=bool(a.retention): p.error("checkpoint and retention must be supplied together")
    if a.checkpoint: inherited,retention,source_sha=historical(a.checkpoint,a.retention); mode="HISTORICAL"
    else:
        inherited=fresh(901)
        for pair in stream(902,2048):step(inherited,*pair)
        retention=stream(903,256);source_sha=sha(canonical(inherited));mode="SYNTHETIC_REFERENCE"
    original=canonical(inherited); rows=[]
    for seed in SEEDS:
        train=stream(seed, BUDGET);test=stream(seed+10000,512)
        assert sha(canonical(train))!=sha(canonical(test))
        h=trajectory(inherited,train,test,retention)
        c=trajectory(fresh(seed+20000),train,test,retention)
        rows.append(dict(seed=seed,train_sha=sha(canonical(train)),test_sha=sha(canonical(test)),
          inherited=h,fresh=c,auc_advantage=c["auc_nll"]-h["auc_nll"],
          final_advantage=c["history"][-1]["test_nll"]-h["history"][-1]["test_nll"],
          exact_resume=resume_test(inherited,train)))
    unchanged=original==canonical(inherited)
    auc_wins=sum(r["auc_advantage"]>0 for r in rows)
    final_wins=sum(r["final_advantage"]>0 for r in rows)
    retention_pass=sum(r["inherited"]["retention_delta"]<=.05 for r in rows)
    protocol=unchanged and all(r["exact_resume"] for r in rows)
    performance=auc_wins>=7 and final_wins>=7 and retention_pass>=7
    report=dict(mode=mode,source_sha256=source_sha,parameters=825,seeds=SEEDS,updates_each=BUDGET,
      learning_rate=LR,protocol_pass=protocol,original_unchanged=unchanged,auc_wins=auc_wins,
      final_wins=final_wins,retention_pass=retention_pass,mean_auc_advantage=statistics.mean(r["auc_advantage"] for r in rows),
      performance_gate=performance,original_rng_recovered=False,certified_historical_holdout=False,
      native_admission="HOLD",gs_delta=0,rows=rows)
    pathlib.Path(a.output).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="rows"}))
    if not protocol: raise SystemExit(1)
if __name__=="__main__": main()
