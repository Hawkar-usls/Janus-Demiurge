"""R3.2b. Forecast direction is a statistical hypothesis, never a physical causal claim."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import hashlib
import json
import math

from janus_model.extensions.temporal_address import seal, verified

W = 12
EPS = .05
KEYS = ("reference", "direction", "entropy", "joint")


def require(ok):
    if not ok:
        raise ValueError("INVERSION_EVIDENCE_HOLD")


def H(*columns):
    counts = Counter(zip(*columns))
    n = sum(counts.values())
    return -sum(k/n*math.log2(k/n) for k in counts.values())


def transfer(a,b):
    # Empirical I(B[t+1];A[t]|B[t]) in bits, lag one.
    y,z,x = b[:-1],b[1:],a[:-1]
    return H(y,z)+H(y,x)-H(y)-H(y,z,x)


def sign(x):
    return int(x>EPS)-int(x < -EPS)


def describe(series, own, peer, t):
    if t < 3*W+1:
        return None
    def bits(s):
        values = [series[s].get(k) for k in range(t-3*W-1,t+1)]
        if None in values:
            return None
        return [int(c-2*b+a>0) for a,b,c in zip(values,values[1:],values[2:])]
    a,b=bits(own),bits(peer)
    if a is None or b is None:
        return None
    windows=[(a[i:i+W],b[i:i+W]) for i in range(0,3*W,W)]
    # Positive net transfer means peer precedes own changes more strongly.
    net=[transfer(y,x)-transfer(x,y) for x,y in windows[1:]]
    require(all(abs(transfer(x,y)-transfer(y,x)+n)<1e-10 for (x,y),n in zip(windows[1:],net)))
    ent=[H(y) for x,y in windows]
    delta=[sign(y-x) for x,y in zip(ent,ent[1:])]
    flip=sign(net[0])*sign(net[1])==-1
    turn=delta[0]*delta[1]==-1
    # Sign reversal of synchronous binary association is distinct from lag reversal.
    assoc=[mean(i*j for i,j in zip(x,y))-mean(x)*mean(y) for x,y in windows[1:]]
    return dict(net=net,entropy=ent,flip=flip,turn=turn,
                polarity=sign(assoc[0])*sign(assoc[1])==-1,
                direction=sign(net[-1]),trend=delta[-1])


def bucket(d,mode):
    if d is None or mode=="reference":
        return ()
    first=(d["direction"],d["flip"],d["polarity"])
    second=(d["trend"],d["turn"])
    return first if mode=="direction" else second if mode=="entropy" else first+second


def annotated(rows):
    history=defaultdict(dict)
    for r in rows:
        t=r["epoch"]
        s=history[r["sat"]]
        for k,v in [(t,r["offset_ns"]),(t+1,r["target_ns"])]:
            require(s.setdefault(k,v)==v)
    for r in rows:
        t=r["epoch"]
        for e in r["graph"]["links"]:
            d=describe(history,r["sat"],e["sat"],t)
            if r["sat"]=="G02" and t in (48,72,94):
                prefix={s:{k:v for k,v in track.items() if k<=t} for s,track in history.items()}
                require(d==describe(prefix,r["sat"],e["sat"],t))
            e["inversion"]=d
    return rows


def fit(rows):
    stats=defaultdict(list)
    for r in rows:
        own=abs(r["predicted_ns"]["local"]-r["target_ns"])
        for e in r["graph"]["links"]:
            residual=own-abs(e["prediction"]-r["target_ns"])-e["gain"]
            for mode in KEYS[1:]:
                k=bucket(e["inversion"],mode)
                if k:
                    stats[mode,k].append(residual)
    # Shrink small groups towards the previous R3.2 policy.
    return {k:sum(v)/(len(v)+100) for k,v in stats.items()}


def decide(peers,policy,threshold):
    result={}
    for mode in KEYS:
        def adjusted(e):
            return e["gain"]+policy.get((mode,bucket(e["inversion"],mode)),0.)
        best=max(peers,key=adjusted)
        result[mode]=best["sat"] if adjusted(best)>threshold else "self"
    return result


def main():
    root=Path("gravity-r32")
    parent=json.loads((root/"trust32.json").read_text())
    require(verified(parent))
    rows=parent["frames"]
    dates=sorted({r["date"] for r in rows})
    require(len(dates)==2 and len({(r["date"],r["sat"],r["epoch"]) for r in rows})==len(rows))
    train,test=[annotated([r for r in rows if r["date"]==date]) for date in dates]
    policy=fit(train)
    threshold=parent["model"]["threshold"]
    # Select on a strict projection without targets or realized errors.
    decisions=[decide([{k:e[k] for k in ("gain","sat","inversion")} for e in r["graph"]["links"]],
                      policy,threshold) for r in test]
    decision_digest=seal(dict(decisions=decisions))["sha256"]
    ledger=[]
    for r,picks in zip(test,decisions):
        require(picks["reference"]==r["chosen"])
        peers=r["graph"]["links"]
        forecasts={e["sat"]:e["prediction"] for e in peers}
        forecasts["self"]=r["predicted_ns"]["local"]
        flags=[e["inversion"] for e in peers if e["inversion"] is not None]
        counts=[sum(int(d[k]) for d in flags) for k in ("flip","polarity","turn")]
        ledger.append([r["sat"],r["epoch"],len(flags),*counts,*picks.values(),r["target_ns"],
                       *(forecasts[picks[k]] for k in KEYS)])
    def scores(block):
        return {k:mean(abs(row[11+i]-row[10]) for row in block) for i,k in enumerate(KEYS)}
    valid=[r for r in ledger if r[2]==6]
    require(valid and all(r[6]==r[9] for r in ledger if r[2]==0))
    diffs=[abs(r[11]-r[10])-abs(r[14]-r[10]) for r in ledger if r[6]!=r[9]]
    summary=dict(schema="chronos.inversions.r32b",status="SHADOW_HOLD",authority=False,
        parent=parent["sha256"],dates=dates,train_n=len(train),test_n=len(test),complete_n=len(valid),
        complete_mae_ns=scores(valid),mae_ns=scores(ledger),edge_counts=[sum(r[i] for r in ledger) for i in range(2,6)],
        switches=len(diffs),wins=sum(x>0 for x in diffs),losses=sum(x<0 for x in diffs),
        window=W,deadband=EPS,decision_sha256=decision_digest,policy={str(k):v for k,v in policy.items()},
        limits="Processed IGST biases. Retrospective, overlapping windows, short-sample bias and shared clock references. Neither causal proof nor thermodynamic entropy.")
    result=seal(dict(summary=summary,ledger=ledger))
    path=root/"inversions.json"
    path.write_text(json.dumps(result,allow_nan=False))
    require(verified(json.loads(path.read_text())))
    print("INV_SUMMARY",json.dumps(summary))
    print("INV_SHA",result["sha256"],hashlib.sha256(path.read_bytes()).hexdigest())
    for i in range(0,len(ledger),16):
        print("INV_ROWS",json.dumps(ledger[i:i+16],separators=(",",":")))


if __name__=="__main__":
    main()
