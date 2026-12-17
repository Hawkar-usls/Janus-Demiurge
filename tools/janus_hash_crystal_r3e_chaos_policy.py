"""R3E deterministic, bounded chaos schedule for a future matched neural trainer.

Only training-fit history is permitted; never held-out outcomes. This module
does not authorize candidate promotion or change the G66 checkpoint.
"""
import hashlib
import json
import math

ARMS=("NO_CHAOS_R3D_BASELINE","BOUNDED_CHAOS","SHAM_PERTURBATION")
BASE_LR=1.5e-6

def schedule(history, arm, frozen_seed, base_lr=BASE_LR):
    if arm not in ARMS:
        raise ValueError("UNKNOWN_ARM")
    if not isinstance(frozen_seed,str) or len(frozen_seed)<16:
        raise ValueError("UNFROZEN_SEED")
    if not math.isfinite(base_lr) or base_lr<=0:
        raise ValueError("INVALID_LR")
    stale=0
    best=None
    events=0
    out=[]
    for i,row in enumerate(history,1):
        if not isinstance(row,dict) or set(row)!={"joint_committed","fit_score"}:
            raise ValueError("TRAIN_FIT_ONLY")
        score=row["fit_score"]
        if not isinstance(score,(float,int)) or not math.isfinite(score):
            raise ValueError("INVALID_FIT")
        committed=row["joint_committed"]
        if type(committed) is not bool:
            raise ValueError("INVALID_COMMIT")
        if committed:
            if best is None or score<best-1e-12:
                best=score
                stale=0
            else:
                stale+=1
        factor=1.0
        trigger=committed and stale>=3 and events<2
        if trigger:
            digest=hashlib.sha256(f"{frozen_seed}:{i}".encode()).digest()
            sign=1 if digest[0]&1 else -1
            if arm=="BOUNDED_CHAOS":
                factor=1+sign*.25
                events+=1
            elif arm=="SHAM_PERTURBATION":
                # Matched intervention timing without LR perturbation.
                events+=1
        out.append({"proposal":i,"stagnation":stale,"trigger":trigger,
                    "lr":base_lr*factor,"factor":factor,"events":events})
    return out

def selftest():
    h=[{"joint_committed":True,"fit_score":1.0} for _ in range(9)]
    a=schedule(h,ARMS[1],"frozen-before-observation")
    b=schedule(h,ARMS[2],"frozen-before-observation")
    c=schedule(h,ARMS[0],"frozen-before-observation")
    assert a==schedule(h,ARMS[1],"frozen-before-observation")
    assert sum(x["trigger"] and x["factor"]!=1 for x in a)==2
    assert all(.75<=x["factor"]<=1.25 for x in a)
    assert all(x["factor"]==1 for x in b+c)
    assert [x["trigger"] for x in a]==[x["trigger"] for x in b]
    assert all(x["events"]<=2 for x in a+b+c)
    assert not any(x["trigger"] for x in a[:3])
    try:
        schedule([{"joint_committed":True,"fit_score":1.0,"heldout":0}],ARMS[1],"frozen-before-observation")
    except ValueError:
        pass
    else:
        raise AssertionError("HELDOUT_LEAK")
    print("R3E_CHAOS_POLICY_SELFTEST_PASS__NO_TRAINING")

if __name__=="__main__":
    selftest()
