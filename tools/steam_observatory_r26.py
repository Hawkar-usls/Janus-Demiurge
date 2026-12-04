"""R2.6: aggregate measurement contract and synthetic stress exam.
No identity ingestion, profile scoring, or attribution of fraud.
"""
import json, math, random, statistics as st
from collections import Counter

AXES=("account_age","account_level","session_length","achievement_intervals","turnover")
BINS={"account_age":4,"account_level":4,"session_length":5,"achievement_intervals":4,"turnover":5}

def entropy(counts):
    n=sum(counts)
    if not n:return None
    return -sum((c/n)*math.log(c/n) for c in counts if c)/math.log(len(counts))

def summarize(packet):
    # Histograms of pre-aggregated, authorized data. No account identifiers.
    if set(packet)!={"authorized","cohort_n","axes"} or packet["authorized"] is not True:raise ValueError("authorization contract")
    n=packet["cohort_n"]
    if type(n) is not int or n<20:raise ValueError("cohort too small")
    if set(packet["axes"])!=set(AXES):raise ValueError("axis contract")
    out={}
    for name in AXES:
        row=packet["axes"][name]
        if row is None:
            out[name]={"status":"MISSING","coverage":0,"entropy":None}
            continue
        if set(row)!={"counts","eligible"}:raise ValueError("axis fields")
        c=row["counts"];eligible=row["eligible"]
        if type(eligible) is not int or not 0<eligible<=n or not isinstance(c,list) or len(c)!=BINS[name] or any(type(x) is not int or x<0 for x in c) or sum(c)>eligible:raise ValueError("invalid histogram")
        coverage=sum(c)/eligible
        out[name]={"status":"DESCRIPTIVE" if coverage>=.8 else "LOW_COVERAGE","coverage":round(coverage,6),"entropy":entropy(c) if coverage>=.8 else None}
    return {"axes":out,"cohort_n":n,"origin":"UNDETERMINED","eligible_for_attribution":False}

def compare(a,b):
    # Entropy distance is descriptive and does not estimate a bot fraction.
    comparable=[k for k in AXES if a["axes"][k]["status"]==b["axes"][k]["status"]=="DESCRIPTIVE"]
    if len(comparable)<3:return {"status":"HOLD_INCOMPLETE_COMPARISON","axes":comparable}
    return {"status":"DESCRIPTIVE_DISTANCE","axes":comparable,"mean_absolute_entropy_distance":round(st.mean(abs(a["axes"][k]["entropy"]-b["axes"][k]["entropy"]) for k in comparable),6),"attribution":"UNDETERMINED"}

def fixture(seed,kind):
    # Deliberately abstract test distributions; not operational automation models.
    r=random.Random(seed);axes={}
    if kind not in ("diverse","concentrated","long_session","missing"):raise ValueError("kind")
    for k in AXES:
        if kind=="missing" and k in ("session_length","achievement_intervals","turnover"):
            axes[k]=None;continue
        focused=kind=="concentrated" or (kind=="long_session" and k in ("session_length","turnover"))
        weights=[1]*BINS[k]
        if focused:weights[0]=10
        counts=Counter(r.choices(range(BINS[k]),weights=weights,k=100))
        axes[k]={"counts":[counts[i] for i in range(BINS[k])],"eligible":100}
    return {"authorized":True,"cohort_n":100,"axes":axes}

def vector(s):
    if any(s["axes"][k]["entropy"] is None for k in AXES):return None
    return [s["axes"][k]["entropy"] for k in AXES]

def fit():
    train={k:[vector(summarize(fixture(i,k))) for i in range(40)] for k in ("diverse","concentrated")}
    return {k:[st.mean(x[j] for x in rows) for j in range(len(AXES))] for k,rows in train.items()}

def classify(model,s):
    v=vector(s)
    if v is None:return "HOLD_MISSING"
    distances={k:math.dist(v,m) for k,m in model.items()}
    ordered=sorted(distances,key=distances.get)
    # Predeclared ambiguity margin, synthetic only.
    if distances[ordered[1]]-distances[ordered[0]]<.15:return "AMBIGUOUS_SIGNATURE"
    return ordered[0].upper()+"_SIGNATURE"

def exam():
    model=fit();out={}
    for kind in ("diverse","concentrated","long_session","missing"):
        results=Counter()
        for seed in range(900,960):
            s=summarize(fixture(seed,kind))
            results[classify(model,s)]+=1
        out[kind]=dict(results)
    # Observational equivalence: same observed histogram, different origin.
    twins=sum(summarize(fixture(i,"diverse"))==summarize(fixture(i,"diverse")) for i in range(1000,1060))
    return {"training_cohorts":80,"test_cohorts":240,"signature_results":out,"identical_observation_pairs":twins,"synthetic_only":True,"real_bot_accuracy":None,"real_attribution":"HOLD_INDEPENDENT_EVIDENCE_REQUIRED","tachyon":"R24 retained; independent forecast not run","owner_data_used":False}
if __name__=="__main__":print("STEAM_R26 "+json.dumps(exam(),sort_keys=True),flush=True)
