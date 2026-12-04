"""R2.5 aggregate population experiment; synthetic cohorts only.
Never classify or expose real accounts. Real label validation remains HOLD.
"""
import datetime as dt, json, math, random, statistics as st
from collections import Counter
from tools.steam_observatory_r24 import cohort_overlap,H,UTC

N=100
HOURS=72
START=dt.datetime(2026,10,1,tzinfo=UTC)
KINDS=("organic_variable","artificial_stationary","organic_long_session","artificial_overlap")
# Abstract statistical test worlds, not operational automation behavior.
def scenario(seed,kind):
    if kind not in KINDS:raise ValueError("kind")
    r=random.Random(seed)
    active=set(str(i) for i in range(N));next_id=N
    slots=[]
    for h in range(HOURS):
        slots.append((START+h*H,frozenset(active)))
        if kind in ("organic_variable","artificial_overlap"):
            rate=.20+.09*math.sin(h*math.pi/12)
            k=max(0,min(N,round(N*rate+r.gauss(0,2))))
        else:
            k=r.randrange(0,4)
        active.difference_update(r.sample(sorted(active),k))
        active.update(str(i) for i in range(next_id,next_id+k));next_id+=k
    return slots

def features(slots):
    result=cohort_overlap(slots,complete=True,authorized=True)
    if result["status"]!="DESCRIPTIVE_COHORT":raise ValueError("cohort coverage")
    if len(slots)<48 or result["pairs"]!=len(slots)-1:raise ValueError("incomplete time series")
    # Aggregate only; no token or per-participant output.
    turns=[len(b-a)/len(b) for (_,a),(_,b) in zip(slots,slots[1:])]
    return {"median_entrant_fraction":result["median_entrant_fraction"],
            "median_jaccard":result["median_jaccard"],
            "turnover_variation":round(st.pstdev(turns),6),
            "mean_ccu":st.mean(len(a) for _,a in slots)}

def fit(rows):
    # A conventional synthetic signature boundary, learned from training only.
    low=[f["median_entrant_fraction"] for label,f in rows if label=="LOW_TURNOVER"]
    high=[f["median_entrant_fraction"] for label,f in rows if label=="VARIABLE_TURNOVER"]
    if not low or not high or max(low)>=min(high):raise ValueError("no separation")
    return {"threshold":(max(low)+min(high))/2,"training_n":len(rows),
            "meaning":"turnover signature; not bot probability"}

def predict(model,f):
    return "LOW_TURNOVER" if f["median_entrant_fraction"]<model["threshold"] else "VARIABLE_TURNOVER"

def attribution(*,verified_label_source=False):
    # Even a complete cohort and a strong signature are insufficient without
    # independent ground truth. This experiment makes no real fraud decision.
    return "HOLD_INDEPENDENT_EVIDENCE_REQUIRED"

def exam():
    train=[]
    for i in range(40):
        for k,label in [("organic_variable","VARIABLE_TURNOVER"),("artificial_stationary","LOW_TURNOVER")]:
            train.append((label,features(scenario(10000+i,k))))
    model=fit(train)
    report={}
    for k in KINDS:
        counts=Counter()
        actual="LOW_TURNOVER" if k in ("artificial_stationary","organic_long_session") else "VARIABLE_TURNOVER"
        for i in range(50):
            f=features(scenario(90000+i,k))
            prediction=predict(model,f)
            counts["signature_correct"]+=prediction==actual
            # Diagnostic: if a naive observer equated low turnover with bots,
            # count errors, but never emit such a label for actual accounts.
            counts["naive_false_bot_claim"]+=k.startswith("organic") and prediction=="LOW_TURNOVER"
            counts["naive_missed_artificial"]+=k.startswith("artificial") and prediction!="LOW_TURNOVER"
        report[k]={"n":50,**{x:counts[x] for x in ("signature_correct","naive_false_bot_claim","naive_missed_artificial")}}
    twins=0
    for i in range(50):
        a=features(scenario(80000+i,"organic_variable"))
        b=features(scenario(80000+i,"artificial_overlap"))
        twins+=a==b
    return {"schema":"janus.steam.r25.synthetic.v1","model":model,"test_n":200,
            "test_groups":report,"identical_observation_pairs":twins,
            "identity_pairs_n":50,"constant_ccu":N,"hours_per_cohort":HOURS,
            "real_cohort_status":"HOLD_NO_INDEPENDENT_GROUND_TRUTH",
            "attribution":attribution(),"empirical_bot_accuracy":None,
            "private_owner_data_used":False,"network_calls":0}
if __name__=="__main__":print("STEAM_R25 "+json.dumps(exam(),sort_keys=True),flush=True)
