"""R1.3D.4 cumulative learning of the existing experimental head; not native AUTODIDACT."""
import copy,json,random,sys
from pathlib import Path
from tools.rubicon_teacher_distillation_r13d2 import read,save,forward,initial
from tools.beacon_external_receiver import sha
from janus_model.extensions import temporal_address as nimb
PARENT="7092acb7b490b7d60a27e899e5f651018577e1c1f81e9a3b79bce7e16dc48045"
STEPS=120
def dataset():
    # Fixed development curriculum; the entire finite domain was already explored in R1.3D.3.
    x=lambda i:[(i>>j)&1 for j in range(6)]
    neg=[x(i) for i in range(1,64) if sum(x(i))==1 or i%3!=0]
    rng=random.Random(1304)
    return [([0]*6,1) if i%2==0 else (rng.choice(neg),0) for i in range(STEPS)]
def step(m,x,y):
    h,p=forward(m,x);e=p-y
    dh=[e*v*(1-z*z) for v,z in zip(m["v"],h)]
    for j in range(8):
        m["v"][j]-=.05*e*h[j];m["b"][j]-=.05*dh[j]
        for k in range(6):m["w"][j][k]-=.05*dh[j]*x[k]
    m["c"]-=.05*e
def train():
    a=read("weights/parent.json");b=read("weights/offline.json")
    assert b["sha256"]==PARENT and a["weights"]==initial() and b["steps"]==600
    rows=dataset()
    for name,source in [("inherited",b),("cold",a)]:
        m=copy.deepcopy(source["weights"])
        for x,y in rows:step(m,x,y)
        assert sha(m)!=sha(source["weights"])
        save("cumulative/"+name+".json",{"schema":"janus.rubicon.r13d4.weights.v1","arm":name,"parent_sha":source["sha256"],"weights":m,"steps":STEPS,"total_steps":source["steps"]+STEPS,"curriculum_sha":sha(rows),"teacher_calls":0})
    save("cumulative/frozen.json",{"schema":"janus.rubicon.r13d4.weights.v1","arm":"frozen","parent_sha":PARENT,"weights":b["weights"],"steps":0,"total_steps":600,"curriculum_sha":sha(rows),"teacher_calls":0})
def evaluate():
    b=read("weights/offline.json");a=read("weights/parent.json")
    prior=read("prior/result.json");h=read("holdout/data.json")
    assert b["sha256"]==PARENT and prior["offline_sha"]==PARENT and prior["exhaustive_scores"]["offline"]==62
    arms={k:read("cumulative/"+k+".json") for k in ("inherited","cold","frozen")}
    assert arms["frozen"]["weights"]==b["weights"]
    assert arms["inherited"]["parent_sha"]==PARENT and arms["cold"]["parent_sha"]==a["sha256"]
    assert arms["inherited"]["steps"]==arms["cold"]["steps"]==STEPS
    assert all(z["curriculum_sha"]==sha(dataset()) for z in arms.values())
    # Recompute the optimizer trajectory in the separate examiner runner.
    for k,s in [("inherited",b),("cold",a)]:
        m=copy.deepcopy(s["weights"])
        for x,y in dataset():step(m,x,y)
        assert m==arms[k]["weights"]
    def predict(m,x):return int(forward(m,x)[1]>=.5)
    rows=[]
    for i in range(64):
        x=[(i>>j)&1 for j in range(6)];y=int(not any(x))
        rows.append({"x":x,"y":y,**{k:predict(z["weights"],x) for k,z in arms.items()}})
    scores={k:sum(r[k]==r["y"] for r in rows) for k in arms}
    retention={k:sum(predict(z["weights"],r["x"])==r["y"] for r in h["rows"]) for k,z in arms.items()}
    losses=sum(r["frozen"]==r["y"] and r["inherited"]!=r["y"] for r in rows)
    assert scores["frozen"]==62 and retention["frozen"]==28
    promote=scores["inherited"]>scores["frozen"] and losses==0 and retention["inherited"]==retention["frozen"]
    selected=arms["inherited"] if promote else arms["frozen"]
    evidence={"scores":scores,"retention":retention,"losses":losses,"selection":"RESEARCH_CANDIDATE_ONLY" if promote else "KEEP_PARENT","selected_weight_sha":sha(selected["weights"]),"scope":"REUSED_EXHAUSTIVE_DEVELOPMENT_DOMAIN_NOT_BLIND"}
    # Original NIMB temporal ledger: fork cold and inherited branches; keep rejected outcomes.
    ledger=nimb.Ledger()
    root=ledger.append("GENESIS","r13d2-random",{"parents":[],"checkpoint_sha256":sha(a["weights"]),"evidence_sha256":a["sha256"],"outcome":"OBSERVED"})
    warm=ledger.append("ADVANCE","r13d2-learned",{"parents":[root["id"]],"checkpoint_sha256":sha(b["weights"]),"evidence_sha256":PARENT,"outcome":"OBSERVED"})
    fork=ledger.append("FORK","r13d4-cold-restore",{"parents":[root["id"]],"checkpoint_sha256":sha(a["weights"]),"evidence_sha256":a["sha256"],"outcome":"OBSERVED"})
    ledger.append("ADVANCE","r13d4-cold",{"parents":[fork["id"]],"checkpoint_sha256":sha(arms["cold"]["weights"]),"evidence_sha256":sha(evidence),"outcome":"OBSERVED"})
    ledger.append("ADVANCE","r13d4-inherited",{"parents":[warm["id"]],"checkpoint_sha256":sha(arms["inherited"]["weights"]),"evidence_sha256":sha(evidence),"outcome":"SUCCESS" if promote else "FAILURE"})
    journal=ledger.document();assert nimb.Ledger(journal["events"]).document()==journal
    Path("cumulative/journal.json").write_bytes(nimb.canonical(journal)+b"\n")
    save("cumulative/receipt.json",{"schema":"janus.rubicon.r13d4.receipt.v1",**evidence,"nimb_tip":ledger.tip,"nimb_journal_sha":journal["sha256"],"parent":PARENT,"steps_per_train_arm":STEPS,"teacher_calls":0,"native_autodidact":False,"monkeypatcher_execution":False,"independent_snap":False,"production_authority":False,"gs_delta":0,"ipc":None,"rows":rows})
    print("CUMULATIVE",json.dumps(evidence,sort_keys=True))
    # Small, public, experimental weights only; allow later exact Git custody without token expansion.
    for k in ("inherited","cold","frozen","journal","receipt"):
        print("CUSTODY_"+k.upper(),Path("cumulative/"+k+".json").read_text().strip())
if __name__=="__main__":{"train":train,"evaluate":evaluate}[sys.argv[1]]()
