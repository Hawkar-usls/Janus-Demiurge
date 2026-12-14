"""Read-only JANUS receipt metrology, informed by Reef-eval and Avalanche.
Independent implementation of mathematical definitions; no upstream package.
No score is manufactured when the prospective exam is absent.
"""
import hashlib,json,math,os
from pathlib import Path

BEFORE="https://github.com/Hawkar-usls/janus-meta-registry/blob/24ab7c37ce9eee7e93bf72f73a7eed29fc508409/data/JANUS-EXTERNAL-EVOLUTION-BEFORE-R1-2026-12-14.json"
ATLAS="https://github.com/Hawkar-usls/janus-meta-registry/blob/970b27c1bdb6a0bf71f00280e9037929c7b4fca5/data/JANUS-EXTERNAL-EVOLUTION-ATLAS-R1-2026-12-14.json"
ROOT=Path("demiurge/conductor/state/LIVE_EXPERIENCE_TRAIN_R1")
DEST=Path("demiurge/conductor/state/EXTERNAL_EVOLUTION_METRICS_R1")

def finite(x):
    return type(x) in (int,float) and math.isfinite(x)
def loss_gain(before,after):
    if not finite(before) or not finite(after) or before<=0:raise ValueError("LOSS_SCOPE")
    return (before-after)/before
def paired_gain(a,b):
    return {k:a[k]-b[k] for k in sorted(a.keys() & b.keys()) if finite(a[k]) and finite(b[k])}
def forgetting(history):
    # Higher is better. No missing value is imputed.
    return max(history[:-1])-history[-1] if len(history)>=2 and all(finite(x) for x in history) else None
def digest_file(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()
def main():
    from tools.beacon_external_receiver import seal,check
    if os.environ.get("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge" or os.environ.get("GITHUB_REF")!="refs/heads/main" or os.environ.get("GITHUB_RUN_ATTEMPT")!="1":raise ValueError("SCOPE")
    def read(p):
        q=json.loads(p.read_bytes());check(q);return q
    if not (ROOT/"result.json").is_file():return
    r=read(ROOT/"result.json");p=read(ROOT/"plan.json")
    if r["sha256"]!="328d5df98bce625dfaa2e1407798b6c19f2a5abd80841391da5f89abe182ea89" or p["sha256"]!=r["plan"]:raise ValueError("BASELINE_BIND")
    custody={}
    for name,expected in (("OWN.pt",r["arms"]["OWN"]["checkpoint"]),("EXPERIENCE.pt",r["arms"]["EXPERIENCE"]["checkpoint"]),("frozen-parent.pt",r["parent"])):
        path=ROOT/name
        actual=digest_file(path)
        if actual!=expected:raise ValueError("CHECKPOINT_CUSTODY:"+name)
        custody[name]={"sha256":actual,"bytes":path.stat().st_size,"exact":True}
    loss={name:{k:loss_gain(r["base"][k],v["losses"][k]) for k in ("own","anchor")} for name,v in r["arms"].items()}
    exams={}
    for lane,path in (("within",ROOT/"exam.json"),("cross_r1",ROOT/"CROSS_ORGAN_R1/exam.json"),("cross_r11",ROOT/"CROSS_ORGAN_R11/exam.json")):
        if not path.is_file():
            exams[lane]={"status":"NO_SCORED_COHORT","balanced_accuracy_gain":None};continue
        e=read(path)
        if e["plan"]!=p["sha256"] or e["result"]!=r["sha256"] or e["authority"] is not False:raise ValueError("EXAM_BIND")
        m=e["metrics"];a=m["EXPERIENCE"];b=m["OWN"]
        exams[lane]={"source":e["sha256"],"status":e["status"],
            "balanced_accuracy_gain":a["balanced_accuracy"]-b["balanced_accuracy"],
            "per_class_gain":paired_gain(a["per_class_recall"],b["per_class_recall"]),
            "independent_exam":e["independent_exam"]}
    report=seal({"schema":"janus.external_evolution.metrology.r1","baseline":BEFORE,"atlas":ATLAS,
         "source":r["sha256"],"plan":p["sha256"],"run":os.environ["GITHUB_RUN_ID"],
         "custody":custody,"relative_protected_loss_improvement":loss,"protected_loss_gain_experience_minus_own":paired_gain(loss["EXPERIENCE"],loss["OWN"]),
         "cpu_seconds":{k:v["arm_cpu_ns"]/1e9 for k,v in r["arms"].items()},
         "prospective":exams,"generation_forgetting":None,"forward_transfer":None,
         "limitation":"No longitudinal aligned generation-task matrix yet. Paired arm gain is not Reef stream transfer or classical forward transfer. No score for HOLD.",
         "status":"BASELINE_METROLOGY_REPRODUCED__NO_PROMOTION","authority":False,"production_promotion":False,"gradient_updates_new":0,"gs_delta":0})
    DEST.mkdir(parents=True,exist_ok=True)
    path=DEST/(os.environ["GITHUB_RUN_ID"]+".json")
    with path.open("x",encoding="utf8") as f:json.dump(report,f,sort_keys=True,allow_nan=False)
    print("EXTERNAL_EVOLUTION_METROLOGY",json.dumps(report,sort_keys=True),flush=True)
if __name__=="__main__":main()
