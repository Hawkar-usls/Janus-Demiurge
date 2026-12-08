"""EGO shadow audit of completed SWARM R3.9 and candidate R3.9.1.
No provider credentials, no market requests, no production authority."""
import json,hashlib,statistics,ast,subprocess
from pathlib import Path
from critic import review,seal
TARGET="efc39a7dd71ba2cd89da0f61dbfc245c0ebb9258"
PREV="86b6e6e437a75ea98db164fb9cd8820c30bf2ee8"
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def read(name):return json.loads(Path("r39/"+name+".json").read_text())
def main():
    r=read("r39-report");rows=read("r39-ledger");ck=read("r39-checkpoint")
    assert digest(rows)==r["ledger_sha256"]=="f3d1e9bd075bc781ad7104b0ae17506ce4a57bd8a20bd90806e0807bcb266d02"
    ck["pool"]={int(k):v for k,v in ck["pool"].items()}
    for k in ("weights","updates","confidence","lr"):ck["conductor"][k]={int(h):v for h,v in ck["conductor"][k].items()}
    ck["conductor"]["brain"]["memory"]={int(k):v for k,v in ck["conductor"]["brain"]["memory"].items()}
    assert digest(ck)==r["checkpoint_sha256"]=="4a9854dface5d97cf77c0f4a00c20d426e5f4f25769eccb7054b14ef2a4c2813"
    assert len(ck["pool"])==37 and sum(x["model"]["updates"] for x in ck["pool"].values())==1403
    assert ck["shared"]["updates"]==2017 and sum(ck["conductor"]["updates"].values())==2262
    assert all(digest(x["decision"])==x["decision_sha256"] for x in rows)
    a,b=rows[-2]["quota"],rows[-1]["quota"]
    delta=b["x-credits-used"]-a["x-credits-used"]
    runs=r["runs"];n=sum(x["settlements"] for x in runs)
    mae=sum(x["settlements"]*x["mae_bps"] for x in runs)/n
    baseline=sum(x["settlements"]*x["baseline_mae_bps"] for x in runs)/n
    p=r["challenges"][0]["pairs"]
    nov=[x["novelty_difference"] for x in p];speed=[x["unique_per_second_difference"] for x in p]
    src=subprocess.check_output(["git","show",TARGET+":tools/swarm_live_r391.py"],text=True)
    ast.parse(src)
    assert "MAX_CREDITS=" not in src and 'MAX_SECONDS=19800' in src
    findings=[
      {"id":"EGO-SWARM-01","severity":"HIGH","verdict":"FAIL","evidence":{"mae":mae,"baseline":baseline,"regression_pct":100*(mae/baseline-1)},"repair":"AUTODIDACT: matched prequential price baselines, retain only independently verified gains"},
      {"id":"EGO-SWARM-02","severity":"HIGH","verdict":"HOLD","evidence":{"novelty_median_delta":statistics.median(nov),"novelty_wins":sum(x>0 for x in nov),"throughput_wins":sum(x>0 for x in speed),"pairs":len(p)},"repair":"AIFC: interleaved matched controls and uncertainty; do not equate novelty with intelligence"},
      {"id":"EGO-SWARM-03","severity":"HIGH","verdict":"HOLD","evidence":{"previous_quota":a,"rejected_quota":b,"delta":delta,"receipt":rows[-1]["receipt_sha256"]},"repair":"KEY: account deltas do not identify caller; require provider-side usage receipt or shared lock across all consumers"},
      {"id":"EGO-SWARM-04","severity":"MEDIUM","verdict":"HOLD","evidence":{"controller_snapshot_keys":list(ck["conductor"]["brain"]),"missing":["arp","q","energy","tension","mood","trend","last"]},"repair":"NIMB: persist full conductor state, phase, counters, pending forecasts with boundary invalidation"},
      {"id":"EGO-SWARM-05","severity":"HIGH","verdict":"HOLD","evidence":{"eligible_pool_each_run":"eligible=set(pool)" in src,"forecast_conditioned_credit_choice":"c.choose(" in src,"acceptance":"novelty only"},"repair":"SWARM: distinguish selected roster from sample count; compare forecast-conditioned selection and guard loss/throughput"},
      {"id":"EGO-SWARM-06","severity":"HIGH","verdict":"HOLD","evidence":{"final_R391_result":"UNKNOWN","durable_midrun_checkpoint":"not established"},"repair":"BEACON/NIMB: periodic checkpoint receipts; inspect actual R391 artifact before any new decision"}
    ]
    old=review(PREV,{"SCIENTIFIC_FALSIFICATION":{"verdict":"FAIL","receipt_sha256":r["ledger_sha256"],"change_sha":PREV},"CONTINUAL_LEARNING":{"verdict":"PASS","receipt_sha256":r["checkpoint_sha256"],"change_sha":PREV}})
    new=review(TARGET,{},old)
    out={"schema":"janus.ego.swarm.shadow.audit.v1","target":TARGET,"previous":PREV,"status":"AUDIT_COMPLETE__NATIVE_HOLD","ledger_integrity":"PASS","checkpoint_integrity":"PASS","evidence_independence":"NOT_ESTABLISHED","prior_review":old,"review":new,"findings":findings,"external_market_credits":0,"gs_changed":False,"ego_tears":"LOCKED","authority":False}
    out["audit_sha256"]=seal(out)
    Path("ego-swarm-audit.json").write_text(json.dumps(out,indent=2)+"\n")
    print("EGO_SWARM_REPORT "+json.dumps(out,separators=(",",":")),flush=True)
if __name__=="__main__":main()
