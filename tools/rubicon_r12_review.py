"""R1.2 verifier for historical R1.1 artifacts. Not an independent scientific witness."""
import hashlib,json,os,sys
from pathlib import Path
sys.path.insert(0,str(Path("inputs/ego/research/ego").resolve()))
from critic import review,seal
def require(ok,msg):
    if not ok: raise ValueError(msg)
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def digest(x):return hashlib.sha256(canonical(x)).hexdigest()
def main():
    receipts=[]
    for seed in (11031,11079):
        path=Path(f"inputs/r11/rubicon-r11-partial-{seed}/report.json")
        r=json.loads(path.read_bytes())
        require(digest({k:v for k,v in r.items() if k!="sha256"})==r["sha256"],"SEAL")
        require(r["run_id"]=="48604689909" and r["commit"]=="7d15a1a2c06331ffd157ddbe8af7ef783604d01e" and r["seed"]==seed,"BIND")
        require(r["status"]=="PARTIAL_NO_FOUR_ARM_VERDICT" and r["provider_calls"]==0 and not r["production_admitted"] and r["gs_delta"]==0,"SCOPE")
        rows=r["rows"]
        require(len(rows)==32 and len({x["case"]["id"] for x in rows})==32,"ROWS")
        require(digest([x["case"] for x in rows])==r["cases_sha256"],"CASE_SEAL")
        require(all(x["baseline"]["rollback_exact"] and x["B"]["rollback_exact"] for x in rows),"ROLLBACK")
        b=sum(x["baseline"]["success"] for x in rows); a=sum(x["B"]["success"] for x in rows)
        wins=sum(not x["baseline"]["success"] and x["B"]["success"] for x in rows)
        losses=sum(x["baseline"]["success"] and not x["B"]["success"] for x in rows)
        require((b,a,wins,losses)==(r["arms"]["B"]["baseline"],r["arms"]["B"]["score"],r["arms"]["B"]["wins"],r["arms"]["B"]["losses"]),"COUNTS")
        receipts.append({"seed":seed,"baseline":b,"candidate":a,"wins":wins,"losses":losses,"receipt":r["sha256"]})
    require(len({r["receipt"] for r in receipts})==2,"DISTINCT")
    # A single historical family and shared authorship cannot establish engineering PASS.
    target=os.environ["GITHUB_SHA"]
    ego=review(target,{"AUTONOMOUS_ENGINEERING":{"verdict":"UNKNOWN","receipt_sha256":seal(receipts),"change_sha":target}})
    require(ego["results"]["AUTONOMOUS_ENGINEERING"]["verdict"]=="UNKNOWN" and not ego["independent_verification"],"EGO_BOUND")
    report={"schema":"janus.rubicon.r12.preflight.review.v1","run_id":os.environ["GITHUB_RUN_ID"],"target":target,"historical_receipts":receipts,"ego":ego,"snap":"HOLD_NO_INDEPENDENT_CUSTODY","new_family_results":None,"provider_calls":0,"gs_delta":0,"production_admitted":False}
    report["sha256"]=digest(report)
    Path("r12-review.json").write_bytes(canonical(report)+b"\n")
    print(json.dumps(report,sort_keys=True))
if __name__=="__main__":main()
