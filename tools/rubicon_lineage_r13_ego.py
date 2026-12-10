"""Recompute R1.3 counts and original EGO shadow review. Not independent custody."""
import json,os,sys
from pathlib import Path
from tools.beacon_external_receiver import check,seal
sys.path.insert(0,str(Path("inputs/ego/research/ego").resolve()))
from critic import review
p=json.loads(Path("inputs/candidate/r13-lineage.json").read_bytes());check(p)
assert p["head"]==os.environ["GITHUB_SHA"] and p["run_id"]==os.environ["GITHUB_RUN_ID"]
r=p["rows"];assert len(r)==70 and len({(x["key"],x["family"]) for x in r})==70
assert p["baseline_correct"]==sum(x["baseline"]==x["expected"] for x in r)
assert p["candidate_correct"]==sum(x["candidate"]==x["expected"] for x in r)
assert p["losses"]==sum(x["baseline"]==x["expected"] and x["candidate"]!=x["expected"] for x in r)
assert p["wins"]==sum(x["baseline"]!=x["expected"] and x["candidate"]==x["expected"] for x in r)
assert p["candidate_correct"]==len(r) and p["losses"]==0 and p["provider_calls"]==0 and not p["production_authority"]
e=review(p["head"],{"AUTONOMOUS_ENGINEERING":{"verdict":"UNKNOWN","receipt_sha256":p["sha256"],"change_sha":p["head"]}})
assert e["results"]["AUTONOMOUS_ENGINEERING"]["verdict"]=="UNKNOWN" and not e["independent_verification"]
out=seal({"candidate_receipt":p["sha256"],"ego":e,"status":"COUNTS_RECOMPUTED_SHARED_AUTHORSHIP","snap":"HOLD_INDEPENDENT_CUSTODY","gs_delta":0})
Path("r13-ego.json").write_text(json.dumps(out,sort_keys=True)+"\n")
print(json.dumps(out,sort_keys=True))
