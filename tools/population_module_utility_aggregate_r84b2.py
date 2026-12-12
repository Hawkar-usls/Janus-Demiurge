import json,os
from pathlib import Path
from janus_model.extensions.temporal_address import seal,verified
def main():
    rows=[]
    for p in sorted(Path("runtime/r84b2-shards").glob("*/result.json")):
        r=json.loads(p.read_bytes())
        if not (verified(r) and r["run"]==os.environ["GITHUB_RUN_ID"] and r["source_commit"]==os.environ["GITHUB_SHA"] and r["authority"] is False and r["replicate"] in (0,1) and r["replicate"] not in [x["replicate"] for x in rows]):raise ValueError("R84B2_SEAL")
        rows.append(r)
    if not rows:raise ValueError("R84B2_NO_EVIDENCE")
    valid=[r for r in rows if r["exact_tensor_trace_metric_parity"] is True]
    out=Path("runtime/r84b2-aggregate");out.mkdir(parents=True,exist_ok=True)
    result=seal({"schema":"janus.module.utility.r84b2a.aggregate.v1","run":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"],"completed_pairs":len(rows),"comparable_parity_pairs":len(valid),"gradient_updates":sum(r["gradient_updates"] for r in rows),"summaries":[{"replicate":r["replicate"],"order":r["order"],"parity":r["exact_tensor_trace_metric_parity"],"arms":{k:{a:b for a,b in v.items() if a not in ("records","observations")} for k,v in r["arms"].items()},"delta_positive_protected_updates":r["delta_positive_protected_updates"],"delta_cpu_seconds":r["delta_cpu_seconds"],"seal":r["sha256"]} for r in rows],"authority":False,"production_promotion":False,"gs_delta":0})
    for name,data in [("result.json",result),("pairs.json",rows)]:
        (out/name).write_text(json.dumps(data,sort_keys=True,separators=(",",":"))+"\n")
    print("R84B2_AGG",result["sha256"],result["gradient_updates"],len(valid),flush=True)
if __name__=="__main__":main()
