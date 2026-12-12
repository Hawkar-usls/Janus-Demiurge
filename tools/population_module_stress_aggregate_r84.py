"""Collect actual module and neural receipts, preserve scope."""
import json,os
from pathlib import Path
from collections import Counter
from janus_model.extensions.temporal_address import seal,verified
from tools.population_spawnch_aggregate_r79 import peak
def need(x,m):
    if not x:raise ValueError(m)
def main():
    run=os.environ["GITHUB_RUN_ID"];out=Path("runtime/r84-aggregate");out.mkdir(parents=True,exist_ok=True)
    receipts=[]
    for f in sorted(Path("runtime/r84-shards").glob("*/shard.json")):
        v=json.loads(f.read_bytes());need(verified(v) and v["run"]==run and v["source_commit"]==os.environ["GITHUB_SHA"] and v["attempt"]==1 and v["authority"] is False,"R84_SEAL")
        need(v["shard"] not in [x["shard"] for x in receipts] and 0<=v["shard"]<16,"R84_SHARD")
        rows=[r for w in v["records"] for g in w["groups"] for r in g["rows"]]
        need(len(rows)==v["candidates"] and sum(r["updates"] for r in rows)==v["updates"] and all(r["updates"]==8 and r["offset"]==36 and len(r["trace"])==8 for r in rows),"R84_ACCOUNTING")
        receipts.append(v)
    need(receipts,"R84_NO_RECEIPTS")
    rows=[r for v in receipts for w in v["records"] for g in w["groups"] for r in g["rows"]]
    need(len({r["id"] for r in rows})==len({r["tensor"] for r in rows})==len(rows),"R84_DUPLICATE")
    labels=[z for v in receipts for w in v["records"] for g in w["groups"] for z in g["labels"]]
    local={str(v["shard"]):peak([(t["start_ns"],t["end_ns"]) for w in v["records"] for g in w["groups"] for r in g["rows"] for t in r["trace"]]) for v in receipts}
    report=seal({"schema":"janus.demiurge.module_stress.r84.result.v1","run":run,"source_commit":os.environ["GITHUB_SHA"],"completed_shards":len(receipts),"planned_shards":16,"candidate_ceiling":960,"completed_candidates":len(rows),"gradient_updates":sum(r["updates"] for r in rows),"local_gate_pass":sum(r["local_gate"] for r in rows),"positive_labels":sum(z["gain"]>0 for z in labels),"document_labels":len(labels),"worker_processes_total":sum(v["workers"] for v in receipts),"local_gradient_overlap":local,"machine_id_distinct":len({v["machine_id_sha256"] for v in receipts}),"module_receipts_by_name":dict(Counter(k for v in receipts for k in v["module_receipts"])),"worker_errors":sum(len(v["errors"]) for v in receipts),"train_cpu_seconds":sum(r["train_cpu_seconds"] for r in rows),"shard_seals":[v["sha256"] for v in receipts],"scope":"explicit modules observed actual neural workload; no evidence all legacy modules execute; no model improvement attributed to observers, no physical machine identity claim; no production admission","authority":False,"production_promotion":False,"gs_delta":0})
    (out/"result.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n");(out/"shards.json").write_text(json.dumps(receipts,sort_keys=True,separators=(",",":"))+"\n")
    print("R84_RESULT",json.dumps(report),flush=True)
if __name__=="__main__":main()
