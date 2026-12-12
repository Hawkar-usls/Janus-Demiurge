"""Aggregate exact source-bound R79 receipts; no invented concurrency."""
import json,os,hashlib,statistics
from pathlib import Path
from janus_model.extensions.temporal_address import seal,verified
def need(x,m):
    if not x:raise ValueError(m)
def peak(intervals):
    events=sorted([(t,d) for a,b in intervals for t,d in ((a,1),(b,-1))])
    active=best=0
    for t,d in events:active+=d;best=max(best,active)
    return best
def main():
    run=os.environ["GITHUB_RUN_ID"];out=Path("runtime/r79-aggregate");out.mkdir(parents=True,exist_ok=True)
    receipts=[]
    for f in sorted(Path("runtime/r79-shards").glob("*/shard.json")):
        v=json.loads(f.read_bytes())
        need(verified(v) and v["run"]==run and v["attempt"]==1 and v["source_commit"]==os.environ["GITHUB_SHA"] and v["authority"] is False and v["mode"]=="COLD_JUXTAPOSE_FULL","R79_SHARD_SEAL")
        need(v["shard"] not in [x["shard"] for x in receipts] and 0<=v["shard"]<16,"R79_SHARD_DUP")
        rows=[r for w in v["records"] for g in w["groups"] for r in g["rows"]]
        need(len(rows)==v["candidates"] and sum(r["updates"] for r in rows)==v["updates"] and all(r["updates"]==8 and r["offset"]==36 and len(r["trace"])==8 for r in rows),"R79_ACCOUNTING")
        receipts.append(v)
    need(receipts,"R79_NO_EVIDENCE")
    rows=[r for v in receipts for w in v["records"] for g in w["groups"] for r in g["rows"]]
    need(len({r["id"] for r in rows})==len({r["tensor"] for r in rows})==len(rows),"R79_DUPLICATE")
    labels=[z for v in receipts for w in v["records"] for g in w["groups"] for z in g["labels"]]
    # Across-runner clocks are not independently synchronized; report wall-clock
    # overlap as observational only. Same-machine overlap is locally measured.
    intervals=[(t["start_ns"],t["end_ns"]) for r in rows for t in r["trace"]]
    local={str(v["shard"]):peak([(t["start_ns"],t["end_ns"]) for w in v["records"] for g in w["groups"] for r in g["rows"] for t in r["trace"]]) for v in receipts}
    report=seal({"schema":"janus.population.spawnch.r79.result.v1","run":run,"source_commit":os.environ["GITHUB_SHA"],"planned_shards":16,"completed_shards":len(receipts),"machine_ids":len({v["machine_id_sha256"] for v in receipts}),"planned_candidates_ceiling":1280,"completed_candidates":len(rows),"unique_tensor_sets":len(rows),"gradient_updates":sum(r["updates"] for r in rows),"full_model_parameters":446208,"local_gate_pass":sum(r["local_gate"] for r in rows),"document_labels":len(labels),"positive_labels":sum(z["gain"]>0 for z in labels),"worker_processes_total":sum(v["workers"] for v in receipts),"local_gradient_overlap":local,"cross_host_timestamp_overlap_unattested":peak(intervals),"train_cpu_seconds":sum(r["train_cpu_seconds"] for r in rows),"shard_seals":[v["sha256"] for v in receipts],"scope":"independent full-model G3 descendants, sequential cohorts within each worker, no resident identity admission, no full candidate archive, cross-host clocks uncalibrated; actual available quota not absolute maximum","authority":False,"production_promotion":False,"independent_ego":False,"gs_delta":0})
    (out/"result.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    (out/"shards.json").write_text(json.dumps(receipts,sort_keys=True,separators=(",",":"))+"\n")
    print("R79_RESULT",json.dumps(report),flush=True)
if __name__=="__main__":main()
