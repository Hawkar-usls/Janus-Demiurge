"""Bounded two-VM capacity measurement, reusing the immutable SPAWNCH R1.7 worker.
No synthetic births, no provider calls, no production promotion.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
NATIVE=ROOT/"_native_source"
OLD=ROOT/"_agent_source"
PARENT_MANIFEST="100572b6d2a2546bc5e981e0117db2bdba3aaa238a9d3ba22ae0c47d7270456f"
PARENT_REPORT="2be01bb3e8a02e170623ed1d8d24683413d7d31efa33e24bcbe1ac785cb6c092"
INCUMBENT="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
NATIVE_COMMIT="a95dd281494dd0146d0c450780b9cfa902764220"
COUNT=16
SHARDS=2
STEPS=240
BUDGET=600
def canon(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(p.read_bytes())
def write(p,d):p.write_bytes(canon(d)+b"\n")
def require(ok,why):
    if not ok:raise ValueError(why)
def read(p):return json.loads(p.read_bytes())
def seal(x):return {**x,"receipt_sha256":sha(canon(x))}
def unseal(x):return x["receipt_sha256"]==sha(canon({k:v for k,v in x.items() if k!="receipt_sha256"}))
def stop(proc):
    if proc.poll() is None:
        try:os.killpg(proc.pid,signal.SIGTERM)
        except ProcessLookupError:pass
def kill(proc):
    if proc.poll() is None:
        try:os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:pass
def shard(index,out,parent):
    import psutil
    require(index in range(SHARDS),"SHARD")
    out.mkdir(parents=True,exist_ok=False)
    report=read(parent/"continuous-report.json")
    require(report["receipt_sha256"]==PARENT_REPORT and unseal(report),"PARENT_RECEIPT")
    require(report["next_parent_manifest"]==PARENT_MANIFEST and report["next_parent_path"]=="pair-22-baseline","PARENT_PATH")
    source=parent/"pair-22-baseline"
    require(digest(source/"population-manifest.json")==PARENT_MANIFEST,"POPULATION_HASH")
    rows=read(source/"population-manifest.json")
    require(len(rows)==4096 and len({r["id"] for r in rows})==4096 and {r["index"] for r in rows}==set(range(4096)),"POPULATION")
    checkpoint=NATIVE/"janus_model/checkpoints/promoted.pt"
    require(digest(checkpoint)==INCUMBENT,"PARENT_WEIGHT")
    corpus=NATIVE/"runtime/corpus"
    manifest=read(corpus/"corpus_manifest.json")
    require(manifest["keymaster_contributor_count"]==8,"KEYMASTER_8")
    # Do not touch the 16 UUIDs trained in R1.7. Select disjoint historical indices.
    assigned=[r for r in sorted(rows,key=lambda r:r["index"]) if 16+index*COUNT<=r["index"]<16+(index+1)*COUNT]
    require(len(assigned)==COUNT,"ASSIGNMENT")
    vm=psutil.virtual_memory()
    require(vm.total>=14*1024**3 and vm.available>=10*1024**3,"RUNNER_HEADROOM")
    started=time.monotonic()
    machine=sha(Path("/proc/sys/kernel/random/boot_id").read_bytes())
    jobs=[];reason=None;peak=0
    for r in assigned:
        source_agent=source/"parked"/f'{r["index"]}.json'
        require(digest(source_agent)==r["sha256"],"AGENT_SOURCE_HASH")
    try:
        for r in assigned:
            i=r["index"];source_agent=source/"parked"/f"{i}.json"
            dest=out/f"agent-{i:04d}"
            log=(out/f"agent-{i:04d}.log").open("w")
            cmd=[sys.executable,str(NATIVE/"research/stress/native_neural_stress_r17.py"),
                "--worker","--out",str(dest),"--agent",str(source_agent),"--agent-sha",r["sha256"],
                "--checkpoint",str(checkpoint),"--agent-source",str(OLD),"--stage","11","--index",str(i)]
            p=subprocess.Popen(cmd,cwd=NATIVE,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            jobs.append({"r":r,"p":p,"dest":dest,"log":log,"start":time.time(),"end":None,"source":source_agent})
        while True:
            rss=0;active=0
            for j in jobs:
                p=j["p"]
                if p.poll() is not None:
                    if j["end"] is None:j["end"]=time.time()
                    continue
                active+=1
                try:
                    q=psutil.Process(p.pid)
                    rss+=q.memory_info().rss+sum(c.memory_info().rss for c in q.children(recursive=True))
                except (psutil.NoSuchProcess,psutil.AccessDenied):pass
            peak=max(peak,rss)
            if not active:break
            vm=psutil.virtual_memory()
            if vm.available<vm.total*.22 or rss>vm.total*.70:reason="MEMORY_GUARD"
            if time.monotonic()-started>BUDGET:reason="TIME_GUARD"
            if reason:break
            time.sleep(.25)
    finally:
        for j in jobs:stop(j["p"])
        if any(j["p"].poll() is None for j in jobs):time.sleep(1)
        for j in jobs:
            kill(j["p"]);j["p"].wait();j["log"].close()
            if j["end"] is None:j["end"]=time.time()
    receipts=[];failures=[]
    for j in jobs:
        r=j["r"];dest=j["dest"];i=r["index"]
        if j["p"].returncode!=0 or not (dest/"worker.json").is_file():
            failures.append({"index":i,"uuid":r["id"],"returncode":j["p"].returncode})
            continue
        worker=read(dest/"worker.json")
        require(worker["uuid"]==r["id"] and worker["index"]==i and worker["steps"]==STEPS,"WORKER_IDENTITY")
        require(worker["source_digest"]==manifest["source_digest"] and worker["parent_weights_sha256"]==INCUMBENT,"INPUT_BINDING")
        require(worker["changed_tensor_elements_including_tied_aliases"]>0 and worker["gs"] is None,"WORKER_EVIDENCE")
        require(digest(dest/"agent.json")==worker["agent_sha256"],"AGENT_STATE")
        # The original worker already verifies the actual typed state and gradient trace.
        # Preserve it even when the candidate was rejected by the original gate.
        import shutil
        shutil.copyfile(j["source"],dest/"parent-agent.json")
        require(digest(dest/"parent-agent.json")==r["sha256"],"PARENT_AGENT_COPY")
        files=["parent-agent.json","agent.json","worker.json","training.json","continuity/latest.json","continuity/latest-receipt.json"]
        if (dest/"candidate.pt").is_file():files.append("candidate.pt")
        files={name:digest(dest/name) for name in files}
        receipts.append({"uuid":r["id"],"index":i,"started_epoch":j["start"],"finished_epoch":j["end"],
           "worker":worker,"files":files,"historical_gs":None,"gs":None,
           "gs_status":"UNKNOWN_NOT_INDEPENDENTLY_MEASURED","production_weights_changed":False})
    result=seal({"schema":"janus.spawnch.distributed.shard.v1","run_id":os.environ["GITHUB_RUN_ID"],
        "attempt":os.environ["GITHUB_RUN_ATTEMPT"],"shard":index,"machine":machine,"native_commit":NATIVE_COMMIT,
        "parent_manifest":PARENT_MANIFEST,"population_preserved":4096,"parent_weights":INCUMBENT,
        "source_digest":manifest["source_digest"],"train_sha256":digest(corpus/"train.txt"),"holdout_sha256":digest(corpus/"holdout.txt"),
        "corpus_manifest_sha256":digest(corpus/"corpus_manifest.json"),"assigned":COUNT,"completed":len(receipts),
        "peak_rss_bytes":peak,"runner_memory_bytes":vm.total,"stop_reason":reason,
        "elapsed_seconds":time.monotonic()-started,"receipts":receipts,"failures":failures,
        "provider_calls":0,"paid_compute_requested":False,"production_authority":False,"gs_delta":None})
    write(out/"SHARD.json",result)
    # Copy only evidence enumerated in the sealed manifest to the Git archive.
    ledger=out/"ledger";ledger.mkdir()
    shutil=__import__("shutil")
    shutil.copyfile(out/"SHARD.json",ledger/"SHARD.json")
    for r in receipts:
        stem=f'agent-{r["index"]:04d}'
        for name,h in r["files"].items():
            p=ledger/stem/name;p.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(out/stem/name,p)
            require(digest(p)==h,"ARCHIVE_COPY")
    total=sum(p.stat().st_size for p in ledger.rglob("*") if p.is_file())
    require(total<=300_000_000 and all(p.stat().st_size<=25_000_000 for p in ledger.rglob("*") if p.is_file()),"ARCHIVE_BOUND")
    print("SPAWNCH_DISTRIBUTED_SHARD",json.dumps({k:v for k,v in result.items() if k!="receipts"},sort_keys=True),flush=True)

def aggregate(paths,out):
    data=[]
    for p in paths:
        r=read(p/"SHARD.json");require(unseal(r),"SHARD_SEAL")
        require(r["run_id"]==os.environ["GITHUB_RUN_ID"] and r["attempt"]==os.environ["GITHUB_RUN_ATTEMPT"],"RUN_BINDING")
        require(r["native_commit"]==NATIVE_COMMIT and r["parent_weights"]==INCUMBENT and r["parent_manifest"]==PARENT_MANIFEST,"PARENT_BINDING")
        require(r["completed"]==len(r["receipts"]) and r["assigned"]==COUNT,"COUNT")
        for a in r["receipts"]:
            require(a["index"] in range(16+r["shard"]*COUNT,16+(r["shard"]+1)*COUNT),"SHARD_ASSIGNMENT")
            require(a["worker"]["uuid"]==a["uuid"] and a["worker"]["steps"]==STEPS,"WORKER_BINDING")
            for name,h in a["files"].items():
                require(digest(p/f'agent-{a["index"]:04d}'/name)==h,"DURABLE_READBACK")
        data.append(r)
    require({r["shard"] for r in data}=={0,1} and len(data)==2,"SHARDS")
    agents=[a for r in data for a in r["receipts"]]
    require(len({a["uuid"] for a in agents})==len(agents) and len({a["index"] for a in agents})==len(agents),"DUPLICATE_AGENT")
    same_inputs=all(data[0][k]==data[1][k] for k in ("source_digest","train_sha256","holdout_sha256"))
    distinct_machines=len({r["machine"] for r in data})==2
    # Conservative interval excluding process-launch and polling margins.
    events=[]
    for a in agents:
        lo=a["started_epoch"]+1;hi=a["finished_epoch"]-1
        if hi>lo:events.extend([(lo,1),(hi,-1)])
    current=peak=0
    for _,delta in sorted(events,key=lambda x:(x[0],x[1])):
        current+=delta;peak=max(peak,current)
    if not distinct_machines or not same_inputs:peak=None
    full=len(agents)==32 and peak==32 and all(r["stop_reason"] is None for r in data)
    result=seal({"schema":"janus.spawnch.distributed.capacity.v1","run_id":os.environ["GITHUB_RUN_ID"],
       "attempt":os.environ["GITHUB_RUN_ATTEMPT"],"status":"MEASURED_32_OVERLAPPING_WORKERS" if full else "HOLD_OR_PARTIAL",
       "distinct_machines":distinct_machines,"identical_training_inputs":same_inputs,
       "completed_unique_agents":len(agents),"peak_overlapping_completed_worker_processes":peak,
       "gradient_steps":sum(a["worker"]["steps"] for a in agents),"original_population":4096,
       "candidate_admissions":sum(a["worker"]["candidate_status"]=="PROMOTED" for a in agents),
       "production_promotions":0,"hardware_ceiling_proven":False,"gs_delta":None,
       "individual_gs_status":"UNKNOWN","shards":[{k:r[k] for k in ("shard","machine","completed","peak_rss_bytes","stop_reason","receipt_sha256")} for r in data],
       "agents":[{"uuid":a["uuid"],"index":a["index"],"gs":None,"candidate_status":a["worker"]["candidate_status"],"parent_weights":INCUMBENT,"candidate_continuity_sha256":a["worker"]["candidate_continuity_sha256"],"biography_sha256":a["worker"]["agent_sha256"]} for a in agents]})
    write(out,result)
    print("SPAWNCH_DISTRIBUTED_CAPACITY",json.dumps({k:v for k,v in result.items() if k!="agents"},sort_keys=True),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="mode",required=True)
    s=sub.add_parser("shard");s.add_argument("--index",type=int,required=True);s.add_argument("--out",type=Path,required=True);s.add_argument("--parent",type=Path,required=True)
    a=sub.add_parser("aggregate");a.add_argument("--paths",type=Path,nargs=2,required=True);a.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.mode=="shard":shard(args.index,args.out.resolve(),args.parent.resolve())
    else:aggregate(args.paths,args.out)
