"""Real native model stress: original training pipeline on admitted Registry corpus.
Each worker binds one inherited JanusAgent UUID to its own native transformer
candidate, using existing promoted weights; no synthetic SAT or surrogate weights.
No production changes. Bounded resource guard and durable run artifacts.
"""
import argparse, hashlib, json, os, pathlib, signal, subprocess, sys, time
ROOT=pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
PARENT_MANIFEST="100572b6d2a2546bc5e981e0117db2bdba3aaa238a9d3ba22ae0c47d7270456f"
PARENT_REPORT="2be01bb3e8a02e170623ed1d8d24683413d7d31efa33e24bcbe1ac785cb6c092"
INCUMBENT="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
TIERS=(1,2,4,8,16,32)
STEPS=240
BUDGET=1200
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def write(p,d):p.write_bytes(canon(d)+b"\n")
def worker(a):
    # Original trainer does all gradient updates and original frozen-anchor evaluation.
    out=a.out;out.mkdir(parents=True,exist_ok=False)
    seed=180000+a.stage*100+a.index
    args=[sys.executable,"-m","janus_model.train_registry","--train","runtime/corpus/train.txt","--holdout","runtime/corpus/holdout.txt","--corpus-manifest","runtime/corpus/corpus_manifest.json","--incumbent",str(a.checkpoint),"--out",str(out/"candidate.pt"),"--receipt",str(out/"training.json"),"--steps",str(STEPS),"--batch-size","12","--lr","0.0003","--seed",str(seed),"--continuity-dir",str(out/"continuity"),"--continuity-interval","40"]
    start=time.monotonic()
    with (out/"trainer.log").open("w") as log:
        p=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,timeout=600)
    require(p.returncode in (0,2),"native trainer failed")
    import torch
    from janus_model.train_registry import load_checkpoint
    from janus_model.extensions import native_continuity as continuity
    torch.set_num_threads(1)
    rec=json.loads((out/"training.json").read_bytes())
    require(rec["steps"]==STEPS and rec["training_mode"]=="CONTINUE_PROMOTED_WEIGHTS" and rec["claim_ceiling"]["own_weights_trained"] is True,"native training receipt")
    h=sha(a.checkpoint.read_bytes());require(rec["parent_checkpoint_sha256"]==h,"incumbent provenance")
    wrapper=json.loads((out/"continuity/latest.json").read_bytes())
    manifest=wrapper["manifest"]
    state,verified=continuity.read(out/"continuity",manifest["identity"],manifest["sha256"])
    require(verified["step"]==STEPS and len(state["trace"])==STEPS,"gradient trace")
    original,_=load_checkpoint(a.checkpoint,expected_sha256=h)
    before=original.state_dict();after=state["model"]
    require(set(before)==set(after),"tensor names")
    changed=sum(int(torch.count_nonzero(before[k]!=after[k]).item()) for k in before)
    require(changed>0 and all(bool(torch.isfinite(v).all()) for v in after.values()),"real weight change")
    accepted=rec["status"]=="PROMOTED"
    if accepted:require((out/"candidate.pt").is_file() and sha((out/"candidate.pt").read_bytes())==rec["candidate_checkpoint_sha256"],"accepted weight hash")
    # Bind the genuine inherited agent, not an invented replacement UUID.
    sys.path.insert(0,str(a.agent_source/"research/ancestral"))
    from native_agent_continuity_r11 import wake,capture,canonical,JanusAgent
    raw=a.agent.read_bytes();require(sha(raw)==a.agent_sha,"agent checkpoint")
    d=json.loads(raw);old=JanusAgent.__init__
    def deny(*args,**kwargs):raise AssertionError("birth on restore")
    JanusAgent.__init__=deny
    try:agent=wake(d)
    finally:JanusAgent.__init__=old
    require(canonical(capture(agent))==raw,"agent state continuity")
    # Only original trainer's accepted result changes the agent reward; no GS invented.
    agent.train_reward(float(accepted))
    (out/"agent.json").write_bytes(canonical(capture(agent)))
    result={"uuid":agent.id,"stage":a.stage,"index":a.index,"steps":STEPS,"changed_tensor_elements_including_tied_aliases":changed,
       "parameters":rec["parameter_count"],"source_digest":rec["source_digest"],"parent_weights_sha256":h,
       "candidate_continuity_sha256":manifest["sha256"],"candidate_status":rec["status"],
       "reason":rec["promotion_reason"],"holdout_before":rec["incumbent_eval_loss"],"holdout_after":rec["candidate_eval_loss"],
       "anchor_before":rec["incumbent_anchor_eval_loss"],"anchor_after":rec["candidate_anchor_eval_loss"],
       "agent_sha256":sha((out/"agent.json").read_bytes()),"gs":None,"seconds":time.monotonic()-start}
    write(out/"worker.json",result);print("NATIVE_NEURAL_AGENT",json.dumps(result),flush=True)
def orchestrate(a):
    import psutil
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    p=a.parent;report=json.loads((p/"continuous-report.json").read_bytes())
    require(report["receipt_sha256"]==PARENT_REPORT==sha(canon({k:v for k,v in report.items() if k!="receipt_sha256"})),"parent receipt")
    require(report["next_parent_manifest"]==PARENT_MANIFEST and report["next_parent_path"]=="pair-22-baseline","selected population")
    p=p/"pair-22-baseline";raw=(p/"population-manifest.json").read_bytes()
    require(sha(raw)==PARENT_MANIFEST,"population hash")
    rows=json.loads(raw);require(len(rows)==4096 and len({r["id"] for r in rows})==4096,"population")
    checkpoint=(ROOT/"janus_model/checkpoints/promoted.pt").resolve()
    require(sha(checkpoint.read_bytes())==INCUMBENT,"pinned actual promoted brain")
    # Keep all parent UUIDs; only the measured active subset gains neural candidates.
    agents={}
    for r in rows:
        f=p/"parked"/f'{r["index"]}.json';require(sha(f.read_bytes())==r["sha256"],"population checkpoint")
        if r["index"]<TIERS[-1]:agents[r["index"]]={"id":r["id"],"agent":f,"hash":r["sha256"],"weights":checkpoint}
    start=time.monotonic();summary=[];peak=0;stage=0
    def run(n,phase):
        nonlocal stage
        stage+=1;started=time.monotonic();jobs=[];reason=None;completed=[]
        for i in range(n):
            v=agents[i];dest=out/f"stage-{stage:02d}"/f"agent-{i:02d}";dest.parent.mkdir(exist_ok=True)
            cmd=[sys.executable,__file__,"--worker","--out",str(dest),"--agent",str(v["agent"]),"--agent-sha",v["hash"],"--checkpoint",str(v["weights"]),"--agent-source",str(a.agent_source),"--stage",str(stage),"--index",str(i)]
            log=(dest.parent/f"agent-{i:02d}.log").open("w")
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            jobs.append((i,proc,dest,log))
        peak_rss=0
        while any(proc.poll() is None for _,proc,_,_ in jobs):
            rss=0
            for _,proc,_,_ in jobs:
                try:
                    q=psutil.Process(proc.pid);rss+=q.memory_info().rss+sum(c.memory_info().rss for c in q.children(recursive=True))
                except (psutil.NoSuchProcess,psutil.AccessDenied):pass
            peak_rss=max(peak_rss,rss)
            vm=psutil.virtual_memory()
            if vm.available<vm.total*.22 or rss>vm.total*.70:reason="MEMORY_GUARD"
            if time.monotonic()-start>BUDGET:reason="TIME_GUARD"
            if reason:
                for _,proc,_,_ in jobs:
                    if proc.poll() is None:
                        try:os.killpg(proc.pid,signal.SIGTERM)
                        except ProcessLookupError:pass
                time.sleep(1)
                for _,proc,_,_ in jobs:
                    if proc.poll() is None:
                        try:os.killpg(proc.pid,signal.SIGKILL)
                        except ProcessLookupError:pass
                break
            time.sleep(.25)
        for i,proc,dest,log in jobs:
            rc=proc.wait();log.close()
            if rc==0 and (dest/"worker.json").is_file():
                r=json.loads((dest/"worker.json").read_bytes());require(r["uuid"]==agents[i]["id"],"UUID")
                completed.append(r)
                # Rejected weights retained in typed continuation artifact, not promoted.
                agents[i]["agent"]=dest/"agent.json";agents[i]["hash"]=r["agent_sha256"]
                if r["candidate_status"]=="PROMOTED":agents[i]["weights"]=dest/"candidate.pt"
            else:reason=reason or "WORKER_FAILURE"
        record={"stage":stage,"phase":phase,"concurrent_agents_requested":n,"completed_training_agents":len(completed),"gradient_steps":sum(r["steps"] for r in completed),
            "promoted_candidates":sum(r["candidate_status"]=="PROMOTED" for r in completed),"peak_process_tree_rss_bytes":peak_rss,
            "seconds":time.monotonic()-started,"stop_reason":reason,"agents":completed}
        summary.append(record);write(out/"stress-progress.json",summary)
        print("NATIVE_NEURAL_TIER",json.dumps({k:v for k,v in record.items() if k!="agents"}),flush=True)
        return reason is None and len(completed)==n
    for n in TIERS:
        if time.monotonic()-start>BUDGET-90:break
        if not run(n,"EXPAND"):break
        peak=n
    for n in reversed([x for x in TIERS if x<peak]):
        if time.monotonic()-start>BUDGET-90:break
        if not run(n,"CONTRACT"):break
    result={"schema":"janus.spawnch.native.neural.stress.r17","status":"MEASURED" if peak else "HOLD_NO_COMPLETE_TIER",
       "max_verified_parallel_training_workers":peak,"experiment_ceiling":TIERS[-1],"hardware_ceiling_proven":False,"original_population_preserved":4096,
       "training_steps_completed":sum(r["gradient_steps"] for r in summary),"unique_trained_uuids":len({a["uuid"] for r in summary for a in r["agents"]}),
       "stages":summary,"source":"actual native trainer and registry corpus","full_legacy_core":"HOLD","full_all_organs":"HOLD","production_admission":"HOLD","gs_delta":0}
    write(out/"native-neural-stress.json",result)
    print("NATIVE_NEURAL_STRESS",json.dumps({k:v for k,v in result.items() if k!="stages"}),flush=True)
    return 0 if peak else 1
def main():
    p=argparse.ArgumentParser();p.add_argument("--worker",action="store_true");p.add_argument("--out",type=pathlib.Path,required=True);p.add_argument("--parent",type=pathlib.Path);p.add_argument("--agent-source",type=pathlib.Path,required=True);p.add_argument("--agent",type=pathlib.Path);p.add_argument("--agent-sha");p.add_argument("--checkpoint",type=pathlib.Path);p.add_argument("--stage",type=int);p.add_argument("--index",type=int);a=p.parse_args()
    a.out=a.out.resolve();a.agent_source=a.agent_source.resolve()
    if a.worker:worker(a)
    else:sys.exit(orchestrate(a))
if __name__=="__main__":main()
