"""Real subprocess interruption and cross-job recovery of fixed lab tasks."""
import argparse,os,json,subprocess,sys,hashlib,time
from pathlib import Path
import recovery_policy as p
def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    raw=json.dumps(obj,sort_keys=True,indent=2)+"\n"
    if path.exists():assert path.read_text()==raw,"IMMUTABLE_CONFLICT"
    else:path.write_text(raw)
def run_task(t):
    return hashlib.sha256(("janus-r21-fixed-lab:"+t).encode()*4096).hexdigest()
def child(mode,t):
    if mode=="crash":
        print("READY",flush=True);time.sleep(60)
    if mode=="fail":sys.exit(7)
    print(run_task(t),flush=True)
def stage1(out):
    q=p.new(int(os.environ["GITHUB_RUN_ID"]),int(os.environ["GITHUB_RUN_ATTEMPT"]),os.environ["WORKER_COMMIT"])
    evidence={}
    for t in p.TASKS:
        token=p.claim(q,t);mode={"lab_a":"ok","lab_b":"fail","lab_c":"crash","lab_d":"ok"}[t]
        proc=subprocess.Popen([sys.executable,__file__,"child",mode,t],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        if mode=="crash":
            assert proc.stdout.readline().strip()=="READY";proc.kill();proc.wait(timeout=5)
            assert proc.returncode<0
            # Leave lease unresolved to exercise cross-job recovery.
            evidence[t]={"exit":proc.returncode,"token":token,"observed_child_exit":True,"state":"LEASED"}
        else:
            stdout,_=proc.communicate(timeout=10)
            if mode=="ok":assert proc.returncode==0 and stdout.strip()==run_task(t)
            else:assert proc.returncode==7
            p.finish(q,t,token,proc.returncode==0,stdout.strip())
            evidence[t]={"exit":proc.returncode,"token":token,"observed_child_exit":True,"state":q["tasks"][t]["state"]}
    assert p.pending(q)==["lab_b"]
    write(out/"interrupted.json",p.seal({"queue":q,"evidence":evidence,"scope":"LAB_ONLY"}))
def stage2(incoming,out):
    s=json.loads((incoming/"interrupted.json").read_text());assert p.verify(s)
    q=s["queue"];assert q["run"]==int(os.environ["GITHUB_RUN_ID"]) and q["attempt"]==int(os.environ["GITHUB_RUN_ATTEMPT"]) and q["head"]==os.environ["WORKER_COMMIT"]
    before={t:r["result"] for t,r in q["tasks"].items() if r["state"]=="DONE"}
    assert set(before)=={"lab_a","lab_d"}
    witness=s["evidence"]["lab_c"];assert witness["observed_child_exit"] is True and witness["exit"]<0
    p.recover(q,"lab_c",witness["token"],"LOCAL_CHILD_EXIT_VERIFIED")
    retry=p.pending(q);assert retry==["lab_b","lab_c"]
    for t in retry:
        token=p.claim(q,t);proc=subprocess.run([sys.executable,__file__,"child","ok",t],capture_output=True,text=True,timeout=10)
        assert proc.returncode==0 and proc.stdout.strip()==run_task(t)
        p.finish(q,t,token,True,proc.stdout.strip())
    assert not p.pending(q) and all(r["state"]=="DONE" for r in q["tasks"].values())
    assert all(q["tasks"][t]["result"]==v and q["tasks"][t]["attempts"]==1 for t,v in before.items())
    assert all(q["tasks"][t]["attempts"]==2 for t in retry)
    stale_rejected=0
    for t in p.TASKS:
        try:p.claim(q,t)
        except ValueError:stale_rejected+=1
    assert stale_rejected==4
    report=p.seal({"schema":"janus.mcp.r21.lab","run":q["run"],"attempt":q["attempt"],"head":q["head"],"prior_sha256":s["sha256"],"queue":q,"retry_tasks":retry,"completed_not_reexecuted":list(before),"replay_rejected":stale_rejected,"actual_child_exit":witness["exit"],"all_done":True,"new_training":False,"production_authority":False,"provider_calls":0,"gs_credit":0})
    write(out/"recovered.json",report);print("MCP_R21_RECOVERY="+json.dumps(report,sort_keys=True))
def main():
    if len(sys.argv)>1 and sys.argv[1]=="child":child(sys.argv[2],sys.argv[3]);return
    a=argparse.ArgumentParser();a.add_argument("stage",choices=("interrupt","recover"));a.add_argument("--out",type=Path,required=True);a.add_argument("--incoming",type=Path);v=a.parse_args()
    if v.stage=="interrupt":stage1(v.out)
    else:stage2(v.incoming,v.out)
if __name__=="__main__":main()
