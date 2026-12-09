"""Bounded restart gate for a three-organ research cycle; no scheduler or production authority."""
import argparse, hashlib, json, os, pathlib, subprocess, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ORGANS=("TOPA","SWARM","GENESIS")
SOURCE={"TOPA":"e76dc66da86804744596b32e333460fbffc4c97f9aba9a8da993d2ac5fd40d6e",
"SWARM":"7d014cda87f24a97ef01c409ffe2c1912af84fa3b9a0dec7dfa94a6c1a0c44e9",
"GENESIS":"7a984cc9b2c35f5a1f6b74db04faa48210a09121a2b04ab33cd887ff4213474c"}
REFS={"TOPA":"9c0d8adae171ec91317e33b6a95e3d0de3db9a96","SWARM":"566f09ee78f935a71d2fbf59d2626182fe46ad1a","GENESIS":"566f09ee78f935a71d2fbf59d2626182fe46ad1a"}
def digest(data):return hashlib.sha256(data).hexdigest()
def read(p):return json.loads(p.read_bytes())
def sealed(p,a):
    tmp=p.with_suffix(".tmp")
    tmp.write_bytes((json.dumps(a,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode())
    tmp.replace(p)
def require(cond,why):
    if not cond: raise RuntimeError(why)
def process(organ,prev_file,native,out,run):
    previous=read(prev_file)
    require(previous["schema"]=="janus.organ.resume.r1" and previous["organ"]==organ,"wrong source receipt")
    require(previous["cycle_id"]=="48303628384" and previous["source_snapshot"]==SOURCE[organ],"unexpected source cycle")
    require(previous["same_identity"] is True and previous["constructor_calls"]==0,"invalid source wake")
    sys.path.insert(0,str(native/"research/ancestral"))
    from native_agent_continuity_r11 import JanusAgent,wake,capture,canonical,sha,next_actions
    from universal_agent_genome_r2 import verify,genome
    g=previous["child"];verify(g)
    require(g["agent_id"]==previous["agent_id"] and g["generation"]==previous["child_generation"],"invalid source identity")
    old=JanusAgent.__init__
    def deny(*args,**kw): raise RuntimeError("constructor called")
    JanusAgent.__init__=deny
    try:
        actor=wake(g["native"])
        require(canonical(capture(actor))==canonical(g["native"]),"bad wake")
        actions=next_actions(actor); next_state=capture(actor)
        require(canonical(next_state)!=canonical(g["native"]),"no new state")
        child=genome(next_state,g["generation"]+1,sha(canonical(g)))
        verify(child)
        require(child["agent_id"]==g["agent_id"],"identity changed")
    finally: JanusAgent.__init__=old
    sealed(out,{"organ":organ,"cycle":run,"parent_receipt_sha256":digest(prev_file.read_bytes()),
        "agent_id":child["agent_id"],"generation":child["generation"],
        "parent_genome_sha256":child["parent_sha256"],"actions_sha256":sha(canonical(actions)),"child":child})
def dermodemon_ready(cursor, prior, native):
    """Admit only pinned native handlers with verified same-subject input receipts."""
    ready=[]
    for organ in ORGANS:
        if organ in cursor["completed"]:
            continue
        source=read(prior/(organ+".json"))
        require(source["schema"]=="janus.organ.resume.r1" and source["organ"]==organ
                and source["cycle_id"]=="48303628384" and source["source_snapshot"]==SOURCE[organ]
                and source["same_identity"] is True and source["constructor_calls"]==0,
                "unverified handler input: "+organ)
        require((native/REFS[organ]/"research/ancestral/native_agent_continuity_r11.py").is_file(),
                "pinned handler missing: "+organ)
        ready.append(organ)
    return tuple(ready)
def drive(a):
    run=os.environ["GITHUB_RUN_ID"]
    cursor=a.out/"cursor.json"
    if a.mode=="seed":
        require(not cursor.exists(),"not a new trial")
        a.out.mkdir(parents=True,exist_ok=True)
        sealed(cursor,{"cycle":run,"next":0,"completed":{}})
    if (a.out/"OWNER_STOP").exists():
        print("JANUS_RECOVERY_OWNER_STOP honored",flush=True)
        return 0
    d=read(cursor)
    require(d["cycle"]==run,"wrong run")
    require(set(d["completed"])==set(ORGANS[:d["next"]]),"invalid recovery cursor")
    for name,check in d["completed"].items():
        require(digest((a.out/(name+".json")).read_bytes())==check,"prior output bytes changed")
    key=read(a.out/"key.json")
    require(key["cycle_id"]==run and key["paid_budget"]==0 and key["providers"]==["public_github_cpu"],"invalid KEY budget")
    ready=dermodemon_ready(d,a.prior,a.native)
    if a.mode=="seed": ready=ready[:1] # intentional interruption in this test only
    print("JANUS_DERMODEMON_DISPATCH "+json.dumps({"cycle_id":run,"admitted":list(ready),
          "skipped_completed":sorted(d["completed"]),"mode":a.mode,"full_organism":False}),flush=True)
    stage=a.out/"pending"; stage.mkdir(exist_ok=True)
    def validate(path,organ):
        row=read(path); parent=read(a.prior/(organ+".json"))
        require(row["cycle"]==run and row["organ"]==organ and row["agent_id"]==parent["agent_id"],
                "candidate subject or scope mismatch")
        require(row["parent_receipt_sha256"]==digest((a.prior/(organ+".json")).read_bytes())
                and row["generation"]==parent["child_generation"]+1,"candidate parent mismatch")
    def prepare(organ):
        # Each worker owns exactly one immutable candidate path. Only the coordinator updates cursor.
        out=stage/(organ+".json")
        committed=a.out/(organ+".json")
        if committed.exists():
            validate(committed,organ)
            return committed
        if not out.exists():
            subprocess.run([sys.executable,__file__,"worker","--organ",organ,"--prior",str(a.prior),
                            "--native",str(a.native),"--out",str(stage)],check=True,timeout=30)
        validate(out,organ)
        return out
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures={organ:pool.submit(prepare,organ) for organ in ready}
        for organ,f in futures.items():
            candidate=f.result()
            if (a.out/"OWNER_STOP").exists():
                print("JANUS_RECOVERY_OWNER_STOP honored",flush=True)
                return 0
            out=a.out/(organ+".json")
            if candidate!=out: candidate.replace(out)
            d["completed"][organ]=digest(out.read_bytes());d["next"]+=1
            sealed(cursor,d)
        require(all(f.done() for f in futures.values()),"not all worker futures settled")
    if a.mode=="seed":
        print("JANUS_RECOVERY_TEST_INTERRUPT after="+ready[0],flush=True)
        return 75
    print("JANUS_SHARED_CACHE_ASYNC "+json.dumps({"cycle_id":run,"worker_tasks":list(ready),"writer":"single_commit_coordinator"}),flush=True)
    print("JANUS_RECOVERY_RESULT "+json.dumps({"cycle_id":run,"completed":d["completed"],
          "resumed_without_duplicate":True,"owner_stop_check":"covered separately",
          "production":False,"schedule_active":False}),flush=True)
    return 0
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["seed","resume","worker"])
    p.add_argument("--organ",choices=ORGANS);p.add_argument("--prior",type=Path,required=True)
    p.add_argument("--native",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.mode=="worker":
        process(a.organ,a.prior/(a.organ+".json"),a.native/REFS[a.organ],a.out/(a.organ+".json"),os.environ["GITHUB_RUN_ID"])
    else:sys.exit(drive(a))
