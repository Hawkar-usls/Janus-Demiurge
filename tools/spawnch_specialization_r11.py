"""Paired specialization experiment on real KEYMASTER records and R1 agent identities.
Uses the pinned original trainer and typed continuation. No live link or GS claims.
"""
import hashlib,json,os,sys,time,subprocess,signal,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
N=ROOT/"_native_source"
R=N/"runtime"
C=R/"corpus"
P=N/"janus_model/checkpoints/promoted.pt"
INC="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
PREF=("TOPA","LAPIS","DEMI_HEAD","FUNDAMENTUM","FAST_CAT_SHAITAN","TRANCEPTION","IO_PUBLIC","AURA_ORACLE")
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):return sha(p.read_bytes())
def canon(d):return json.dumps(d,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def read(p):return json.loads(p.read_bytes())
def put(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(canon(d)+b"\n")
def seal(d):return {**d,"receipt_sha256":sha(canon(d))}
def verify(d):return d["receipt_sha256"]==sha(canon({k:v for k,v in d.items() if k!="receipt_sha256"}))
def req(x,m):
    if not x:raise ValueError(m)
def cut(b,n):return b[:n].decode("utf-8",errors="ignore").encode()
def prepare(out):
    base=read(C/"corpus_manifest.json")
    km=read(R/"keymaster/manifest.json")
    req(km["status"]=="READY_8_OF_8" and digest(R/"keymaster/training.txt")==km["training_pack_sha256"],"KEYMASTER")
    rows={x["id"]:x for x in km["contributors"]}
    registry_hashes={r["sha256"] for r in base["records"]}
    anchor=digest(N/"janus_model/eval/JANUS_ANCHOR_EVAL-v1.txt")
    seen=set(registry_hashes)|{anchor}
    domains={}
    for name in PREF:
        row=rows[name];pack=(R/"keymaster/packs"/(name+".txt")).read_bytes()
        req(sha(pack)==row["training_pack_sha256"],"PACK_DIGEST")
        chunks=[];offset=0
        for f in row["selected_files"]:
            size=f["contributed_bytes"];b=pack[offset:offset+size];offset+=size
            if f["sha256"] in seen or not b.endswith(b"</JANUS_KEYMASTER_RECORD>\n"):continue
            seen.add(f["sha256"])
            chunks.append((f,b))
        req(offset==len(pack),"PACK_LAYOUT")
        # Hold out a distinct real complete source record; never train on it.
        options=[(f,b) for f,b in chunks if len(b)>=2048 and sum(len(z) for g,z in chunks if g["sha256"]!=f["sha256"])>=8192]
        if not options:continue
        h,hb=min(options,key=lambda z:z[0]["sha256"])
        tr=[(f,b) for f,b in chunks if f["sha256"]!=h["sha256"]]
        domains[name]=(row,tr,h,hb)
        if len(domains)==4:break
    req(len(domains)==4,"HOLD_INSUFFICIENT_DISTINCT_COMPLETE_DOMAIN_RECORDS")
    # Same 240 steps, batch size, seed per pair; equal domain-byte budget up to UTF-8 boundary.
    cap=min(32000,min(sum(len(b) for f,b in d[1]) for d in domains.values()))
    cap=cap//4*4
    req(cap>=8192,"DOMAIN_BYTES")
    common=cut((C/"registry_train.txt").read_bytes(),cap)
    mixed=b"".join(cut(b"".join(b for f,b in d[1]),cap//4) for d in domains.values())
    plan={"schema":"janus.spawnch.specialization.plan.v1","common_sha256":sha(common),"mixed_sha256":sha(mixed),"domain_cap":cap,"source_digest":base["source_digest"],"general_holdout":digest(C/"holdout.txt"),"anchor":anchor,"domains":{}}
    all_train=set(registry_hashes)
    for name,(row,tr,h,hb) in domains.items():
        all_train.update(f["sha256"] for f,b in tr)
        target=out/name;target.mkdir(parents=True)
        train=cut(b"".join(b for f,b in tr),cap)
        (target/"domain-holdout.txt").write_bytes(hb)
        for arm,material in (("SPECIALIST",train),("MIXED",mixed)):
            dest=target/arm;dest.mkdir()
            raw=common+material
            (dest/"train.txt").write_bytes(raw)
            m={**base,"source_digest":sha(canon([base["source_digest"],name,arm,sha(raw)])),
                "source_digest_scope":"BOUNDED_SPECIALIZATION_RESEARCH_NOT_FULL_KEYMASTER_CORPUS",
                "train_bytes":len(raw),"specialization_arm":arm,
                "actual_train_sha256":sha(raw)}
            put(dest/"manifest.json",m)
        plan["domains"][name]={"repository":row["repository"],"commit":row["head_sha"],
           "train_source_hashes":[f["sha256"] for f,b in tr],"heldout_source_hash":h["sha256"],
           "heldout_path":h["path"],"heldout_sha256":sha(hb),
           "specialist_train_sha256":digest(target/"SPECIALIST/train.txt"),"mixed_train_sha256":digest(target/"MIXED/train.txt")}
    req(all(d["heldout_source_hash"] not in all_train for d in plan["domains"].values()),"EXACT_SOURCE_LEAKAGE")
    put(out/"PLAN.json",seal(plan))
    return read(out/"PLAN.json")
def worker(job):
    name,arm,index,seed,old,out,plan_root=job
    import torch
    sys.path.insert(0,str(N))
    from janus_model.train_registry import load_checkpoint,eval_loss,tokens,JanusTinyTransformer
    from janus_model.extensions import native_continuity as nc
    from janus_model.eval_contract import EVAL_BATCHES,EVAL_BATCH_SIZE,contract_identity
    torch.set_num_threads(1)
    dest=out/f"agent-{index:04d}";dest.mkdir()
    prior=read(old/"SHARD.json");req(verify(prior),"PRIOR_SEAL")
    r=next(a for a in prior["receipts"] if a["index"]==index)
    prev=old/f"agent-{index:04d}"
    req(r["worker"]["candidate_status"]=="REJECTED" and r["worker"]["parent_weights_sha256"]==INC,"PROTECTED_PARENT")
    for path in ("agent.json","parent-agent.json"):
        req(digest(prev/path)==r["files"][path],"BIOGRAPHY_HASH")
        shutil.copyfile(prev/path,dest/("previous-"+path))
    agent=read(prev/"agent.json")
    req(agent["fields"]["id"]==r["uuid"],"UUID")
    data=plan_root/name/arm
    train=data/"train.txt";manifest=data/"manifest.json"
    cmd=[sys.executable,"-m","janus_model.train_registry","--train",str(train),"--holdout",str(C/"holdout.txt"),"--corpus-manifest",str(manifest),"--incumbent",str(P),"--out",str(dest/"candidate.pt"),"--receipt",str(dest/"training.json"),"--steps","240","--batch-size","12","--lr","0.0001","--seed",str(seed),"--continuity-dir",str(dest/"continuity"),"--continuity-interval","40"]
    start=time.monotonic()
    with (dest/"train.log").open("w") as log:
        p=subprocess.run(cmd,cwd=N,stdout=log,stderr=subprocess.STDOUT,timeout=360)
    req(p.returncode in (0,2),"TRAINER_EXIT")
    t=read(dest/"training.json");req(t["steps"]==240 and t["training_seed"]==seed and t["parent_checkpoint_sha256"]==INC and t["source_digest"]==read(manifest)["source_digest"],"TRAIN_RECEIPT")
    m=read(dest/"continuity/latest.json")["manifest"]
    state,receipt=nc.read(dest/"continuity",m["identity"],m["sha256"])
    req(receipt["step"]==240 and len(state["trace"])==240,"CONTINUITY")
    parent,_=load_checkpoint(P,expected_sha256=INC)
    candidate=JanusTinyTransformer(parent.config);candidate.load_state_dict(state["model"],strict=True)
    changed=sum(int(torch.count_nonzero(v!=state["model"][k])) for k,v in parent.state_dict().items())
    req(changed>0 and all(bool(torch.isfinite(v).all()) for v in state["model"].values()),"WEIGHT_CHANGE")
    domain={}
    for n in read(plan_root/"PLAN.json")["domains"]:
        stream=tokens(plan_root/n/"domain-holdout.txt")
        domain[n]={"before":eval_loss(parent,stream,EVAL_BATCHES,EVAL_BATCH_SIZE,77291),
                   "after":eval_loss(candidate,stream,EVAL_BATCHES,EVAL_BATCH_SIZE,77291)}
    result={"uuid":r["uuid"],"index":index,"domain":name,"arm":arm,"seed":seed,"steps":240,
       "changed_tensor_elements":changed,"parent_weights":INC,"previous_biography_sha256":r["files"]["agent.json"],
       "previous_rejected_continuity":r["worker"]["candidate_continuity_sha256"],
       "candidate_continuity":m["sha256"],"domain_loss":domain,
       "general_before":t["incumbent_eval_loss"],"general_after":t["candidate_eval_loss"],
       "anchor_before":t["incumbent_anchor_eval_loss"],"anchor_after":t["candidate_anchor_eval_loss"],
       "native_gate":t["status"],"native_reason":t["promotion_reason"],"gs":None,
       "production_promotion":False,"seconds":time.monotonic()-start}
    files=["previous-agent.json","previous-parent-agent.json","training.json","continuity/latest.json","continuity/latest-receipt.json"]
    if (dest/"candidate.pt").is_file():files.append("candidate.pt")
    result["files"]={p:digest(dest/p) for p in files}
    put(dest/"RESULT.json",seal(result))
    print("SPECIALIZATION_AGENT",json.dumps({k:v for k,v in result.items() if k!="files"}),flush=True)
def shard(shard,out):
    req(shard in (0,1),"SHARD")
    req(digest(P)==INC,"PARENT")
    out.mkdir(parents=True,exist_ok=False);plan_root=out/"plan";plan_root.mkdir()
    plan=prepare(plan_root)
    old=ROOT/"_prior"
    prior=read(old/"SHARD.json");req(verify(prior) and prior["shard"]==shard and prior["run_id"]=="48348906180","PRIOR")
    jobs=[]
    for i,name in enumerate(plan["domains"]):
        for j,arm in enumerate(("SPECIALIST","MIXED")):
            jobs.append((name,arm,16+16*shard+2*i+j,20261210+100*shard+i,old,out,plan_root))
    # Eight processes maximum; each worker reuses exact native trainer. Separate processes avoid shared torch RNG.
    procs=[]
    try:
        for job in jobs:
            name,arm,index,seed,*_=job
            p=subprocess.Popen([sys.executable,__file__,"worker",name,arm,str(index),str(seed),str(out)],start_new_session=True)
            procs.append(p)
        import psutil
        start=time.monotonic()
        while any(p.poll() is None for p in procs):
            vm=psutil.virtual_memory()
            if vm.available<vm.total*.22 or time.monotonic()-start>480:raise RuntimeError("RESOURCE_GUARD")
            time.sleep(.5)
        req(all(p.returncode==0 for p in procs),"WORKER_FAILED")
    finally:
        for p in procs:
            if p.poll() is None:
                try:os.killpg(p.pid,signal.SIGTERM)
                except ProcessLookupError:pass
        for p in procs:
            try:p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                p.wait()
    results=[read(out/f"agent-{j[2]:04d}"/"RESULT.json") for j in jobs]
    req(all(verify(r) for r in results) and len({r["uuid"] for r in results})==8,"RESULTS")
    # Preserve sealed receipts and typed checkpoints; omit training texts from published artifact.
    for p in plan_root.rglob("*.txt"):p.unlink()
    put(out/"SHARD.json",seal({"schema":"janus.spawnch.specialization.shard.v1","run_id":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"shard":shard,"plan":plan,"agents":results,"gs_delta":None,"production_authority":False}))
def aggregate(paths,out):
    reports=[read(p/"SHARD.json") for p in paths]
    req(all(verify(r) and r["run_id"]==os.environ["GITHUB_RUN_ID"] and r["attempt"]==os.environ["GITHUB_RUN_ATTEMPT"] for r in reports),"SHARD_SEAL")
    req({r["shard"] for r in reports}=={0,1},"SHARDS")
    agents=[]
    for p,r in zip(paths,reports):
        for a in r["agents"]:
            req(verify(a),"AGENT_SEAL")
            for f,h in a["files"].items():req(digest(p/f"agent-{a['index']:04d}"/f)==h,"CHECKPOINT_READBACK")
            agents.append(a)
    req(len(agents)==16 and len({a["uuid"] for a in agents})==16,"AGENT_COUNT")
    same=reports[0]["plan"]==reports[1]["plan"]
    pairs=[]
    for r in reports:
        for name in r["plan"]["domains"]:
            s,c=[next(a for a in r["agents"] if a["domain"]==name and a["arm"]==arm) for arm in ("SPECIALIST","MIXED")]
            req(s["seed"]==c["seed"],"PAIRED_SEED")
            own=s["domain_loss"][name];ctrl=c["domain_loss"][name]
            # Original global promotion gate remains mandatory; domain gains alone are not skills.
            improved=own["after"]<own["before"]*.9995 and own["after"]<ctrl["after"]*.9995
            protected=all(v["after"]<=v["before"]*1.0005 for k,v in s["domain_loss"].items() if k!=name)
            passed=improved and protected and s["native_gate"]=="PROMOTED"
            pairs.append({"domain":name,"seed":s["seed"],"specialist":s["uuid"],"control":c["uuid"],"specialist_loss":own,"control_loss":ctrl,"domain_gain":improved,"other_domains_protected":protected,"native_gate":s["native_gate"],"eligible_for_independent_review":passed})
    result=seal({"schema":"janus.spawnch.specialization.r11","run_id":os.environ["GITHUB_RUN_ID"],
       "status":"MEASURED_PUBLIC_DOMAIN_LOSS_NOT_SKILL_ATTESTATION" if same else "HOLD_INPUT_DRIFT",
       "matched_source_plans":same,"agents":agents,"pairs":pairs,"gradient_steps":sum(a["steps"] for a in agents),
       "eligible_for_independent_review":sum(p["eligible_for_independent_review"] for p in pairs) if same else 0,
       "gs_delta":None,"knowledge_exchange_admitted":False,"production_promotions":0,
       "limitations":["public source-file holdout, not blind semantic exam","exact source hash separation, not semantic deduplication","lower LR than R1 in both arms","no EGO or SNAP independent measurement"]})
    put(out,result)
    print("SPECIALIZATION_RESULT",json.dumps({k:v for k,v in result.items() if k!="agents"}),flush=True)
if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="shard":shard(int(sys.argv[2]),Path(sys.argv[3]).resolve())
    elif mode=="worker":
        name,arm,index,seed,out=sys.argv[2:];out=Path(out)
        worker((name,arm,int(index),int(seed),ROOT/"_prior",out,out/"plan"))
    elif mode=="aggregate":aggregate([Path(sys.argv[2]),Path(sys.argv[3])],Path(sys.argv[4]))
    else:raise ValueError("MODE")
