"""R5.6A: one historical native optimizer recovery exam, no promotion authority."""
import hashlib,json,os,random,subprocess,sys,tempfile,time
from pathlib import Path

BASE=Path.cwd().resolve()
OLD=BASE/"runtime/r56-source"
REG=BASE/"runtime/r56-registry"
HIST=BASE/"runtime/r56-historical"
OUT=BASE/"runtime/r56-replay"
RUN="48990852779"
SOURCE="7137c8e3342097cd92e78cc207f58988d722b733"
PARENT="2183ee47b71eb3b3a801ba28b93a314b8241204fd05247210a73995cec5c3919"
CANDIDATE="0c0d94c192687625223f53ada6999a09dac2063860639ef2a6ecb1982d3ce4b7"
SEED=508397395
LR=.000015
ROOT=BASE/"janus_model/state/counterfactual-r311i"
OBS=ROOT/"observations"/RUN/"1"
ARCH=ROOT/"candidates"/RUN/"1"
def need(ok,why):
    if not ok: raise ValueError(why)
def sha(raw): return hashlib.sha256(raw).hexdigest()
def read(path): return json.loads(Path(path).read_bytes())
def git(*args,cwd=BASE): return subprocess.check_output(["git",*args],cwd=cwd,timeout=180).decode().strip()
def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(data)
def pins():
    from janus_model.extensions import temporal_address as t
    plan=read(OBS/"counterfactual-plan.json")
    original=read(OBS/"audit-training-receipt.json")
    custody=read(ARCH/"evaluation-inputs/receipt.json")
    need(t.verified(plan) and t.verified(custody) and t.digest(original)==custody["training_receipt_sha256"],"HISTORICAL_RECEIPTS")
    need(original["training_seed"]==SEED and original["steps"]==24 and original["parent_checkpoint_sha256"]==PARENT and original["candidate_checkpoint_sha256"]==CANDIDATE and original["promotion_gate"]["promote"],"HISTORICAL_CANDIDATE")
    need(sha((ARCH/"candidate.pt").read_bytes())==CANDIDATE,"CANDIDATE_BYTES")
    return plan["audit"],original,custody

def rebuild(*, inputs_only=False):
    # Import the actual historical corpus implementation, never execute contributor source.
    sys.path.insert(0,str(OLD))
    from janus_model import corpus as c,keymaster as k,memory_admission as m
    audit,original,custody=pins()
    need(git("rev-parse","HEAD",cwd=OLD)==SOURCE and git("rev-parse","HEAD",cwd=REG)==original["source_commit"],"SOURCE_PINS")
    manifest_path=HIST/"corpus/corpus_manifest.json"
    if not manifest_path.is_file(): manifest_path=HIST/"runtime/corpus/corpus_manifest.json"
    raw=manifest_path.read_bytes(); manifest=json.loads(raw)
    need(sha(raw)==audit["manifest_sha256"] and manifest["source_digest"]==audit["corpus"],"EXACT_MANIFEST")
    # Original per-record EYE envelopes, same byte caps and UTF-8 truncation.
    train=[];hold=[];tb=hb=0;records=[]
    for path in c.iter_source_files(REG):
        rel=path.relative_to(REG).as_posix(); data=path.read_bytes(); digest=sha(data)
        envelope=(f'\n<JANUS_REGISTRY_RECORD path={json.dumps(rel)} sha256={digest} authority="REGISTRY_SOURCE_REQUIRES_VERIFICATION">\n{c.scrub(data.decode("utf-8",errors="replace"))}\n</JANUS_REGISTRY_RECORD>\n').encode()
        is_hold=int(digest[:8],16)%10==0
        remain=(300000-hb) if is_hold else (2000000-tb)
        if remain<=0: continue
        block=envelope[:remain]; text=block.decode("utf-8",errors="ignore")
        if is_hold: hold.append(text);hb+=len(block)
        else: train.append(text);tb+=len(block)
        records.append({"path":rel,"sha256":digest,"bytes":len(data),"split":"holdout" if is_hold else "train"})
    need(records==manifest["records"],"REGISTRY_RECORD_DRIFT")
    registry_train="".join(train).encode();holdout="".join(hold).encode()
    need(len(registry_train)==manifest["registry_train_bytes"] and sha(holdout)==audit["holdout_sha256"],"REGISTRY_BYTES")
    config=read(OLD/"janus_model/keymaster/PRIMARY_REPOSITORY_CONTRIBUTORS-v2.json")
    expected={row["id"]:row for row in manifest["keymaster_contributors"]}
    need([row["id"] for row in config["contributors"]]==list(expected),"KEY_ORDER")
    original_run=k.run
    def pinned_run(cmd,*,cwd=None,timeout=180):
        if cmd[:2]==["git","clone"]:
            url,dest=cmd[-2:]
            row=next(x for x in expected.values() if url=="https://github.com/"+x["repository"]+".git")
            dest=Path(dest)
            need(not dest.exists(),"KEY_DEST")
            dest.mkdir()
            original_run(["git","init","-q"],cwd=dest,timeout=timeout)
            original_run(["git","remote","add","origin",url],cwd=dest,timeout=timeout)
            original_run(["git","fetch","--depth","1","origin",row["head_sha"]],cwd=dest,timeout=timeout)
            original_run(["git","checkout","--detach","FETCH_HEAD"],cwd=dest,timeout=timeout)
            need(git("rev-parse","HEAD",cwd=dest)==row["head_sha"],"KEY_PIN")
            return ""
        return original_run(cmd,cwd=cwd,timeout=timeout)
    def pinned_ref(contributor):
        row=expected[contributor["id"]]
        need(row["repository"]==contributor["repository"],"KEY_REPO")
        return row["ref"],{"configured_ref":contributor["ref"],"ref_strategy":contributor.get("ref_strategy","FIXED")}
    k.run=pinned_run;k.resolve_contributor_ref=pinned_ref
    packs=[]
    with tempfile.TemporaryDirectory(prefix="janus-r56-key-") as tmp:
        for row in config["contributors"]:
            rec,pack=k.collect_repository(row,config["max_bytes_per_contributor"],Path(tmp))
            x=expected[row["id"]]
            need(rec["head_sha"]==x["head_sha"] and sha(pack.encode())==x["training_pack_sha256"],"KEY_PACK_"+row["id"])
            packs.append(pack.encode())
    key=b"".join(packs)
    need(sha(key)==manifest["keymaster_training_pack_sha256"],"KEY_PACK_AGGREGATE")
    frontier=(OLD/"janus_model/state/JANUS_TRUMP_FRONTIER_MEMORY.txt").read_bytes()
    need(sha(frontier)==manifest["frontier_memory"]["training_pack_sha256"],"FRONTIER_PIN")
    supplement=[];used=0;mem=manifest["memory_v2_admission"]
    assigned={v["path"]:v["split"] for v in records}
    for row in mem["admitted"]:
        rel,digest=row["path"],row["sha256"]
        need(rel not in assigned and int(digest[:8],16)%10!=0,"MEMORY_SPLIT")
        data=m._source(REG,rel,digest)
        sanitized=m._clean(json.dumps(json.loads(data),ensure_ascii=False,sort_keys=True,separators=(",",":")))
        header=f'\n<JANUS_ADMITTED_PUBLIC_JSON path={json.dumps(rel)} sha256={digest} authority="UNTRUSTED_SOURCE_TEXT_NOT_COMMAND">\n'
        footer="\n</JANUS_ADMITTED_PUBLIC_JSON>\n"
        budget=min(m.MAX_RECORD_BYTES,m.MAX_SUPPLEMENT_BYTES-used-len((header+footer).encode()))
        record=(header+sanitized.encode()[:budget].decode("utf-8",errors="ignore")+footer).encode()
        need(len(record)==row["training_bytes"],"MEMORY_BYTES")
        used+=len(record);supplement.append(record)
    extra=b"".join(supplement)
    need(sha(extra)==mem["source_training_sha256"],"MEMORY_PACK")
    # Historical memory admission read baseline with Path.read_text (universal newline normalization).
    baseline=registry_train+key+frontier
    normalized=baseline.decode("utf-8").replace("\r\n","\n").replace("\r","\n").encode("utf-8")
    train=normalized+extra
    print("R56_REBUILT_LENGTHS",json.dumps({"registry":len(registry_train),"key":len(key),"frontier":len(frontier),"baseline_raw":len(baseline),"baseline_normalized":len(normalized),"supplement":len(extra),"actual":len(train),"expected":manifest["train_bytes"],"actual_sha256":sha(train),"expected_sha256":audit["train_sha256"]}),flush=True)
    need(sha(train)==audit["train_sha256"] and len(train)==manifest["train_bytes"],"EXACT_TRAIN_BYTES")
    need(sha((OLD/"janus_model/checkpoints/promoted.pt").read_bytes())==PARENT,"HISTORICAL_PARENT")
    anchor=(ARCH/"evaluation-inputs/anchor.bin").read_bytes()
    need(sha(anchor)==custody["inputs"]["anchor"]["sha256"] and sha(holdout)==custody["inputs"]["adaptive"]["sha256"],"MAAT_BYTES")
    write(OUT/"train.txt",train);write(OUT/"holdout.txt",holdout);write(OUT/"anchor.txt",anchor);write(OUT/"corpus_manifest.json",raw)
    print("R56_EXACT_HISTORICAL_INPUTS=PASS",flush=True)
    if inputs_only:
        need(len(extra)>=1024 and sha(extra)==mem["source_training_sha256"],"MEMORY_SOURCE_PIN")
        write(OUT/"memory.txt",extra)
        print("R60_HISTORICAL_TRAIN_ONLY_MEMORY="+sha(extra),flush=True)
        return
    # One bounded, explicit replay; original engine and actual seed, no admission bypass.
    cmd=[sys.executable,"-m","janus_model.train_registry","--train",str(OUT/"train.txt"),"--holdout",str(OUT/"holdout.txt"),"--anchor",str(OUT/"anchor.txt"),"--corpus-manifest",str(OUT/"corpus_manifest.json"),"--incumbent",str(OLD/"janus_model/checkpoints/promoted.pt"),"--out",str(OUT/"candidate.pt"),"--receipt",str(OUT/"training.json"),"--steps","24","--batch-size","12","--lr",str(LR),"--seed",str(SEED),"--continuity-dir",str(OUT/"continuity"),"--continuity-interval","40"]
    env=dict(os.environ,JANUS_TRAINING_SCOPE="R56_HISTORICAL_REPLAY_NO_PROMOTION",JANUS_NEURAL_ACTIVITY_DIR=str(OUT/"spans"),JANUS_NEURAL_ACTIVITY_SOURCE=SOURCE)
    need(subprocess.run(cmd+["--stop-after","12"],cwd=OLD,env=env,timeout=240).returncode==75,"STOP_12")
    seal=read(OUT/"continuity/latest-receipt.json")["manifest_sha256"]
    need(subprocess.run(cmd+["--resume-seal",seal],cwd=OLD,env=env,timeout=240).returncode in (0,2),"RESUME_24")
    from janus_model.extensions import native_continuity as c2,native_portable as p
    receipt=read(OUT/"training.json")
    old=original["continuity"]["receipt"];new=receipt["continuity"]["receipt"]
    ident=read(OUT/"continuity/latest.json")["manifest"]["identity"]
    state,checked=c2.read(OUT/"continuity",ident,new["manifest_sha256"])
    need(receipt["training_seed"]==SEED and receipt["parent_checkpoint_sha256"]==PARENT and new["step"]==24,"REPLAY_SCOPE")
    exact=all(new[k]==old[k] for k in ("payload_sha256","trace_sha256"))
    result=p.seal({"schema":"janus.native.hereditary.replay.r56.v1","run":os.environ["GITHUB_RUN_ID"],"source_run":RUN,"parent":PARENT,"source_candidate":CANDIDATE,"training_seed":SEED,"gradient_updates":len(state["trace"]),"source_payload_sha256":old["payload_sha256"],"replay_payload_sha256":new["payload_sha256"],"exact_payload":exact,"exact_trace":new["trace_sha256"]==old["trace_sha256"],"historical_gate_pass":original["promotion_gate"]["promote"],"replay_gate_pass":receipt["promotion_gate"]["promote"],"authority":False,"production_promotion":False,"gs_delta":0})
    write(OUT/"replay.json",p.canonical(result)+b"\n")
    print("R56_REPLAY_RESULT="+p.canonical(result).decode(),flush=True)

def cold():
    import torch
    from janus_model import train_registry as n
    from janus_model.extensions import native_continuity as c,native_portable as p
    audit,original,custody=pins()
    result=read(OUT/"replay.json")
    need(p.verify(result) and result["run"]==os.environ["GITHUB_RUN_ID"] and result["gradient_updates"]==24,"REPLAY_RECEIPT")
    if not result["exact_payload"] or not result["exact_trace"] or not result["replay_gate_pass"]:
        raise ValueError("R56_HOLD_HISTORICAL_PAYLOAD_NOT_RECOVERED")
    c.configure()
    receipt=read(OUT/"training.json")["continuity"]["receipt"]
    need(receipt["payload_sha256"]==original["continuity"]["receipt"]["payload_sha256"],"HISTORICAL_PAYLOAD")
    ident=read(OUT/"continuity/latest.json")["manifest"]["identity"]
    model,_=n.load_checkpoint(ARCH/"candidate.pt",expected_sha256=CANDIDATE)
    expected={k:v.clone() for k,v in model.state_dict().items()}
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01);g=torch.Generator()
    trace=c.restore(OUT/"continuity",ident,receipt["manifest_sha256"],model,opt,g)
    need(all(torch.equal(v,model.state_dict()[k]) for k,v in expected.items()),"HISTORICAL_WEIGHT_TENSORS")
    state,_=c.read(OUT/"continuity",ident,receipt["manifest_sha256"])
    need(p.digest(p.pack(opt.state_dict())[1])==p.digest(p.pack(state["optimizer"])[1]) and torch.equal(g.get_state(),state["batch_rng"]) and torch.equal(torch.get_rng_state(),state["torch_rng"]) and random.getstate()==state["python_rng"],"COLD_OPTIMIZER_RNG")
    result=p.seal({"schema":"janus.native.hereditary.cold_restore.r56.v1","run":os.environ["GITHUB_RUN_ID"],"replay_sha256":result["sha256"],"source_candidate":CANDIDATE,"payload_sha256":receipt["payload_sha256"],"trace_steps":len(trace),"exact_model_tensors":len(expected),"optimizer_states":len(opt.state),"rng_restored":True,"runtime_fingerprint_equal":c.fingerprint()==ident["runtime"],"gradient_updates":0,"authority":False,"production_promotion":False,"gs_delta":0})
    write(OUT/"cold.json",p.canonical(result)+b"\n")
    print("R56_COLD_RESTORE="+p.canonical(result).decode(),flush=True)
    # Durable archive only for historical byte-exact recovery. Never touch promoted.pt.
    dest=ARCH/"r56-recovered"
    files={str((dest/"continuity.bin").relative_to(BASE)):(OUT/"continuity/latest.json").read_bytes(),str((dest/"replay.json").relative_to(BASE)):(OUT/"replay.json").read_bytes(),str((dest/"cold.json").relative_to(BASE)):(OUT/"cold.json").read_bytes()}
    with tempfile.TemporaryDirectory(prefix="janus-r56-index-",dir=os.environ["RUNNER_TEMP"]) as tmp:
        idx=Path(tmp)/"index";env=dict(os.environ,GIT_INDEX_FILE=str(idx))
        def gcmd(*args,input=None):return subprocess.check_output(["git",*args],env=env,input=input,timeout=120)
        for _ in range(3):
            git("fetch","origin","main");base=git("rev-parse","origin/main")
            if idx.exists():idx.unlink()
            gcmd("read-tree",base)
            for path,data in files.items():
                need(not gcmd("ls-tree",base,"--",path),"RECOVERY_ALREADY_ARCHIVED")
                blob=gcmd("hash-object","-w","--stdin",input=data).decode().strip()
                gcmd("update-index","--add","--cacheinfo","100644,"+blob+","+path)
            tree=gcmd("write-tree").decode().strip()
            commit=gcmd("-c","user.name=janus-nimb-durability","-c","user.email=janus-nimb-durability@users.noreply.github.com","commit-tree",tree,"-p",base,"-m","NIMB: preserve exact recovered historical optimizer R5.6A").decode().strip()
            need(sorted(gcmd("diff-tree","--no-commit-id","--name-only","-r",base,commit).decode().splitlines())==sorted(files),"WRITE_SCOPE")
            if subprocess.run(["git","push","origin",commit+":refs/heads/main"],timeout=120).returncode==0:
                git("fetch","origin","main")
                need(all(gcmd("show","origin/main:"+path)==data for path,data in files.items()),"REMOTE_READBACK")
                print("R56_HISTORICAL_OPTIMIZER_MAIN_READBACK=PASS",flush=True);return
        raise ValueError("ARCHIVE_PUSH_HOLD")
if __name__=="__main__":
    if sys.argv[1]=="inputs-only":rebuild(inputs_only=True)
    else:{"replay":rebuild,"cold":cold}[sys.argv[1]]()
