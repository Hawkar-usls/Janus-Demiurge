"""Bounded native continuity experiment. No promotion or general dispatch authority."""
import argparse,json,os,signal,subprocess,sys,time,hashlib
from pathlib import Path
from janus_model.extensions import native_portable as p
from janus_model.extensions import native_continuity as c
from janus_model.eval_contract import contract_identity
from janus_model.corpus import iter_source_files,scrub
REG="2eedfefa4d3fd089d414321079041c123496829d"
SEED=918273
STEPS=8
SAVED=3
def load(path):return json.loads(Path(path).read_bytes())
def write(path,x):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);c.atomic(path,p.canonical(x)+b"\n")
def prepare(root,out):
    if subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()!=REG:raise ValueError("REGISTRY_PIN")
    streams={"train":bytearray(),"holdout":bytearray()}
    for f in iter_source_files(root):
        if f.relative_to(root).parts[0]!="data":continue
        raw=f.read_bytes();h=hashlib.sha256(raw).hexdigest();k="holdout" if int(h[:8],16)%10==0 else "train"
        cap=30000 if k=="holdout" else 100000
        if len(streams[k])>=cap:continue
        streams[k].extend((scrub(raw.decode("utf-8",errors="replace"))+"\n").encode()[:cap-len(streams[k])])
        if len(streams["train"])>=100000 and len(streams["holdout"])>=30000:break
    out.mkdir(parents=True,exist_ok=True)
    for k,b in streams.items():
        if len(b)<10000:raise ValueError("CORPUS_BOUND")
        (out/(k+".txt")).write_text(b.decode("utf-8",errors="ignore"),encoding="utf-8")
    d=p.digest((out/"train.txt").read_bytes()+(out/"holdout.txt").read_bytes())
    write(out/"manifest.json",{"source_repository":"Hawkar-usls/janus-meta-registry","source_commit":REG,"source_digest":d,"registry_source_digest":d,"evaluation_contract_sha256":contract_identity()["contract_sha256"],"anchor_is_training_source":False,"scope":"BOUNDED_DURABLE_CONTINUITY_EXAM"})
def args(corpus,out):
    out.mkdir(parents=True,exist_ok=True)
    return ["--train",str(corpus/"train.txt"),"--holdout",str(corpus/"holdout.txt"),"--corpus-manifest",str(corpus/"manifest.json"),"--incumbent","janus_model/checkpoints/promoted.pt","--steps",str(STEPS),"--batch-size","2","--lr",".0003","--seed",str(SEED),"--continuity-interval",str(SAVED),"--out",str(out/"candidate.pt"),"--receipt",str(out/"training.json"),"--continuity-dir",str(out/"state")]
def run(a):
    r=subprocess.run([sys.executable,"-m","janus_model.train_registry",*a])
    if r.returncode not in (0,2):raise RuntimeError("TRAIN_EXIT_"+str(r.returncode))
def child(a):
    # Test-only barrier after the real trainer has atomically saved step 3.
    original=c.save
    def pause(*args,**kwargs):
        receipt=original(*args,**kwargs)
        if receipt["step"]==SAVED:
            print("R17_KILL_BARRIER="+receipt["manifest_sha256"],flush=True)
            while True:signal.pause()
        return receipt
    c.save=pause
    from janus_model import train_registry
    sys.argv=["train_registry",*a];train_registry.main()
def produce(root,out,head,run_id):
    corpus=out/"corpus";prepare(root,corpus)
    direct=out/"direct";interrupted=out/"interrupted"
    run(args(corpus,direct))
    a=args(corpus,interrupted)
    log=out/"child.log";deadline=time.monotonic()+180
    with log.open("wb") as f:
        childproc=subprocess.Popen([sys.executable,"-m","janus_model.extensions.durable_continuity","child","--",*a],stdout=f,stderr=subprocess.STDOUT)
        try:
            while time.monotonic()<deadline:
                if childproc.poll() is not None:raise RuntimeError("CHILD_EXIT_BEFORE_BARRIER")
                if "R17_KILL_BARRIER=" in log.read_text(errors="replace"):break
                time.sleep(.1)
            else:raise RuntimeError("BARRIER_TIMEOUT")
            childproc.kill();rc=childproc.wait(timeout=10)
        finally:
            if childproc.poll() is None:childproc.kill();childproc.wait()
    if rc!=-signal.SIGKILL:raise RuntimeError("NO_DEATH_WITNESS")
    first=load(interrupted/"state/latest-receipt.json")
    wrapper=load(interrupted/"state/latest.json");manifest=wrapper["manifest"]
    if not p.verify(first) or not p.verify(manifest) or first["manifest_sha256"]!=manifest["sha256"] or first["step"]!=SAVED:raise ValueError("CHECKPOINT_BINDING")
    direct_receipt=load(direct/"state/latest-receipt.json")
    baseline=load(direct/"training.json")
    dest=out/"transfer";dest.mkdir()
    for f in ("latest.json","latest-receipt.json"):
        (dest/f).write_bytes((interrupted/"state"/f).read_bytes())
    write(dest/"reference.json",{"final":direct_receipt,"training":{k:baseline[k] for k in ("status","promotion_reason","incumbent_eval_loss","candidate_eval_loss","incumbent_anchor_eval_loss","candidate_anchor_eval_loss","final_train_loss","mean_last_20_train_loss","sample","promotion_gate")}})
    witness=p.seal({"schema":"janus.durable.continuity.witness.v1","run":run_id,"head":head,"registry":REG,"returncode":rc,"checkpoint_step":SAVED,"target":STEPS,"manifest_sha256":manifest["sha256"],"files":{f:c.filehash(dest/f) for f in ("latest.json","latest-receipt.json","reference.json")},"promotion_authority":False})
    write(dest/"witness.json",witness)
    print("DURABLE_PRODUCER="+p.canonical(witness).decode(),flush=True)
def consume(root,transfer,out,head,run_id):
    w=load(transfer/"witness.json")
    if not p.verify(w) or w.get("schema")!="janus.durable.continuity.witness.v1" or w["head"]!=head or w["run"]!=run_id or w["registry"]!=REG or w["returncode"]!=-signal.SIGKILL or w["checkpoint_step"]!=SAVED or w["target"]!=STEPS or w["promotion_authority"] is not False:raise ValueError("WITNESS")
    if set(w["files"])!={"latest.json","latest-receipt.json","reference.json"}:raise ValueError("FILE_LIST")
    for f,d in w["files"].items():
        if c.filehash(transfer/f)!=d:raise ValueError("TRANSFER_HASH")
    first=load(transfer/"latest-receipt.json");m=load(transfer/"latest.json")["manifest"]
    if not p.verify(first) or not p.verify(m) or first["manifest_sha256"]!=w["manifest_sha256"] or m["sha256"]!=w["manifest_sha256"]:raise ValueError("MANIFEST")
    c.configure()
    observed=c.fingerprint()
    if m["identity"]["runtime"]!=observed:
        r=p.seal({"schema":"janus.durable.continuity.exam.v1","status":"HOLD_RUNTIME_MISMATCH","producer_run":run_id,"head":head,"saved":SAVED,"resumed":0,"producer_runtime":m["identity"]["runtime"],"consumer_runtime":observed,"witness":w["sha256"],"promotion_authority":False})
    else:
        corpus=out/"corpus";prepare(root,corpus)
        resumed=out/"resumed";state=resumed/"state";state.mkdir(parents=True,exist_ok=True)
        for f in ("latest.json","latest-receipt.json"):(state/f).write_bytes((transfer/f).read_bytes())
        run([*args(corpus,resumed),"--resume-seal",w["manifest_sha256"]])
        final=load(state/"latest-receipt.json");baseline=load(transfer/"reference.json");training=load(resumed/"training.json")
        exact=final==baseline["final"] and all(training[k]==v for k,v in baseline["training"].items())
        prefix=training["continuity"]["resumed_from_step"]==SAVED and training["continuity"]["new_steps"]==STEPS-SAVED
        r=p.seal({"schema":"janus.durable.continuity.exam.v1","status":"PASS" if exact and prefix else "HOLD_NUMERICAL_DIVERGENCE","producer_run":run_id,"head":head,"saved":SAVED,"resumed":training["continuity"]["new_steps"],"resumed_from":training["continuity"]["resumed_from_step"],"exact_final_state_and_evaluation":exact,"no_committed_replay":prefix,"witness":w["sha256"],"final":final,"promotion_authority":False})
    write(out/"exam.json",r);print("DURABLE_CONSUMER="+p.canonical(r).decode(),flush=True)
    if r["status"]=="HOLD_NUMERICAL_DIVERGENCE":raise RuntimeError("NUMERICAL_DIVERGENCE")
def main():
    if len(sys.argv)>1 and sys.argv[1]=="child":
        child(sys.argv[3:]);return
    a=argparse.ArgumentParser();a.add_argument("mode",choices=["produce","consume"]);a.add_argument("--registry",type=Path,required=True);a.add_argument("--out",type=Path,required=True);a.add_argument("--transfer",type=Path);a.add_argument("--head",required=True);a.add_argument("--run",required=True);x=a.parse_args()
    if x.mode=="produce":produce(x.registry,x.out,x.head,x.run)
    else:consume(x.registry,x.transfer,x.out,x.head,x.run)
if __name__=="__main__":main()
