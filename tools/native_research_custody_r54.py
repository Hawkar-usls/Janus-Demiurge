"""R5.4: independent anchor replay and durable custody, never production promotion."""
import hashlib,json,math,os,subprocess,tempfile,types
from pathlib import Path
import torch
from janus_model import train_registry as n
from janus_model.extensions import temporal_address as t
RUN="48990852779"
SOURCE="7137c8e3342097cd92e78cc207f58988d722b733"
PARENT="2183ee47b71eb3b3a801ba28b93a314b8241204fd05247210a73995cec5c3919"
CANDIDATE="0c0d94c192687625223f53ada6999a09dac2063860639ef2a6ecb1982d3ce4b7"
OBS="f47fc6e84b2dc69630ea2d52cb97e02d577680e05ed00f231f8474e2f8f172ea"
ROOT=Path("janus_model/state/counterfactual-r311i")
def need(ok,msg):
    if not ok:raise ValueError(msg)
def git(*args,env=None,input=None):return subprocess.check_output(["git",*args],env=env,input=input,timeout=120)
def sha(b):return hashlib.sha256(b).hexdigest()
def read(path):return json.loads(Path(path).read_bytes())
def main():
    torch.set_num_threads(2)
    o=read(ROOT/"observations"/RUN/"1"/"counterfactual-observation.json")
    r=read(ROOT/"observations"/RUN/"1"/"audit-training-receipt.json")
    need(t.verified(o) and o["sha256"]==OBS and o["run"]==RUN and o["parent"]==PARENT and o["authority"] is False and o["production_promotion"] is False and o["actual_audit_updates"]==24,"OBS")
    need(t.digest(r)==o["candidate"]["receipt_sha256"] and r["parent_checkpoint_sha256"]==PARENT and r["candidate_checkpoint_sha256"]==CANDIDATE and r["steps"]==24,"RECEIPT")
    need(git("rev-parse",SOURCE+":janus_model/train_registry.py")==git("rev-parse","HEAD:janus_model/train_registry.py"),"TRAINER_DRIFT")
    candidates=[p for p in Path("runtime/r54-download").rglob("candidate.pt") if p.parent.name=="counterfactual-r311i" and p.is_file()]
    need(len(candidates)==1,"CANDIDATE_ARTIFACT")
    candidate=candidates[0];data=candidate.read_bytes()
    need(0<len(data)<10_000_000 and sha(data)==CANDIDATE,"CANDIDATE_HASH")
    parent=Path("runtime/r54-parent.pt");parent.write_bytes(git("show",SOURCE+":janus_model/checkpoints/promoted.pt"))
    need(sha(parent.read_bytes())==PARENT,"PARENT_HASH")
    m,_=n.load_checkpoint(parent,expected_sha256=PARENT);c,obj=n.load_checkpoint(candidate,expected_sha256=CANDIDATE)
    need(m.config.to_dict()==c.config.to_dict()==r["config"],"MODEL_CONFIG")
    need(obj["meta"]["parent_checkpoint_sha256"]==PARENT and obj["meta"]["steps"]==24,"CHECKPOINT_BIND")
    a=r["evaluation_contract"]["anchor"];anchor=Path(a["path"])
    need(sha(anchor.read_bytes())==a["sha256"],"ANCHOR_HASH")
    stream=n.tokens(anchor)
    x=n.eval_loss(m,stream,a["batches"],a["batch_size"],a["seed"])
    y=n.eval_loss(c,stream,a["batches"],a["batch_size"],a["seed"])
    need(abs(x-r["incumbent_anchor_eval_loss"])<1e-5 and abs(y-r["candidate_anchor_eval_loss"])<1e-5,"ANCHOR_REPLAY")
    gate=n.promotion_gate(candidate_loss=r["candidate_eval_loss"],incumbent_loss=r["incumbent_eval_loss"],candidate_anchor_loss=r["candidate_anchor_eval_loss"],incumbent_anchor_loss=r["incumbent_anchor_eval_loss"])
    need(gate==r["promotion_gate"] and gate["promote"],"RECEIPT_GATE_RECOMPUTE")
    # The original critic is explicitly a shadow critic; its output cannot grant admission.
    commit="e72e7bcfc6978334b7df1a8b2e3d05aba759a200"
    raw=git("show",commit+":research/ego/critic.py")
    need(hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()=="940d3cbae91a11a7d59a01aa8113df81740c8e90","EGO_SOURCE")
    ego=types.ModuleType("original_ego");exec(compile(raw,"original_ego","exec"),ego.__dict__)
    review=ego.review(SOURCE,{"CONTINUAL_LEARNING":{"verdict":"UNKNOWN","receipt_sha256":o["sha256"],"change_sha":SOURCE}})
    need(review["authority"] is False and review["independent_verification"] is False,"EGO_AUTHORITY")
    out=t.seal({"schema":"janus.native.research.custody.r54.v1","source_run":RUN,"source_commit":SOURCE,"consumer_run":os.environ["GITHUB_RUN_ID"],"consumer_attempt":os.environ["GITHUB_RUN_ATTEMPT"],"observation_sha256":OBS,"parent_sha256":PARENT,"candidate_sha256":CANDIDATE,"anchor_replayed":{"parent":x,"candidate":y,"tolerance":1e-5},"adaptive_replayed":False,"adaptive_scope":"historical receipt recomputation only; exact holdout bytes not archived","original_gate_recomputed":True,"ego_shadow":review,"production_promotion":False,"authority":False,"gs_delta":0})
    dest=ROOT/"candidates"/RUN/"1";files={str(dest/"candidate.pt"):data,str(dest/"custody.json"):t.canonical(out)+b"\n"}
    with tempfile.TemporaryDirectory(prefix="janus-custody-index-",dir=os.environ["RUNNER_TEMP"]) as tmp:
        idx=Path(tmp)/"index";env=dict(os.environ,GIT_INDEX_FILE=str(idx))
        for _ in range(3):
            git("fetch","origin","main");base=git("rev-parse","origin/main").decode().strip()
            if idx.exists():idx.unlink()
            git("read-tree",base,env=env)
            for p,v in files.items():
                need(not git("ls-tree",base,"--",p),"CUSTODY_PATH_EXISTS")
                blob=git("hash-object","-w","--stdin",input=v).decode().strip()
                git("update-index","--add","--cacheinfo","100644,"+blob+","+p,env=env)
            tree=git("write-tree",env=env).decode().strip()
            new=git("-c","user.name=janus-nimb-durability","-c","user.email=janus-nimb-durability@users.noreply.github.com","commit-tree",tree,"-p",base,"-m","NIMB preserve isolated native research candidate 48990852779").decode().strip()
            need(sorted(git("diff-tree","--no-commit-id","--name-only","-r",base,new).decode().splitlines())==sorted(files),"CUSTODY_SCOPE")
            need(git("rev-parse",new+":janus_model/checkpoints/promoted.pt")==git("rev-parse",base+":janus_model/checkpoints/promoted.pt"),"PRODUCTION_MUTATION")
            if subprocess.run(["git","push","origin",new+":refs/heads/main"],timeout=120).returncode==0:
                git("fetch","origin","main")
                need(all(git("show","origin/main:"+p)==v for p,v in files.items()),"CUSTODY_READBACK")
                print("R54_CUSTODY_MAIN_READBACK=PASS",json.dumps(out,sort_keys=True),flush=True)
                return
        raise ValueError("CUSTODY_PUSH_HOLD")
def replay_adaptive():
    # Second immutable receipt, with no optimizer, no replacement of custody.
    from janus_model import corpus
    torch.set_num_threads(2)
    source=ROOT/"observations"/RUN/"1"
    o=read(source/"counterfactual-observation.json")
    r=read(source/"audit-training-receipt.json")
    plan=read(source/"counterfactual-plan.json")
    dest=ROOT/"candidates"/RUN/"1"
    custody=read(dest/"custody.json")
    need(t.verified(o) and o["sha256"]==OBS and t.verified(plan) and plan["sha256"]==o["audit_plan_sha256"] and t.verified(custody) and custody["sha256"]=="d39b8271e906935bcdaa77ecdadc46be4b8d58f59a65e21a9f9b0fb611a4fef1","EVIDENCE_BIND")
    need(t.digest(r)==o["candidate"]["receipt_sha256"] and r["parent_checkpoint_sha256"]==PARENT and r["candidate_checkpoint_sha256"]==CANDIDATE and custody["candidate_sha256"]==CANDIDATE and custody["parent_sha256"]==PARENT,"RECEIPT_BIND")
    need(all(git("rev-parse",SOURCE+":"+p)==git("rev-parse","HEAD:"+p) for p in ("janus_model/train_registry.py","janus_model/corpus.py","janus_model/model.py","janus_model/eval_contract.py","janus_model/checkpoint_admission.py")),"ENGINE_DRIFT")
    registry=Path("runtime/r54-registry")
    need(subprocess.check_output(["git","-C",str(registry),"rev-parse","HEAD"],text=True).strip()==r["source_commit"]=="8f545dc50c8e765a65e1b9702e5b37591443943c","REGISTRY_PIN")
    base=Path("runtime/r54-rebuilt-corpus")
    manifest=corpus.build_corpus(registry,base,max_train_bytes=2000000,max_holdout_bytes=300000)
    hold=base/"holdout.txt"
    need(sha(hold.read_bytes())==plan["audit"]["holdout_sha256"] and manifest["registry_source_digest"]==r["registry_source_digest"],"EXACT_HOLDOUT_REBUILD")
    parent=Path("runtime/r54-replay-parent.pt")
    parent.write_bytes(git("show",SOURCE+":janus_model/checkpoints/promoted.pt"))
    candidate=dest/"candidate.pt"
    need(sha(parent.read_bytes())==PARENT and sha(candidate.read_bytes())==CANDIDATE,"WEIGHT_HASH")
    m,_=n.load_checkpoint(parent,expected_sha256=PARENT);c,_=n.load_checkpoint(candidate,expected_sha256=CANDIDATE)
    need(m.config.to_dict()==c.config.to_dict()==r["config"],"CONFIG")
    measurements={}
    for name in ("adaptive","anchor"):
        spec=r["evaluation_contract"][name]
        path=hold if name=="adaptive" else Path(spec["path"])
        if name=="anchor":need(sha(path.read_bytes())==spec["sha256"],"ANCHOR_HASH")
        stream=n.tokens(path)
        x=n.eval_loss(m,stream,spec["batches"],spec["batch_size"],spec["seed"])
        y=n.eval_loss(c,stream,spec["batches"],spec["batch_size"],spec["seed"])
        need(abs(x-spec["incumbent_loss"])<1e-5 and abs(y-spec["candidate_loss"])<1e-5,"LOSS_REPLAY_"+name)
        measurements[name]={"parent":x,"candidate":y,"sha256":sha(path.read_bytes()),"tolerance":1e-5}
    gate=n.promotion_gate(candidate_loss=measurements["adaptive"]["candidate"],incumbent_loss=measurements["adaptive"]["parent"],candidate_anchor_loss=measurements["anchor"]["candidate"],incumbent_anchor_loss=measurements["anchor"]["parent"])
    need(gate["promote"] is True and all(gate[k]==r["promotion_gate"][k] for k in ("adaptive_nonregression","anchor_nonregression","meaningful_improvement","promote")),"REPLAY_GATE")
    out=t.seal({"schema":"janus.native.research.dual_replay.r54.v1","source_run":RUN,"source_commit":SOURCE,"consumer_run":os.environ["GITHUB_RUN_ID"],"consumer_attempt":os.environ["GITHUB_RUN_ATTEMPT"],"observation_sha256":OBS,"custody_sha256":custody["sha256"],"parent_sha256":PARENT,"candidate_sha256":CANDIDATE,"registry_commit":r["source_commit"],"registry_source_digest":manifest["registry_source_digest"],"adaptive_replayed":True,"anchor_replayed":True,"measurements":measurements,"recomputed_gate":gate,"gradient_updates":0,"independent_ego_attestation":None,"production_promotion":False,"authority":False,"gs_delta":0})
    path=str(dest/"dual-replay.json");data=t.canonical(out)+b"\n"
    with tempfile.TemporaryDirectory(prefix="janus-r54-dual-",dir=os.environ["RUNNER_TEMP"]) as tmp:
        idx=Path(tmp)/"index";env=dict(os.environ,GIT_INDEX_FILE=str(idx))
        for _ in range(3):
            git("fetch","origin","main");base=git("rev-parse","origin/main").decode().strip()
            need(not git("ls-tree",base,"--",path),"DUAL_REPLAY_ALREADY_ARCHIVED")
            if idx.exists():idx.unlink()
            git("read-tree",base,env=env)
            blob=git("hash-object","-w","--stdin",input=data).decode().strip()
            git("update-index","--add","--cacheinfo","100644,"+blob+","+path,env=env)
            tree=git("write-tree",env=env).decode().strip()
            new=git("-c","user.name=janus-nimb-durability","-c","user.email=janus-nimb-durability@users.noreply.github.com","commit-tree",tree,"-p",base,"-m","NIMB verify both exact R5.4 evaluation streams without training").decode().strip()
            need(git("diff-tree","--no-commit-id","--name-only","-r",base,new).decode().splitlines()==[path],"WRITE_SCOPE")
            if subprocess.run(["git","push","origin",new+":refs/heads/main"],timeout=120).returncode==0:
                git("fetch","origin","main")
                need(git("show","origin/main:"+path)==data,"DUAL_READBACK")
                print("R54_DUAL_REPLAY_MAIN_READBACK=PASS",json.dumps(out,sort_keys=True),flush=True)
                return
        raise ValueError("DUAL_REPLAY_PUSH_HOLD")
if __name__=="__main__":
    import sys
    if sys.argv[1:]==["dual-replay"]:replay_adaptive()
    elif not sys.argv[1:]:main()
    else:raise ValueError("MODE")
