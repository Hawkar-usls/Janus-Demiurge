"""Evidence binder for the real native corpus, training and NIMB continuation.
Uses existing JANUS kernels; no simulated organ execution or model promotion.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import torch
from janus_model.checkpoint_admission import PROMOTED, PROMOTED_STATE, preflight, sha256_file
from janus_model.extensions import living_timeline as timeline, native_continuity as nc, native_portable as portable
from janus_model.train_registry import tokens, load_checkpoint, save_checkpoint
from janus_model.memory_admission import digest
from janus_model.model import JanusTinyTransformer, JanusModelConfig

R=Path("runtime")
O=R/"live-cycle"

def read(p):
    return json.loads(Path(p).read_bytes())

def write(p,obj):
    Path(p).write_bytes(portable.canonical(obj)+b"\n")

def require(ok,reason):
    if not ok:raise ValueError(reason)

def head(path):
    return subprocess.check_output(["git","-C",str(path),"rev-parse","HEAD"],text=True,timeout=15).strip()

def token_ranges(train, start, key_end, memory_start):
    # The existing tokenizer reads UTF-8 in universal-newline mode. Compute
    # source attribution in that exact coordinate system, without modifying
    # the original byte corpus or its cryptographic receipt.
    bounds=(0,start,key_end,memory_start,len(train))
    require(tuple(sorted(bounds))==bounds,"SOURCE_RANGE_ORDER")
    def normalized(raw):
        return raw.decode("utf-8").replace("\r\n","\n").replace("\r","\n").encode("utf-8")
    pieces=[normalized(train[a:b]) for a,b in zip(bounds,bounds[1:])]
    require(b"".join(pieces)==normalized(train),"TOKEN_RANGE_BOUNDARY")
    offsets=[1]
    for piece in pieces:
        offsets.append(offsets[-1]+len(piece))
    return {"registry":offsets[0:2],"keymaster":offsets[1:3],"memory":offsets[3:5]}

def pretrain():
    O.mkdir(parents=True,exist_ok=True)
    m=read(R/"corpus/corpus_manifest.json")
    a=read(R/"memory-v2/admission.json")
    v=read(R/"memory-v2/verify.json")
    c=read(R/"organ-context.json")
    require(a["receipt_sha256"]==digest({k:x for k,x in a.items() if k!="receipt_sha256"}),"ADMISSION_SEAL")
    require(a["status"]=="ADMITTED_TRAIN_SOURCE_CANDIDATES" and a["admitted_count"]>0 and a["supplement_bytes"]>0,"NO_NEW_MEMORY_TRAINING_INPUT")
    require(v["sqlite_integrity"]==v["sha256_integrity"]=="PASS" and v["coverage_complete"] is True,"MEMORY_VERIFICATION")
    require(m["source_commit"]==a["source_commit"]==v["source_commit"]==head(R/"meta-registry"),"REGISTRY_PIN")
    require(m["source_digest"]==a["candidate_source_digest"] and m["memory_v2_admission"]["source_packet_sha256"]==a["packet_sha256"],"MEMORY_CORPUS_BINDING")
    require(m["keymaster_contributor_count"]==8 and len(m["keymaster_contributors"])==8 and all(x["contributed_bytes"]>0 for x in m["keymaster_contributors"]),"KEYMASTER_MISSING_CONTRIBUTOR")
    require(m["anchor_is_training_source"] is False and m["keymaster_adaptive_holdout_inclusion"] is False and m["memory_v2_admission"]["adaptive_holdout_inclusion"] is False,"HOLDOUT_FIREWALL")
    require(c["status"]=="READ_ONLY_MODULAR_ORGAN_CONTEXT" and c["module_count"]==17 and c["self_memory"]["status"]=="BOUND_READ_ONLY_SELF_MEMORY","MODULAR_CONTEXT")
    train=(R/"corpus/train.txt").read_bytes()
    base=(R/"memory-v2/baseline-train.txt").read_bytes()
    require(train.startswith(base),"MEMORY_APPEND_ONLY")
    supplement=train[len(base):]
    require(len(supplement)==a["supplement_bytes"] and hashlib.sha256(supplement).hexdigest()==a["supplement_sha256"],"MEMORY_BYTES")
    key=(R/"keymaster/training.txt").read_bytes()
    start=m["registry_train_bytes"]
    require(train[start:start+len(key)]==key and len(key)==m["keymaster_training_bytes"],"KEYMASTER_BYTES")
    require(sha256_file(R/"corpus/holdout.txt")==sha256_file(O/"holdout-before.txt"),"HOLDOUT_MUTATED")
    ranges=token_ranges(train,start,start+len(key),len(base))
    require(tokens(R/"corpus/train.txt").numel()==ranges["memory"][1]+1,"TOKEN_STREAM_SIZE")
    p=portable.seal({"schema":"janus.live.cognitive.pretrain.v1","run":os.environ["GITHUB_RUN_ID"],
        "source_sha":head(Path(".")),"registry_commit":m["source_commit"],"demihead_commit":head(R/"demihead-provider"),
        "self_memory_commit":head(R/"janus-self-memory"),"parent":preflight(PROMOTED),"parent_state":sha256_file(PROMOTED_STATE),
        "train":sha256_file(R/"corpus/train.txt"),"holdout":sha256_file(R/"corpus/holdout.txt"),
        "corpus":sha256_file(R/"corpus/corpus_manifest.json"),"source_digest":m["source_digest"],
        "memory_admission":a["receipt_sha256"],"memory_documents":a["admitted_count"],
        "keymaster_contributors":m["keymaster_contributors"],"organ_context":c["context_sha256"],
        "ranges":ranges,
        "authority_delta":0,"external_model_calls":0})
    write(O/"PRETRAIN.json",p)
    print("LIVE_PRETRAIN",json.dumps({k:p[k] for k in ("registry_commit","demihead_commit","memory_documents","sha256")},sort_keys=True))

def posttrain():
    p=read(O/"PRETRAIN.json")
    require(portable.verify(p),"PRETRAIN_SEAL")
    require(sha256_file(PROMOTED)==p["parent"] and sha256_file(PROMOTED_STATE)==p["parent_state"],"PARENT_CHANGED")
    t=read(R/"training-receipt.json")
    r,m,trace,_=timeline.snapshot(R/"native-continuity")
    timeline.verify_bundle(R/"living-timeline")
    ident=m["identity"]
    require(t["source_digest"]==p["source_digest"] and t["parent_checkpoint_sha256"]==p["parent"] and t["continuity"]["receipt"]==r,"TRAINING_RECEIPT_BINDING")
    require(all(ident[k]==p[k] for k in ("parent","train","holdout","corpus")),"TRAINING_INPUT_BINDING")
    require(t["steps"]==len(trace)==240 and t["continuity"]["resumed_from_step"]==120 and t["continuity"]["new_steps"]==120,"RESUME_BINDING")
    stream=tokens(R/"corpus/train.txt");g=torch.Generator().manual_seed(t["training_seed"]+1)
    ctx=ident["config"]["context_length"];batch=ident["batch_size"]
    counts={k:0 for k in p["ranges"]}
    for entry in trace:
        starts=torch.randint(0,stream.numel()-ctx-1,(batch,),generator=g)
        x=torch.stack([stream[int(s):int(s)+ctx] for s in starts])
        y=torch.stack([stream[int(s)+1:int(s)+ctx+1] for s in starts])
        require(nc.batch_digest(x,y)==entry["batch_sha256"],"ACTUAL_BATCH_TRACE_MISMATCH")
        for s in starts.tolist():
            for name,(lo,hi) in p["ranges"].items():
                counts[name]+=int(s<hi and s+ctx+1>lo)
    state,_=nc.read(R/"native-continuity",ident,r["manifest_sha256"])
    parent,_=load_checkpoint(PROMOTED,expected_sha256=p["parent"])
    changed=sum(not torch.equal(v,state["model"][k]) for k,v in parent.state_dict().items())
    require(changed>0,"NO_WEIGHT_CHANGE")
    report=portable.seal({"schema":"janus.live.cognitive.cycle.v1","pretrain":p["sha256"],
        "run":p["run"],"source_sha":p["source_sha"],"parent":p["parent"],"source_digest":p["source_digest"],
        "actual_batch_digests_verified":len(trace),"source_window_overlaps":counts,
        "changed_state_tensors":changed,"state_tensor_count":len(state["model"]),
        "training_receipt_sha256":sha256_file(R/"training-receipt.json"),
        "final_snapshot":r["sha256"],"timeline":read(R/"living-timeline/receipt.json")["sha256"],
        "gate":t["status"],"gate_reason":t["promotion_reason"],
        "parent_loss":t["incumbent_eval_loss"],"candidate_loss":t["candidate_eval_loss"],
        "parent_anchor":t["incumbent_anchor_eval_loss"],"candidate_anchor":t["candidate_anchor_eval_loss"],
        "status":"LIVE_INPUT_TO_GRADIENT_BOUND" if all(counts.values()) else "HOLD_SOURCE_NOT_SAMPLED",
        "production_authority":False,"independent_ego":False,"independent_snap":False,"gs_delta":None})
    write(O/"RESULT.json",report)
    print("LIVE_COGNITIVE_CYCLE",json.dumps(report,sort_keys=True))

def restore():
    # Independent runner verifies existing NIMB typed state and loads actual tensors.
    p=read(O/"PRETRAIN.json");report=read(O/"RESULT.json")
    require(portable.verify(p) and portable.verify(report) and report["pretrain"]==p["sha256"],"CYCLE_SEAL")
    require(report["source_sha"]==head(Path(".")) and report["run"]==os.environ["GITHUB_RUN_ID"],"RUN_BINDING")
    t=read(R/"training-receipt.json")
    require(sha256_file(R/"training-receipt.json")==report["training_receipt_sha256"],"TRAINING_RECEIPT")
    r=timeline.verify_bundle(R/"living-timeline")
    require(r["sha256"]==report["timeline"] and r["final_receipt"]["sha256"]==report["final_snapshot"],"TIMELINE_SEAL")
    a,am,at,_=timeline.snapshot(R/"temporal-first")
    b,bm,bt,_=timeline.snapshot(R/"native-continuity")
    require(a==r["first_receipt"] and b==r["final_receipt"] and at==bt[:len(at)] and am["identity"]==bm["identity"],"INHERITED_PAIR")
    state,_=nc.read(R/"native-continuity",bm["identity"],b["manifest_sha256"])
    torch.set_num_threads(1)
    model=JanusTinyTransformer(JanusModelConfig.from_dict(bm["identity"]["config"]))
    model.load_state_dict(state["model"],strict=True);model.eval()
    candidate=O/"restored-candidate.pt"
    save_checkpoint(candidate,model,{"parent_sha256":p["parent"],"training_snapshot_sha256":b["sha256"],"production_authority":False})
    candidate_sha=sha256_file(candidate)
    restored,receipt=portable.roundtrip(model,candidate_sha,O/"restored-portable")
    result=portable.seal({"schema":"janus.live.cognitive.restore.v1","cycle":report["sha256"],
        "source_run":report["run"],"restored_final_snapshot":b["sha256"],"restored_candidate_sha256":candidate_sha,"restored_tensors":receipt["exact_tensors"],
        "tensor_count":receipt["tensor_count"],"logit_probes":receipt["exact_logit_probes"],"status":"CROSS_RUNNER_RESTORATION_VERIFIED",
        "scope":"FINAL_TRAINING_TENSORS_NOT_PRODUCTION_ADMISSION","independent_ego":False,"independent_snap":False,"gs_delta":None})
    write(O/"RESTORE.json",result)
    print("LIVE_COGNITIVE_RESTORE",json.dumps(result,sort_keys=True))

if __name__=="__main__":
    import sys
    {"pretrain":pretrain,"posttrain":posttrain,"restore":restore}[sys.argv[1]]()
