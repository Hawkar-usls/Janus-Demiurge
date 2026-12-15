"""Matched causal trial of the original native memory admission/training task.

Only one predeclared batch row per step differs: optional admitted real source
content versus ordinary corpus. Both arms use the original checkpoint, trainer,
evaluation contract and common random stream. No promotion or utility training.
"""
import hashlib, inspect, json, math, os, re, struct, sys, time
from pathlib import Path
from janus_model.extensions.temporal_address import seal, verified
from daddy_keymaster import broker

ROOT=Path("runtime/graf-r13a")
CORP=Path("runtime/corpus")
CK=Path("janus_model/checkpoints/promoted.pt")
PIN="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
STEPS=240
BATCH=12
SEED=1339
LR=.0003

def req(ok,msg):
    if not ok: raise ValueError(msg)
def digest(b): return hashlib.sha256(b).hexdigest()
def h(p): return digest(p.read_bytes())
def load(p): return json.loads(p.read_bytes())
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("x",encoding="utf-8") as f: json.dump(x,f,sort_keys=True,indent=2,allow_nan=False); f.write("\n")
def policy():
    p=broker.check_policy(broker.load(Path("daddy_keymaster/POLICY.json")))
    req(p["paid_resources"] is False and p["providers"]["github_actions"]["free_only"] is True,"KEY_FREE_ONLY")
    req(os.getenv("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge","REPO")
def files():
    return {"control_train":ROOT/"baseline-train.txt","control_manifest":ROOT/"baseline-manifest.json",
            "knowledge_train":CORP/"train.txt","knowledge_manifest":CORP/"corpus_manifest.json",
            "holdout":CORP/"holdout.txt","checkpoint":CK}
def content_spans():
    # Native admission and native.tokens both read UTF-8 text with universal newlines.
    # Compare the exact normalized bytes the original trainer will tokenize, not raw CRLF.
    base=files()["control_train"].read_text(encoding="utf-8").encode("utf-8")
    full=files()["knowledge_train"].read_text(encoding="utf-8").encode("utf-8")
    req(full.startswith(base),"BASELINE_PREFIX_NORMALIZED")
    tail=full[len(base):]
    spans=[]
    for m in re.finditer(rb'<JANUS_ADMITTED_PUBLIC_JSON [^\n]*>\n(.*?)\n</JANUS_ADMITTED_PUBLIC_JSON>',tail,re.S):
        spans.append((len(base)+m.start(1)+1,len(base)+m.end(1)+1))
    return tail,spans
def prepare():
    policy(); req(h(CK)==PIN,"PARENT_PIN")
    a=load(ROOT/"admission.json"); tail,spans=content_spans()
    req(a["source_bytes_checked"] is True and a["safeguards"]["preserve_holdout"] is True,"ADMISSION")
    eligible=a["admitted_count"]>0 and any(b-a>128 for a,b in spans)
    from janus_model.memory_admission import digest as admission_digest
    req(a["receipt_sha256"]==admission_digest({k:v for k,v in a.items() if k!="receipt_sha256"}),"ADMISSION_RECEIPT_HASH")
    req(a["supplement_bytes"]==len(tail),"SUPPLEMENT_BYTES")
    if tail: req(a["supplement_sha256"]==digest(tail),"SUPPLEMENT_HASH")
    else: req(a["admitted_count"]==0 and a["supplement_sha256"] is None,"EMPTY_SUPPLEMENT_BINDING")
    from janus_model.eval_contract import contract_identity,DEFAULT_ANCHOR
    contract=contract_identity(Path(DEFAULT_ANCHOR))
    plan=seal({"schema":"janus.graf.r13a.native_pair.v1","run_id":os.environ["GITHUB_RUN_ID"],
      "run_attempt":os.environ["GITHUB_RUN_ATTEMPT"],"head":os.environ["GITHUB_SHA"],
      "task":"ORIGINAL_NATIVE_REGISTRY_TRAINING","organ":"DEMIURGE_NATIVE_MODEL",
      "source_commit":a["source_commit"],"topic":a["topic"],"admission_receipt_sha256":a["receipt_sha256"],
      "admitted":load(CORP/"corpus_manifest.json")["memory_v2_admission"]["admitted"],
      "supplement_sha256":a["supplement_sha256"],"supplement_bytes":len(tail),"content_spans":spans,
      "inputs":{k:h(p) for k,p in files().items()},"evaluation_contract":contract["contract_sha256"],
      "anchor_sha256":contract["anchor"]["sha256"],"seed":SEED,"steps":STEPS,"batch_size":BATCH,"lr":LR,
      "arms":["control","knowledge"],"intervention":"one matched corpus row per batch replaced by verified optional content window",
      "primary_metric":"control adaptive NLL minus knowledge adaptive NLL; anchor retention separate",
      "eligible":eligible,"paid_calls":0,"authority_delta":0,"gs_delta":0})
    write(ROOT/"precommit.json",plan)
    print("GRAF_R13A_PRE",json.dumps(plan,sort_keys=True),flush=True)
    with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write("eligible="+str(eligible).lower()+"\n")
def plan():
    p=load(ROOT/"precommit.json")
    req(verified(p) and p["run_id"]==os.environ["GITHUB_RUN_ID"] and p["run_attempt"]==os.environ["GITHUB_RUN_ATTEMPT"] and p["head"]==os.environ["GITHUB_SHA"],"PRECOMMIT")
    req(p["inputs"]=={k:h(v) for k,v in files().items()},"INPUT_DRIFT")
    return p
def tensor_bytes(t):
    # Preserve canonical little-endian int64 token bytes without requiring NumPy.
    # All native token batches are torch.int64; reject unexpected types.
    import torch
    req(t.dtype == torch.int64 and t.device.type == "cpu", "TOKEN_TRACE_TYPE")
    flat = t.detach().contiguous().view(-1).tolist()
    return struct.pack("<" + "q"*len(flat), *flat)

def arm(name):
    policy(); p=plan(); req(p["eligible"] and name in p["arms"],"ARM")
    import torch
    from janus_model import train_registry as native
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    base=native.tokens(files()["control_train"]); enriched=native.tokens(files()["knowledge_train"])
    # ByteTokenizer uses one token per UTF-8 byte plus BOS/EOS.
    ranges=[(a,b-128) for a,b in p["content_spans"] if b-a>128]
    starts=[s for a,b in ranges for s in range(a,b)]
    req(bool(starts),"NO_CONTENT_WINDOW")
    gsrc=torch.Generator().manual_seed(SEED+101)
    original_batch=native.batch_from; original_eval=native.eval_loss
    count=0; exposure=0; trace=hashlib.sha256(); common=hashlib.sha256()
    weight_hash=None
    def paired_batch(stream,batch_size,context,g):
        nonlocal count,exposure
        # Only the actual training loop is changed; original holdout/anchor are untouched.
        if inspect.currentframe().f_back.f_code.co_name!="main":
            return original_batch(stream,batch_size,context,g)
        req(context==128 and batch_size==BATCH,"TRAIN_SHAPE")
        x,y=original_batch(base,batch_size,context,g)
        common.update(tensor_bytes(x[1:])); common.update(tensor_bytes(y[1:]))
        if name=="knowledge":
            s=starts[int(torch.randint(0,len(starts),(1,),generator=gsrc).item())]
            x[0]=enriched[s:s+context]; y[0]=enriched[s+1:s+context+1]
            trace.update(tensor_bytes(x[0])); trace.update(tensor_bytes(y[0]))
            exposure+=context
        count+=1
        return x,y
    def capture_eval(model,*args,**kwargs):
        nonlocal weight_hash
        if count==STEPS and weight_hash is None:
            path=ROOT/(name+"-candidate.pt")
            native.save_checkpoint(path,model,{"experimental_only":True,"precommit":p["sha256"],"arm":name})
            weight_hash=h(path)
        return original_eval(model,*args,**kwargs)
    native.batch_from=paired_batch; native.eval_loss=capture_eval
    raw=ROOT/(name+"-raw-receipt.json")
    sys.argv=["train_registry","--train",str(files()[name+"_train"]),"--holdout",str(files()["holdout"]),
      "--corpus-manifest",str(files()[name+"_manifest"]),"--incumbent",str(CK),
      "--out",str(ROOT/(name+"-gate-candidate.pt")),"--receipt",str(raw),
      "--steps",str(STEPS),"--batch-size",str(BATCH),"--lr",str(LR),"--seed",str(SEED)]
    t=time.perf_counter_ns(); cpu=time.process_time_ns()
    try: native.main()
    except SystemExit as e: req(e.code in (0,2),"NATIVE_EXIT")
    elapsed=time.perf_counter_ns()-t; cpu=time.process_time_ns()-cpu
    r=load(raw)
    req(count==STEPS and weight_hash and r["parent_checkpoint_sha256"]==PIN and r["seed"]==SEED and r["steps"]==STEPS,"ARM_BINDING")
    req(r["evaluation_contract_sha256"]==p["evaluation_contract"] and r["anchor_sha256"]==p["anchor_sha256"],"EVAL_BINDING")
    req(h(CK)==PIN,"PARENT_MUTATED")
    body={k:r[k] for k in ("status","promotion_reason","candidate_eval_loss","incumbent_eval_loss","candidate_anchor_eval_loss","incumbent_anchor_eval_loss","parent_checkpoint_sha256","evaluation_contract_sha256","anchor_sha256","seed","steps","source_digest")}
    body.update(schema="janus.graf.r13a.arm.v1",arm=name,plan_sha256=p["sha256"],weight_sha256=weight_hash,
      common_batches_sha256=common.hexdigest(),optional_content_tokens=exposure,optional_content_trace_sha256=trace.hexdigest(),
      training_elapsed_ns=elapsed,training_cpu_ns=cpu,production_promoted=False,paid_calls=0)
    raw.unlink()
    # The original trainer's local gate may say PROMOTED, but nothing is installed.
    gate=ROOT/(name+"-gate-candidate.pt")
    if gate.exists(): gate.unlink()
    out=seal(body);write(ROOT/(name+".json"),out)
    print("GRAF_R13A_ARM",json.dumps(out,sort_keys=True),flush=True)
def compare():
    p=plan()
    if not p["eligible"]:
        out=seal({"schema":"janus.graf.r13a.result.v1","precommit":p["sha256"],"status":"HOLD_NO_ELIGIBLE_OPTIONAL_SOURCE","paired_tasks":0,"utility":None,"training_rows_admitted":0,"gs_delta":0,"production_promoted":False})
    else:
        a,b=(load(ROOT/(n+".json")) for n in p["arms"])
        req(all(verified(x) and x["plan_sha256"]==p["sha256"] for x in (a,b)),"ARM_SEAL")
        req(a["common_batches_sha256"]==b["common_batches_sha256"] and a["optional_content_tokens"]==0 and b["optional_content_tokens"]==STEPS*128,"MATCHED_EXPOSURE")
        req(a["incumbent_eval_loss"]==b["incumbent_eval_loss"] and a["incumbent_anchor_eval_loss"]==b["incumbent_anchor_eval_loss"],"PARENT_EVAL")
        req(all(h(ROOT/(x["arm"]+"-candidate.pt"))==x["weight_sha256"] for x in (a,b)),"WEIGHT_BYTES")
        delta=a["candidate_eval_loss"]-b["candidate_eval_loss"]
        retention=a["candidate_anchor_eval_loss"]-b["candidate_anchor_eval_loss"]
        req(all(math.isfinite(v) for v in (delta,retention)),"FINITE")
        out=seal({"schema":"janus.graf.r13a.result.v1","precommit":p["sha256"],"status":"OBSERVED_MATCHED_PAIR_PENDING_INDEPENDENT_EXAM",
          "paired_tasks":1,"utility_adaptive_nll_delta":delta,"anchor_nll_delta":retention,
          "knowledge_vs_parent_anchor_nll_delta":b["incumbent_anchor_eval_loss"]-b["candidate_anchor_eval_loss"],
          "cpu_ns_delta":b["training_cpu_ns"]-a["training_cpu_ns"],"supplement_bytes":p["supplement_bytes"],
          "control":a,"knowledge":b,"matched_common_rows":STEPS*(BATCH-1),
          "training_rows_admitted":0,"tachyon_training":False,"independent_ego_snap":False,
          "production_promoted":False,"paid_calls":0,"gs_delta":0,
          "limitations":["one seed and task, not generalization","registry admission route, not BEETLE target-local downstream task","same runner sequential isolated processes; elapsed timing may have order effects","native heldout NLL measures predictive fit, not scientific task correctness"]})
    write(ROOT/"result.json",out);print("GRAF_R13A_RESULT",json.dumps(out,sort_keys=True),flush=True)
if __name__=="__main__":
    command=sys.argv[1]
    if command=="prepare":prepare()
    elif command in ("control","knowledge"):arm(command)
    elif command=="compare":compare()
    else:raise SystemExit("UNKNOWN_COMMAND")
