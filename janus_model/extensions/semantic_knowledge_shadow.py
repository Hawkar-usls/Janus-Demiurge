"""Native source-content conditioning, read-only shadow evaluation.
No candidate authorization, optimizer, task dispatch or promotion.
"""
from __future__ import annotations
import argparse, base64, hashlib, json, os, re, subprocess, tempfile, time
from pathlib import Path
from tools.beetle_runtime_consumer import load_context, _text
from janus_model.extensions.knowledge_utility_observer import research_info

ROOT=Path("runtime/r25d")
BATCH="14730d6d137df7c40c5f"
DEMI="Hawkar-usls/Janus-Demiurge"
BEETLE_PIN="c9acbd2dc4d5cdf6e576fe05a968cfa64b6db78f"
HRAIN_PIN="ceb2f484cafca0701b336c3f0809de1410477ea8"
HRAIN_PATH=".janus/JANUS_MODULE.json"
INDEX_BLOB="6f2554109824c7e261596b33040c3b1162ce59e2"
CHECKPOINT="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
SLOT=72
AUDIT_SUFFIX="\nHas forbidden_paths .janus/JANUS_MODULE.json? Y/N:"
NATIVE_SUFFIX="\nCHOICE="
def canonical(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def req(ok,msg):
    if not ok:raise ValueError(msg)
def gh(url):
    return json.loads(subprocess.check_output(["gh","api",url],timeout=60))
def decode_blob(j):
    b=base64.b64decode(j["content"])
    f=hashlib.sha1 if len(j["sha"])==40 else hashlib.sha256
    req(f(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()==j["sha"],"BLOB_HASH")
    return b,j["sha"]
def get(repo,path,ref):return decode_blob(gh(f"repos/{repo}/contents/{path}?ref={ref}"))
def slot(s):
    # Equal byte length; never split UTF-8. Original source prefix, not generated text.
    b=s.encode("utf-8")[:SLOT]
    b=b.decode("utf-8",errors="ignore").encode("utf-8")
    return (b+b" "*(SLOT-len(b))).decode("utf-8")
def prompt(text,suffix):return slot(text)+suffix
def save(path,obj):
    with path.open("x",encoding="utf-8") as f:
        json.dump(obj,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False);f.write("\n")
def prepare():
    ROOT.mkdir(parents=True,exist_ok=True)
    ck=Path("janus_model/checkpoints/promoted.pt")
    req(sha(ck.read_bytes())==CHECKPOINT,"CHECKPOINT_SHA")
    spine_path=Path("janus_model/state/JANUS_RESEARCH_SPINE.json")
    info=research_info(spine_path)
    spine=json.loads(spine_path.read_bytes())
    ctx=spine["research_spine"]["beetle"]
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/"ctx.json";p.write_bytes(canonical(ctx));ctx=load_context(p)
    raw,batch_blob=get(DEMI,f"data/beetle-inbox/batches/{BATCH}.json",BEETLE_PIN)
    packet=json.loads(raw);req(packet["batch_id"]==BATCH,"BATCH_ID")
    req(len(ctx["research_routes"])==8,"ROUTE_SCOPE")
    selected=[]
    for route in ctx["research_routes"]:
        req(route["batch_id"]==BATCH and route["input_sha256"]==sha(raw),"ROUTE_BATCH_BINDING")
        found=[i for i in packet["items"] if i["candidate_id"]==route["candidate_id"] and i["context_id"]==route["context_id"]]
        req(len(found)==1,"ROUTE_IDENTITY")
        i=found[0]
        req(i["url"]==route["source_url"] and _text(i["title"],140)==route["title"] and i["epistemic_status"]=="DISCOVERY_INBOX__UNVERIFIED__NO_PROOF_AUTHORITY","SOURCE_BINDING")
        text=i["summary"];req(isinstance(text,str) and text.strip(),"MISSING_SOURCE_PREVIEW")
        selected.append({"candidate_id":i["candidate_id"],"context_id":i["context_id"],"url":i["url"],
          "title":i["title"],"summary_sha256":sha(text.encode()),"source_status":i["epistemic_status"],
          "excerpt":slot(text),"source_context_sha256":i.get("source_context_sha256")})
    target,target_blob=get("Hawkar-usls/Hrain",HRAIN_PATH,HRAIN_PIN)
    descriptor=json.loads(target);req(descriptor["module_id"]=="LEFT_HRAIN","TARGET_IDENTITY")
    fields=descriptor["forbidden_paths"];relevant=json.dumps(fields,separators=(",",":"),ensure_ascii=False)
    req(len(relevant.encode())<=SLOT,"RELEVANT_TRUNCATED")
    ix,ixblob=decode_blob(gh(f"repos/Hawkar-usls/janus-meta-registry/git/blobs/{INDEX_BLOB}"))
    req(ixblob==INDEX_BLOB,"TASK_INDEX_PIN")
    idx=json.loads(ix);req(idx["schema"]=="janus.native_repair_candidates.index.v1","TASK_INDEX")
    task=next(c for c in idx["candidates"] if c["candidate_id"]=="HRAIN_PROTECT_MODULE_AUTHORITY_CONTRACT")
    req(task["target"]["repository"]=="Hawkar-usls/Hrain","TASK_TARGET")
    req(task["target"]["expected_target_commit"]!=HRAIN_PIN,"STALE_SCOPE_CHANGED")
    req(task["score_text"]=="PROTECT_MODULE_AUTHORITY_CONTRACT","CANDIDATE_TEXT")
    # A real repository governance audit. Known answer; not a new blind task.
    arms=[{"arm":"CONTROL","content_kind":"none","text":""},
          {"arm":"PLACEBO","content_kind":"unrelated_beetle_preview","text":selected[0]["excerpt"]},
          {"arm":"RELEVANT","content_kind":"actual_target_forbidden_paths","text":relevant}]
    primary=[{"arm":x["arm"],"prompt":prompt(x["text"],AUDIT_SUFFIX),"content_kind":x["content_kind"]} for x in arms]
    secondary=[{"arm":x["arm"],"prompt":prompt(x["text"],NATIVE_SUFFIX),"content_kind":x["content_kind"]} for x in arms]
    secondary.extend({"arm":f"BEETLE_{n+1}","prompt":prompt(x["excerpt"],NATIVE_SUFFIX),
        "content_kind":"unverified_source_preview","candidate_id":x["candidate_id"],"context_id":x["context_id"]} for n,x in enumerate(selected))
    pre={"schema":"janus.r25d.semantic_native_pre.v1","run_id":os.getenv("GITHUB_RUN_ID"),"run_attempt":os.getenv("GITHUB_RUN_ATTEMPT"),
         "checkpoint_sha256":CHECKPOINT,"research_context_sha256":info["context_sha256"],"beetle_context_sha256":ctx["context_sha256"],
         "beetle_batch_sha256":sha(raw),"beetle_batch_blob":batch_blob,"sources":selected,
         "target_commit":HRAIN_PIN,"target_blob":target_blob,"target_sha256":sha(target),"target_field_projection":relevant,
         "candidate_index_blob":ixblob,"candidate_id":task["candidate_id"],"candidate_sha256":sha(canonical(task)),
         "stale_candidate":True,"slot_bytes":SLOT,"primary_prompts":primary,"secondary_prompts":secondary,
         "primary_choices":["N","Y"],"secondary_choices":["NO_ACTION",task["score_text"]],
         "correct_primary":"Y" if HRAIN_PATH in fields else "N","training_admitted":False,"authority_delta":0}
    pre["receipt_sha256"]=sha(canonical(pre));save(ROOT/"pre.json",pre)
    print("R25D_PRE",json.dumps({"receipt_sha256":pre["receipt_sha256"],"source_count":len(selected),"target_blob":target_blob,
     "checkpoint":CHECKPOINT,"primary_arms":len(primary),"secondary_arms":len(secondary)},sort_keys=True),flush=True)

def evaluate():
    import torch
    from janus_model.model import ByteTokenizer,parameter_count
    from janus_model.train_registry import load_checkpoint
    from janus_model.decision import continuation_avg_nll
    torch.set_num_threads(1)
    torch.manual_seed(1337)
    torch.use_deterministic_algorithms(True)
    pre=json.loads((ROOT/"pre.json").read_bytes())
    h=pre.pop("receipt_sha256");req(h==sha(canonical(pre)),"PRE_HASH")
    req(pre["run_id"]==os.getenv("GITHUB_RUN_ID") and pre["run_attempt"]==os.getenv("GITHUB_RUN_ATTEMPT"),"RUN_BINDING")
    ck=Path("janus_model/checkpoints/promoted.pt")
    model,_=load_checkpoint(ck,expected_sha256=CHECKPOINT)
    model.eval();limit=model.config.context_length;req(limit==128,"CONTEXT_WINDOW")
    def score(arm,choices):
        text=arm["prompt"];ids=ByteTokenizer.encode(text,bos=True)
        expected_slot=list(text.encode("utf-8")[:SLOT])
        req(len(expected_slot)==SLOT and ids[1:1+SLOT]==expected_slot,"TOKEN_SLOT")
        vals={};traces={}
        for label in choices:
            req(len(ids)+len(ByteTokenizer.encode(label))<=limit,"CONTEXT_TRUNCATION")
            seen=[]
            def hook(mod,args):
                a=args[0].detach().cpu().tolist()[0]
                req(a[1:1+SLOT]==expected_slot,"CONTENT_NOT_VISIBLE")
                seen.append({"tokens":len(a),"input_sha256":sha(canonical(a))})
            handle=model.token.register_forward_pre_hook(hook)
            t=time.perf_counter()
            try:
                with torch.inference_mode():v=continuation_avg_nll(model,text,label)
            finally:handle.remove()
            req(len(seen)==len(ByteTokenizer.encode(label)),"FORWARD_COUNT")
            vals[label]=v;traces[label]={"forward_calls":len(seen),"first_input_sha256":seen[0]["input_sha256"],
                  "max_context_tokens":max(x["tokens"] for x in seen),"seconds":time.perf_counter()-t}
        winner=min(vals,key=lambda x:(vals[x],x))
        return {"arm":arm["arm"],"content_kind":arm["content_kind"],"prompt_sha256":sha(text.encode()),"slot_sha256":sha(bytes(expected_slot)),
                "nll":vals,"winner":winner,"trace":traces,"full_content_slot_visible":True}
    p=[score(x,pre["primary_choices"]) for x in pre["primary_prompts"]]
    s=[score(x,pre["secondary_choices"]) for x in pre["secondary_prompts"]]
    for row in p:
        row["correct"]=row["winner"]==pre["correct_primary"]
        row["correct_label_nll"]=row["nll"][pre["correct_primary"]]
    c,pl,rel=p
    secondary_diff=sum(x["nll"]!=s[0]["nll"] for x in s[3:])
    result={"schema":"janus.r25d.semantic_native_result.v1","run_id":os.getenv("GITHUB_RUN_ID"),"pre_receipt_sha256":h,
            "checkpoint_sha256":CHECKPOINT,"parameter_count":parameter_count(model),"context_length":limit,"content_slot_bytes":SLOT,
            "primary_correct_label":pre["correct_primary"],"primary":p,"secondary":s,"beetle_sources_scored":len(s)-3,
            "beetle_sources_changing_nll":secondary_diff,"relevant_vs_control_nll_gain":c["correct_label_nll"]-rel["correct_label_nll"],
            "relevant_vs_placebo_nll_gain":pl["correct_label_nll"]-rel["correct_label_nll"],
            "mechanical_semantic_injection_verified":True,"primary_independent_blind":False,"stale_candidate_dispatched":False,
            "original_native_score_function_used":True,"native_production_decision_executed":False,
            "training_admitted":False,"new_weights":0,"checkpoint_unchanged":sha(ck.read_bytes())==CHECKPOINT,
            "independent_ego_snap":False,"paid_calls":0,"scientific_status":"HOLD","GS_delta_awarded":0}
    result["receipt_sha256"]=sha(canonical(result));save(ROOT/"result.json",result)
    print("R25D_RESULT",json.dumps(result,sort_keys=True),flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("stage",choices=["prepare","evaluate"]);args=a.parse_args()
    (prepare if args.stage=="prepare" else evaluate)()
