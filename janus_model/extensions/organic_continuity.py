"""R1 organic continuity: fail-closed production admission, separate from research.
No generic self-asserted PASS evidence is accepted. Positive independent adapters
must be explicitly implemented before production authority can be granted.
"""
import hashlib,json,math,os,sys
from pathlib import Path
from janus_model.extensions import native_continuity as c
LAW=Path("janus_model/contracts/LAW_OF_ORGANIC_CONTINUITY.json")
LAW_BLOB="d6ee7b0a2ebb8d5247761f9194217ef2eee074bb"
LAW_COMMIT="09a016e32ee689bc1939d57f5e31e701836f406c"
EXAMS=("HEREDITY","RETENTION","INDIVIDUALITY","SYMBIOSIS","AUTONOMY","INDEPENDENCE","CONTINUITY")
OUT=Path("runtime/organic-continuity")
def need(x,msg):
    if not x:raise ValueError(msg)
def sha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
def law():
    raw=LAW.read_bytes()
    need(hashlib.sha1(b"blob "+str(len(raw)).encode()+bytes([0])+raw).hexdigest()==LAW_BLOB,"ORGANIC_LAW_PIN")
    x=json.loads(raw);need(x["schema"]=="janus.architecture.law_of_organic_continuity.v1","ORGANIC_LAW_SCHEMA")
    return {"commit":LAW_COMMIT,"blob":LAW_BLOB,"sha256":hashlib.sha256(raw).hexdigest()}
def exam(status,reason,**observations):
    need(status in ("PASS","FAIL","HOLD"),"ORGANIC_STATUS")
    return {"status":status,"reason":reason,"observations":observations}
def aggregate(exams):
    need(set(exams)==set(EXAMS),"ORGANIC_EXAMS")
    statuses=[exams[x]["status"] for x in EXAMS]
    need(all(x in ("PASS","FAIL","HOLD") for x in statuses),"ORGANIC_INVALID_STATUS")
    return "FAIL" if "FAIL" in statuses else "PASS" if all(x=="PASS" for x in statuses) else "HOLD"
def base_exams():
    return {k:exam("HOLD","INDEPENDENT_CANDIDATE_BOUND_EVIDENCE_NOT_AVAILABLE") for k in EXAMS}
def finish(scope,exams,observations):
    status=aggregate(exams)
    # R1 deliberately has no positive trust adapter. A local screen can never
    # mint production authority or a GS award, even if its observations improve.
    need(status!="PASS","ORGANIC_POSITIVE_ADAPTER_NOT_IMPLEMENTED")
    result={"schema":"janus.organic_continuity.r1.receipt.v1","scope":scope,"run":os.environ.get("GITHUB_RUN_ID"),"attempt":os.environ.get("GITHUB_RUN_ATTEMPT"),"law":law(),"exams":exams,"status":status,"production_admission":False,"gs_delta":0,"research_allowed_by_this_contract":True,"observations":observations}
    result["sha256"]=sha(result)
    return result
def audit_population():
    from tools import demiurge_population_r7 as pop
    import torch,random
    checks=base_exams();obs={}
    try:
        c.configure();h=pop.head();need(h is not None,"POPULATION_MISSING")
        hist=pop.history(h);need(len(hist)>=2,"POPULATION_HISTORY")
        rows={}
        for a,row in h["agents"].items():
            entry=row["working"];need(entry and entry["agent"]==a,"AGENT_ID")
            model,m,s=pop.unpack(pop.ROOT,entry,OUT/("restore-"+a))
            offset=m["identity"]["optimizer_step_offset"]
            need(all(v["step"].item()==offset+m["step"] for v in s["optimizer"]["state"].values()),"OPTIMIZER_STEPS")
            torch.Generator().set_state(s["torch_rng"]);torch.Generator().set_state(s["batch_rng"]);random.Random().setstate(s["python_rng"])
            prev=hist[-2]["agents"][a]["working"]
            need(row["parent_tensor"]==prev["tensor_sha256"],"PARENT_LINEAGE")
            rows[a]={"tensor":entry["tensor_sha256"],"parent_tensor":row["parent_tensor"],"optimizer_steps":offset+m["step"],"archive_sha256":entry["archive_sha256"],"local_retention":row["maat"]["promote"] and row["peer_nonregression"],"local_relative_own_gain":(row["before"][a]-row["after"][a])/row["before"][a],"accepted_transfers":row["accepted"]}
        need(len(rows)==2 and len({v["tensor"] for v in rows.values()})==2,"DISTINCT_LINEAGES")
        obs={"population_head":h["sha256"],"cycles":len(hist),"agents":rows,"research_head_only":True}
        checks["HEREDITY"]=exam("PASS","CURRENT_R7_WORKING_ARCHIVES_RESTORED_LOCALLY",agents=len(rows),optimizer_rng_trace_readback=True)
        checks["INDIVIDUALITY"]=exam("PASS","CURRENT_R7_DISTINCT_PARENT_BOUND_LINEAGES",agents=len(rows))
        checks["RETENTION"]=exam("HOLD" if all(v["local_retention"] for v in rows.values()) else "FAIL","HISTORICAL_LOCAL_MAAT_ONLY_NOT_INDEPENDENT")
        checks["SYMBIOSIS"]=exam("HOLD","NO_MATCHED_INDEPENDENT_MUTUAL_BENEFIT",accepted_transfers=sum(v["accepted_transfers"] for v in rows.values()))
        checks["AUTONOMY"]=exam("HOLD","REFUSAL_NOT_INDEPENDENTLY_EXAMINED")
        checks["INDEPENDENCE"]=exam("HOLD","NO_INDEPENDENT_TEACHER_FREE_ABILITY_EXAM")
        checks["CONTINUITY"]=exam("HOLD","CURRENT_AUDIT_LOCAL_RESTORE_NOT_SEPARATE_RUNNER_ATTESTATION")
    except Exception as e:
        checks["HEREDITY"]=exam("FAIL","POPULATION_CUSTODY_AUDIT_ERROR",error=type(e).__name__,detail=str(e)[:180])
    # The new generation proof is reported separately; no historical agent audit grants native promotion.
    from janus_model.extensions import generation67_proof as g67
    proof=g67.runtime_status()
    write(g67.STATUS,proof)
    obs["generation67_proof"]={"status":proof["status"],"sha256":proof["sha256"],"baseline_bound":proof["baseline_bound"],"development_proven":False}
    print("GENERATION67_PROOF",json.dumps(proof,sort_keys=True),flush=True)
    result=finish("HISTORICAL_R7_WORKING_POPULATION_AUDIT",checks,obs)
    write(OUT/"population-audit.json",result)
    print("ORGANIC_POPULATION_AUDIT",json.dumps({"status":result["status"],"exams":{k:v["status"] for k,v in checks.items()},"sha256":result["sha256"],"observations":obs},sort_keys=True),flush=True)
def review_native():
    receipt=read("runtime/training-receipt.json")
    parent=Path("janus_model/checkpoints/promoted.pt")
    candidate=Path("runtime/candidate.pt")
    checks=base_exams()
    observed_parent=c.filehash(parent) if parent.is_file() else None
    need(observed_parent==receipt["parent_checkpoint_sha256"],"ORGANIC_PARENT_MISMATCH")
    local=receipt["status"];need(local in ("PROMOTED","REJECTED"),"LOCAL_STATUS")
    if local=="PROMOTED":
        need(candidate.is_file() and c.filehash(candidate)==receipt["candidate_checkpoint_sha256"],"ORGANIC_CANDIDATE_BYTES")
    gate=receipt["promotion_gate"]
    checks["RETENTION"]=exam("HOLD" if gate["adaptive_nonregression"] and gate["anchor_nonregression"] else "FAIL","LOCAL_MAAT_NOT_INDEPENDENT",local_adaptive_nonregression=gate["adaptive_nonregression"],local_anchor_nonregression=gate["anchor_nonregression"])
    try:
        root=Path("runtime/native-continuity");rec=read(root/"latest-receipt.json")
        need(receipt["continuity"]["receipt"]==rec,"CONTINUITY_RECEIPT_BINDING")
        m=read(root/"latest.json")["manifest"];s,m=c.read(root,m["identity"],rec["manifest_sha256"])
        need(m["identity"]["parent"]==observed_parent and m["step"]==receipt["steps"] and all(v["step"].item()==m["step"] for v in s["optimizer"]["state"].values()),"NATIVE_CONTINUITY_BIND")
        checks["HEREDITY"]=exam("HOLD","LOCAL_CANDIDATE_STATE_VERIFIED_PARENT_OPTIMIZER_INHERITANCE_NOT_ESTABLISHED",local_steps=m["step"],local_resume=receipt["continuity"]["resumed_from_step"],manifest=rec["manifest_sha256"])
    except Exception as e:
        checks["HEREDITY"]=exam("FAIL","CONTINUITY_CUSTODY_INVALID",error=type(e).__name__)
    # CHAMPION never changes here. Keep a bounded, recoverable CANDIDATE
    # namespace distinct from EXPERIENCE (the immutable admission receipts).
    custody={"status":"HOLD_NO_VALID_STATE","archive":None}
    if checks["HEREDITY"]["status"]!="FAIL" and observed_parent:
        import gzip
        candidate_root=Path("janus_model/state/organic-continuity/candidates")
        records=list(candidate_root.glob("*/*/custody.json"))
        siblings=list((candidate_root/observed_parent).glob("*/custody.json"))
        if len(records)<4 and len(siblings)<2:
            dest=candidate_root/observed_parent/(os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"])
            need(not dest.exists(),"CANDIDATE_REPLAY")
            raw=(root/"latest.json").read_bytes()
            packed=gzip.compress(raw,compresslevel=6,mtime=0)
            if len(packed)<=8*1024*1024:
                dest.mkdir(parents=True)
                archive=dest/"continuity.json.gz";archive.write_bytes(packed)
                need(gzip.decompress(archive.read_bytes())==raw,"CANDIDATE_ARCHIVE_ROUNDTRIP")
                custody={"schema":"janus.organic_continuity.candidate.v1","status":"RESEARCH_CUSTODY_ONLY","parent":observed_parent,"run":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"archive":str(archive),"archive_sha256":c.filehash(archive),"manifest_sha256":rec["manifest_sha256"],"training_receipt_sha256":c.filehash("runtime/training-receipt.json"),"local_status":local,"steps":receipt["steps"],"production_authority":False,"gs_delta":0}
                custody["sha256"]=sha(custody)
                write(dest/"custody.json",custody)
            else: custody={"status":"HOLD_ARCHIVE_SIZE_BUDGET","archive":None}
        else: custody={"status":"HOLD_ARCHIVE_COUNT_BUDGET","archive":None}
    checks["INDIVIDUALITY"]=exam("HOLD","SINGLE_MODEL_NO_POPULATION_IDENTITY_EXAM",parent_sha256=observed_parent)
    checks["SYMBIOSIS"]=exam("HOLD","NO_PAIRED_AGENT_COUNTERFACTUAL")
    checks["AUTONOMY"]=exam("HOLD","NO_AGENT_REFUSAL_EXAM")
    checks["INDEPENDENCE"]=exam("HOLD","LOCAL_TRAINING_IS_NOT_INDEPENDENT_ABILITY_EXAM",external_teacher_used=receipt["claim_ceiling"]["external_llm_used_for_training_or_inference"])
    checks["CONTINUITY"]=exam("HOLD","NO_CANDIDATE_BOUND_INDEPENDENT_RUNNER_RESTORE")
    from janus_model.extensions import generation67_proof as g67
    proof=g67.runtime_status(receipt=receipt,receipt_sha256=c.filehash("runtime/training-receipt.json"))
    write(g67.STATUS,proof)
    print("GENERATION67_PROOF",json.dumps(proof,sort_keys=True),flush=True)
    # Historical rejected research archives may occupy every ordinary parent
    # slot. Reserve a distinct preregistered G67 local input without deleting
    # those archives or claiming that the producer selected the successor.
    reserved={"status":"HOLD_NO_VALID_G67_LOCAL_INPUT","archive":None,"production_authority":False,"successor_selected":False}
    if local=="PROMOTED" and proof["candidate_bound"] and checks["HEREDITY"]["status"]!="FAIL":
        from janus_model.extensions import g67_candidate_custody
        try:
            reserved=g67_candidate_custody.reserve(g67.load_protocol(),receipt,proof,s,m,rec)
        except Exception as exc:
            reserved={"status":"HOLD_G67_INPUT_CUSTODY_ERROR","error":type(exc).__name__,
                      "detail":str(exc)[:180],"archive":None,"production_authority":False,"successor_selected":False}
    print("GENERATION67_INPUT_CUSTODY",json.dumps(reserved,sort_keys=True),flush=True)
    result=finish("NATIVE_PRODUCTION_ADMISSION",checks,{"generation67_proof":proof,"parent":observed_parent,"candidate":receipt.get("candidate_checkpoint_sha256"),"training_receipt_sha256":c.filehash("runtime/training-receipt.json"),"local_training_status":local,"steps":receipt["steps"],"candidate_custody":custody,"generation67_input_custody":reserved,"working_checkpoint_preserved":True})
    write(OUT/"native-admission.json",result)
    dest=Path("janus_model/state/organic-continuity")/(str(os.environ["GITHUB_RUN_ID"])+"-"+str(os.environ["GITHUB_RUN_ATTEMPT"])+".json")
    need(not dest.exists(),"ORGANIC_REPLAY")
    write(dest,result)
    print("ORGANIC_NATIVE_ADMISSION",result["status"],result["sha256"],flush=True)
if __name__=="__main__":
    if sys.argv[1]=="audit":audit_population()
    elif sys.argv[1]=="native":review_native()
    else:raise ValueError("ORGANIC_MODE")
