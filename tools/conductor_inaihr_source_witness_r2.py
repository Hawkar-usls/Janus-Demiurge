"""Historical ESSENCE source witness adapted to iNAiHR hypothesis routes.

Read exact pinned GitHub JSON bytes, never execute or assign training labels.
Source identity is a prerequisite, not an independent scientific exam.
"""
import base64
import hashlib
import json
import os
import re
from pathlib import Path
from janus_model.extensions.semantic_synthesis_context import canonical_bytes, sha256_bytes
from janus_model.extensions.temporal_address import seal, digest
from tools.conductor_organism_observation import gh_read

CONTEXT = Path("janus_model/state/JANUS_SEMANTIC_SYNTHESIS_CONTEXT.json")
ROOT = Path("demiurge/conductor/state/INAIHR_SOURCE_WITNESS_R2")
# Separate immutable extension: never rewrite an R2 context receipt.
EYE_R3_ROOT = ROOT / "eye-r3"
EYE_R3_PATHS = frozenset({
    "EYE/r3/generated/EYE-R3-RECEIPT.json",
    "EYE/r3/generated/EYE-R3-MACHINE-CATALOG.json",
})
REPO = "Hawkar-usls/janus-meta-registry"
HEX40 = re.compile(r"[0-9a-f]{40}")
HEX64 = re.compile(r"[0-9a-f]{64}")
PREFIXES = ("data/AGAPE_", "EYE/r2/generated/", "EYE/generated/EYE-TRAINING-RECEIPT.json")
MAX_READS = 6
MAX_BYTES = 512 * 1024

def need(ok, message):
    if not ok:
        raise ValueError(message)

def allowed(path):
    return (isinstance(path, str) and len(path) <= 220 and path.endswith(".json")
            and path.startswith(PREFIXES)
            and all(re.fullmatch(r"[A-Za-z0-9_.-]+", p) and p not in (".","..")
                    for p in path.split("/")))

def allowed_eye_r3(path):
    return isinstance(path, str) and path in EYE_R3_PATHS

def verify_source(rec, commit, read=gh_read, *, scope=allowed):
    path = rec["path"]
    need(scope(path) and HEX40.fullmatch(commit or "")
         and HEX64.fullmatch(rec.get("sha256") or ""), "SOURCE_SCOPE")
    m = read("repos/"+REPO+"/contents/"+path+"?ref="+commit)
    need(isinstance(m, dict) and m.get("path")==path and m.get("type")=="file"
         and m.get("encoding")=="base64" and HEX40.fullmatch(m.get("sha") or "")
         and type(m.get("size")) is int and 0 < m["size"] <= MAX_BYTES, "SOURCE_UNAVAILABLE_OR_BOUND")
    content = m.get("content")
    need(isinstance(content, str) and len(content) <= 4*((MAX_BYTES+2)//3)+20000, "CONTENT_BOUND")
    raw = base64.b64decode("".join(content.split()), validate=True)
    need(len(raw)==m["size"] and len(raw)<=MAX_BYTES, "BYTE_COUNT")
    blob = hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
    need(blob==m["sha"], "GIT_BLOB_MISMATCH")
    observed = hashlib.sha256(raw).hexdigest()
    def pairs(items):
        d={}
        for k,v in items:
            need(k not in d, "DUPLICATE_KEY")
            d[k]=v
        return d
    def reject_constant(value):
        raise ValueError("NONFINITE_JSON")
    parsed=json.loads(raw, object_pairs_hook=pairs, parse_constant=reject_constant)
    need(isinstance(parsed,dict), "NON_OBJECT_SOURCE")
    match = observed==rec["sha256"]
    return {"path":path,"commit":commit,"git_blob":blob,"size_bytes":len(raw),
            "observed_sha256":observed,"graph_sha256":rec["sha256"],
            "byte_identity_verified":True,"graph_hash_matches_raw":match,
            "status":"EXACT_SOURCE_BOUND" if match else "HOLD_GRAPH_HASH_MISMATCH",
            "training_admitted":False}

def main():
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge"
         and os.environ.get("GITHUB_REF")=="refs/heads/main", "SCOPE")
    v=json.loads(CONTEXT.read_bytes())
    context=v["context_sha256"]
    need(v["schema"]=="janus.semantic_synthesis_context.v1"
         and HEX64.fullmatch(context)
         and context==sha256_bytes(canonical_bytes({k:x for k,x in v.items() if k!="context_sha256"}))
         and v["source"]["repository"]=="Hawkar-usls/iNaiHR"
         and v["capabilities"]["may_be_direct_gradient_signal"] is False, "CONTEXT_BIND")
    # Preserve the original R2 selection and six-read ceiling. A later
    # cycle may inspect the explicitly scoped R3 pair, not replay R2.
    legacy=ROOT/(context+".json")
    eye_r3=legacy.exists()
    out=EYE_R3_ROOT/(context+".json") if eye_r3 else legacy
    if out.exists():
        return
    scope=allowed_eye_r3 if eye_r3 else allowed
    rows=[];reads=0
    for c in v["candidate_context"]:
        if c["claim_status"]!="HYPOTHESIS_ROUTE_ONLY":
            continue
        commit=c["source_registry_commit"];records=c["source_records"]
        if (not HEX40.fullmatch(commit or "") or len(records)!=2
                or not all(scope(r.get("path")) and HEX64.fullmatch(r.get("sha256") or "") for r in records)
                or len({r["sha256"] for r in records})!=2
                or len({r["path"] for r in records})!=2):
            continue
        if reads+len(records)>MAX_READS:
            break
        results=[]
        for rec in records:
            reads+=1
            try:
                results.append(verify_source(rec,commit,scope=scope))
            except (ValueError,TypeError,KeyError,UnicodeError,RecursionError):
                results.append({"path":rec["path"],"commit":commit,
                                "status":"HOLD_SOURCE_VERIFICATION_FAILED","training_admitted":False})
        bound=all(r["status"]=="EXACT_SOURCE_BOUND" for r in results)
        rows.append({"candidate_id":c["candidate_id"],"source_registry_commit":commit,
                     "sources":results,"task_id":digest([c["candidate_id"],commit,results]),
                     "status":"SOURCE_BYTES_BOUND__TARGET_EXAM_HOLD" if bound else "HOLD_SOURCE_IDENTITY",
                     "training_admitted":False,"independent_target_exam":False})
    count=sum(x["status"]=="SOURCE_BYTES_BOUND__TARGET_EXAM_HOLD" for x in rows)
    result=seal({"schema":"janus.inaihr.source_witness.eye_r3.v1" if eye_r3 else "janus.inaihr.source_witness.r2","context":context,
                 "run":os.environ["GITHUB_RUN_ID"],"routes":rows,"network_reads":reads,
                 "bound_routes":count,"status":"SOURCE_WITNESS_ONLY__INDEPENDENT_TARGET_EXAM_HOLD" if count else "HOLD_NO_BOUND_ROUTE",
                 "scope":"Pinned raw source bytes only; no truth, novelty, training or independent task attestation.",
                 "authority":False,"training_admitted":False,"gradient_updates_new":0,"gs_delta":0})
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf-8") as f:
        json.dump(result,f,sort_keys=True,allow_nan=False)
    print("INAIHR_SOURCE_WITNESS_EYE_R3" if eye_r3 else "INAIHR_SOURCE_WITNESS_R2",result["status"],count,reads,flush=True)

if __name__=="__main__":
    main()
