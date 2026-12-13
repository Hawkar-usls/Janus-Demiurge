"""Reattach old repair certificates and the original SELF WRITER assessor.
Read exact known-good source and compare current source; do not execute it.
"""
import base64
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
from restored.anti_stub_scoped_recovery import assess, GOOD_BLOB, TARGET, INSTALL, ARCHIVE_FILE_BLOB
from tools.conductor_anti_stub_federation import git_blob
from tools.conductor_organism_observation import gh_read, SHA

REGISTRY = "Hawkar-usls/janus-meta-registry"
GENESIS = "Hawkar-usls/Janus_Genesis"
ANCESTRY = Path("ancestry/anti_stub")

def exact_file(repo,path,commit,read):
    if not isinstance(commit,str) or not SHA.fullmatch(commit):
        raise ValueError("SOURCE_COMMIT")
    obj=read("repos/"+repo+"/contents/"+quote(path,safe="/")+"?ref="+commit)
    if not isinstance(obj,dict) or obj.get("path")!=path or obj.get("encoding")!="base64":
        raise ValueError("SOURCE_READ")
    raw=base64.b64decode("".join(obj["content"].split()),validate=True)
    if not 0<len(raw)<=180000 or git_blob(raw)!=obj.get("sha"):
        raise ValueError("SOURCE_BLOB")
    return raw

def pinned(name,blob):
    raw=(ANCESTRY/name).read_bytes()
    if git_blob(raw)!=blob:
        raise ValueError("HISTORICAL_CERTIFICATE")
    return raw,json.loads(raw)

def replay(federation,read=gh_read):
    by_repo={v.get("repository"):v.get("commit") for v in federation["organs"].values()}
    results=[]
    try:
        raw,cert=pinned("JANUS_SELF_WRITER_REAL_REPAIR_001.json",ARCHIVE_FILE_BLOB)
        if cert["installation"]["postmerge_target_git_blob_sha"]!=GOOD_BLOB or cert["installation"]["merge_commit_sha"]!=INSTALL:
            raise ValueError("CERTIFICATE_TARGET")
        current=exact_file(REGISTRY,TARGET,by_repo.get(REGISTRY),read)
        known=exact_file(REGISTRY,TARGET,INSTALL,read)
        result=assess(current,known,by_repo[REGISTRY],hashlib.sha256(raw).hexdigest())
        results.append({"mechanism":"ORIGINAL_SELF_WRITER_SCOPED_RECOVERY","result":result})
    except (ValueError,KeyError,TypeError,OSError) as e:
        results.append({"mechanism":"ORIGINAL_SELF_WRITER_SCOPED_RECOVERY","status":"HOLD_SOURCE_OR_CERTIFICATE","reason":type(e).__name__})
    try:
        raw,cert=pinned("REAL-SOURCE-AUTO-REPAIR-43285311135.json","b8e13a15d1ca1e60792a28dc80a78cd8533a293a")
        r=cert["repair"]
        current=exact_file(GENESIS,r["target"],by_repo.get(GENESIS),read)
        blob=git_blob(current)
        status=("CERTIFIED_FIXED_BYTES_PRESENT__CURRENT_RUNTIME_NOT_RETESTED" if blob==r["candidate_git_blob_sha"] else
                "HISTORICAL_EXACT_PREIMAGE__ROUTE_TO_ORIGINAL_NEXUS_EXAM" if blob==r["preimage_main_git_blob_sha"] else "HOLD_UNREVIEWED_SOURCE")
        results.append({"mechanism":"ORIGINAL_NEXUS_REAL_SOURCE_REPAIR","repository":GENESIS,
                        "path":r["target"],"source_commit":by_repo[GENESIS],"source_blob":blob,
                        "certificate_sha256":hashlib.sha256(raw).hexdigest(),"status":status,
                        "original_workflow":".github/workflows/janus-nexus-real-source-auto-repair-v1.yml",
                        "historical_run":cert["successful_run"]["id"],"current_exam_run":None})
    except (ValueError,KeyError,TypeError,OSError) as e:
        results.append({"mechanism":"ORIGINAL_NEXUS_REAL_SOURCE_REPAIR","status":"HOLD_SOURCE_OR_CERTIFICATE","reason":type(e).__name__})
    return results
