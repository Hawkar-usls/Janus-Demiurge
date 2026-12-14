"""Verify actual SELF WRITER ancestor and preserve its exact bytes in main.
Only GETs against the historical source repository; never execute archived code.
"""
import base64,hashlib,json,os,subprocess
from pathlib import Path
from janus_model.extensions.temporal_address import seal,verified
from restored.monkey_evolution_archive_r1 import blob,snapshot,validate_record,need,MAX_SOURCE_BYTES
from janus_genesis.monkey_patcher import MonkeyPatcher
SOURCE=Path("ancestry/anti_stub/JANUS_SELF_WRITER_REAL_REPAIR_001.json")
SOURCE_BLOB="62d67d0bd1a83475c08ecb0bd40589034ce45071"
ROOT=Path("demiurge/conductor/state/EXTERNAL_EVOLUTION_DGM_R1")
REPO="Hawkar-usls/janus-meta-registry"
PARENT="df024a40683da1dfa746a19338c8c1167c40d1f0"
MERGE="1245c05f0002cce3193e50d8a5edb7f37a6c2d87"
TARGET="modules/autonomy_coder/real_operational_consumer.py"
OLD="7a28b110fef7c7458372ba50c9e5d37224d4c0a0"
NEW="c787f96523442cf314f2327bf57af658a06e1a47"
def gh(endpoint):
    p=subprocess.run(["gh","api","--method","GET","repos/"+REPO+"/"+endpoint],capture_output=True,timeout=25)
    need(p.returncode==0 and len(p.stdout)<=1000000,"SOURCE_API")
    return json.loads(p.stdout)
def exact_source(commit,expected):
    q=gh("contents/"+TARGET+"?ref="+commit)
    need(q["path"]==TARGET and q["sha"]==expected and q["encoding"]=="base64"
         and 0<q["size"]<=MAX_SOURCE_BYTES,"SOURCE_METADATA")
    raw=base64.b64decode("".join(q["content"].split()),validate=True)
    need(len(raw)==q["size"],"SOURCE_LENGTH")
    return raw,snapshot(raw,expected)
def run_receipt(id,head=None):
    q=gh("actions/runs/"+str(id))
    need(q["id"]==id and q["repository"]["full_name"]==REPO and q["status"]=="completed"
         and q["conclusion"]=="success" and (head is None or q["head_sha"]==head),"HISTORICAL_CI")
    return {"id":id,"head":q["head_sha"],"name":q["name"],"conclusion":q["conclusion"],
            "url":q["html_url"]}
def write(path,data):
    with path.open("x",encoding="utf8") as f:json.dump(data,f,sort_keys=True,allow_nan=False)
def main():
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge"
         and os.environ.get("GITHUB_REF")=="refs/heads/main" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","SCOPE")
    raw=SOURCE.read_bytes();need(blob(raw)==SOURCE_BLOB,"ANCESTOR_PIN")
    history=json.loads(raw)
    need(history["installation"]["merge_commit_sha"]==MERGE and history["installation"]["previous_commit_sha"]==PARENT
         and history["installation"]["postmerge_target_git_blob_sha"]==NEW
         and history["defect"]["original_git_blob_sha"]==OLD and history["installation"]["authority_delta"]==0
         and history["limits"]["native_demiurge_authorship_proven"] is False,"ANCESTOR_BIND")
    c=gh("git/commits/"+MERGE)
    need(c["sha"]==MERGE and PARENT in [x["sha"] for x in c["parents"]],"GIT_LINEAGE")
    pr=gh("pulls/394")
    need(pr["merged"] is True and pr["merge_commit_sha"]==MERGE and pr["base"]["repo"]["full_name"]==REPO,"MERGED_PR")
    before,b=exact_source(PARENT,OLD);after,a=exact_source(MERGE,NEW)
    ci=run_receipt(41181981029,MERGE);rollback=run_receipt(41182302141)
    rejected=[]
    for v in history["model_proposal"]["raw_variants"]:
        need(v["original_verdict"]=="REJECTED_BY_NO_IMPORT_AST","NEGATIVE_VARIANT")
        rejected.append({"source":v["source"],"reported_sha256":v["source_sha256"],
                         "observed_sha256":hashlib.sha256(v["source"].encode()).hexdigest(),
                         "verdict":v["original_verdict"],"authority":False})
    need(len(rejected)==2,"NEGATIVE_COVERAGE")
    rec=seal({"schema":"janus.monkey.evolution_archive.r1","source_history_blob":SOURCE_BLOB,
          "source_repository":REPO,"target":TARGET,"defect":history["defect"]["class"],
          "parent_commit":PARENT,"repair_commit":MERGE,"before":b,"after":a,
          "merged_pr":394,"historical_ci":ci,"historical_rollback_witness":rollback,
          "rejected_variants":rejected,"ego_independent_verdict":None,
          "historical_external_teacher":history["model_proposal"]["model"],
          "native_authorship_proven":False,"automatic_apply":False,"authority":False,
          "status":"HISTORICAL_REPAIR_VERIFIED__NEW_APPLICATION_HOLD"})
    ROOT.mkdir(parents=True,exist_ok=True)
    archive=ROOT/(rec["sha256"]+".json")
    if archive.exists():need(validate_record(json.loads(archive.read_bytes()))==rec,"ARCHIVE_COLLISION")
    else:write(archive,rec)
    # Read back using the existing public MonkeyPatcher ABI, not a replacement.
    matching=MonkeyPatcher.inspect_evolution_archive(archive,current_source=before)
    changed=MonkeyPatcher.inspect_evolution_archive(archive,current_source=after)
    need(matching["source_exact_match"] and not changed["source_exact_match"] and matching["authority"] is False,"REUSE_GUARD")
    receipt=seal({"schema":"janus.atlas.dgm.archive_receipt.r1","run":os.environ["GITHUB_RUN_ID"],
        "archive":rec["sha256"],"verified_source_bytes":len(before)+len(after),
        "historical_repairs":1,"rejected_variants":len(rejected),"exact_match_check":matching,
        "changed_source_check":changed,"independent_ego":False,"new_repairs":0,"gradient_updates_new":0,
        "production_promotion":False,"authority":False,"gs_delta":0})
    write(ROOT/(os.environ["GITHUB_RUN_ID"]+"-receipt.json"),receipt)
    print("ATLAS_DGM_ARCHIVE",json.dumps(receipt,sort_keys=True),flush=True)
if __name__=="__main__":main()
