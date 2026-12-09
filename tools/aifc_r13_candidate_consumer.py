"""AIFC candidate handoff; no scientific or training authority."""
import hashlib,json,os,re,sys,time,urllib.request,zipfile
from io import BytesIO
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
ROLE="BEACON"
SOURCE="Hawkar-usls/AIFC"
BRANCH="evidence/prospective-48403332309"
RUN=48405426641
ART=16336415185
HASH="c3ff94f3cffd422996a3a68f484727eb2d357963b97d045efaf117cd71d05ab8"
BASE="conformance/distributed-causal-immunity/48405426641/"
def req(v,m):
    if not v:raise ValueError(m)
def get(url,limit=100000):
    req(url.startswith(("https://api.github.com/","https://raw.githubusercontent.com/")),"HOST")
    with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"JANUS-AIFC-R13"}),timeout=15) as f:
        raw=f.read(limit+1)
    req(0<len(raw)<=limit,"SIZE")
    return raw
def api(path):return json.loads(get("https://api.github.com/repos/"+SOURCE+"/"+path))
def main():
    run=api("actions/runs/"+str(RUN))
    req(run["id"]==RUN and run["head_sha"]=="3bcbf436da533e11632dbf6468599c7706de8e13" and run["conclusion"]=="success" and run["status"]=="completed","RUN_ORIGIN")
    for i in range(12):
        try:
            head=api("git/ref/heads/"+BRANCH)["object"]["sha"]
            req(re.fullmatch("[0-9a-f]{40}",head),"SOURCE_HEAD")
            url="https://raw.githubusercontent.com/"+SOURCE+"/"+head+"/"+BASE
            zraw=get(url+"original.zip",4096)
            raw=get(url+"candidate-admission.json",4096)
            break
        except (OSError,ValueError,KeyError):
            if i==11:raise
            time.sleep(10)
    req(hashlib.sha256(zraw).hexdigest()==HASH,"ORIGINAL_ZIP_HASH")
    with zipfile.ZipFile(BytesIO(zraw)) as z:
        req(z.namelist()==["candidate-admission.json"] and z.getinfo("candidate-admission.json").file_size<=4096,"ZIP_LAYOUT")
        req(z.read("candidate-admission.json")==raw,"RECEIPT_BYTES")
    x=json.loads(raw)
    req(x["schema"]=="AIFC/causal-continuity-candidate/v1" and x["source_run"]==48403332309 and x["source_head"]=="e96fdb415230852bb1893c1e20d5f19e8f816634" and x["release_id"]==475819800 and x["verified_assets"]==15 and x["verified_original_zips"]==7 and x["reproduced_versions"]==3 and x["scope"]=="PROSPECTIVE_LOCAL_REPRODUCTION_ONLY" and x["historical_artifacts_restored"]==0 and x["scientific_status"]=="HOLD" and x["anarchy"]["authority_promotion"] is False and x["ego"]["gs_delta"]==0,"SCOPE")
    report={"schema":"janus.aifc.r13.consumer.v1","role":ROLE,"consumer_repo":os.environ["GITHUB_REPOSITORY"],"consumer_run":os.environ["GITHUB_RUN_ID"],"consumer_sha":os.environ["GITHUB_SHA"],"source_repo":SOURCE,"source_export_sha":head,"source_run":RUN,"source_artifact":ART,"original_zip_sha256":HASH,"receipt_sha256":hashlib.sha256(raw).hexdigest(),"decision":"CANDIDATE_RECEIVED_VERIFIED","scientific_status":"HOLD","learning_authorized":False,"authority":False,"gs_delta":0}
    from tools.beacon_external_receiver import seal,check
    from tools.beacon_native_provenance_verifier import digest
    digest(HASH)
    report=seal(report)
    check(report)
    # Same GitHub platform and operator: no independent external witness.

    out=Path("research/aifc_causal_immunity")/str(RUN)
    out.mkdir(parents=True,exist_ok=True)
    req(not (out/"consumer-receipt.json").exists(),"RECEIPT_ALREADY_EXISTS")
    for name,content in (("original.zip",zraw),("candidate-admission.json",raw)):
        target=out/name
        req(not target.is_symlink(),"SYMLINK")
        if target.exists(): req(target.read_bytes()==content,"EXISTING_EVIDENCE_CONFLICT")
        else: target.write_bytes(content)
    (out/"consumer-receipt.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print("AIFC_R13_"+ROLE+"_RECEIVED_VERIFIED")
if __name__=="__main__":main()
