"""Return only verified AIFC candidate data to the working Conductor input.
No historical authority, training, dispatch or replacement of originals."""
import hashlib,json,os,sys,urllib.request,zipfile
from io import BytesIO
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.beacon_external_receiver import check,seal
from tools.demiurge_conductor import bounded_signal
REPO="Hawkar-usls/Janus-Demiurge"
PIN="5b28429a7625e9b3d5b47f401379ef8bb64f3fa7"
BASE="research/aifc_causal_immunity/48405426641/recovery/48409062916"
RUN=48409062916
ZIP="c3ff94f3cffd422996a3a68f484727eb2d357963b97d045efaf117cd71d05ab8"
JSON="62102895143400b9cca8d68ff2abfaf0ee6ba2125cf1245aed3103998e208893"
REPORT="64a12ccba3006cb61312001f87db6d74d9c7acaaf8e383de34b9886a250a2d32"
DEST=ROOT/"demiurge/conductor/state/AIFC_CAUSAL_READMISSION.json"
GEN=ROOT/"demiurge/conductor/evidence/aifc/48405426641/48409062916"
def req(v,m):
    if not v:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def raw(path):
    u="https://raw.githubusercontent.com/"+REPO+"/"+PIN+"/"+BASE+"/"+path
    with urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":"JANUS-AIFC-READMISSION"}),timeout=20) as f:b=f.read(100001)
    req(0<len(b)<=100000,"SIZE");return b
def load_bundle():
    report=json.loads(raw("report.json"))
    check(report)
    req(report["sha256"]==REPORT and report["run"]==str(RUN) and report["baseline"]=="2/2_VERIFIED" and report["scientific_status"]=="HOLD" and report["native_readmission"] is False and report["gs_delta"]==0 and all(report["negative_controls"].values()) and len(report["negative_controls"])==3,"REPORT")
    files={"report.json":raw("report.json")}
    roles={"beacon-from-nimb":("BEACON","NIMB"),"nimb-from-beacon":("NIMB","BEACON")}
    for name,(target,donor) in roles.items():
        row={k:raw(name+"/"+k) for k in ("original.zip","candidate-admission.json","donor-receipt.json","recovery-receipt.json")}
        r=json.loads(row["recovery-receipt.json"]);check(r)
        req(r in report["recoveries"] and r["target_role"]==target and r["donor_role"]==donor and r["decision"]=="RECOVERED_CANDIDATE_NEW_GENERATION" and r["authority"] is False and r["learning_authorized"] is False and r["source_overwritten"] is False and r["gs_delta"]==0,"RECOVERY")
        req(sha(row["original.zip"])==ZIP==r["original_zip_sha256"] and sha(row["candidate-admission.json"])==JSON==r["candidate_receipt_sha256"] and sha(row["donor-receipt.json"])==r["donor_receipt_bytes_sha256"],"HASH")
        d=json.loads(row["donor-receipt.json"]);check(d)
        req(d["sha256"]==r["donor_seal"] and d["role"]==donor and d["authority"] is False,"DONOR")
        with zipfile.ZipFile(BytesIO(row["original.zip"])) as z:
            req(z.namelist()==["candidate-admission.json"] and z.read("candidate-admission.json")==row["candidate-admission.json"],"ZIP")
        a=json.loads(row["candidate-admission.json"])
        req(a["scientific_status"]=="HOLD" and a["anarchy"]["authority_promotion"] is False and a["ego"]["gs_delta"]==0,"SCOPE")
        files.update({name+"/"+k:v for k,v in row.items()})
    req(len(files)==9,"COUNT")
    return files
def main():
    files=load_bundle()
    for k,v in files.items():
        dst=GEN/k
        req(not dst.is_symlink(),"SYMLINK")
        if dst.exists():req(dst.read_bytes()==v,"IMMUTABLE_CONFLICT")
        else:dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(v)
    req(all((GEN/k).read_bytes()==v for k,v in files.items()),"READBACK")
    state=seal({"schema":"janus.aifc.causal_readmission.v1","status":"VERIFIED_CANDIDATE_DATA_AVAILABLE","state":"SCIENTIFIC_HOLD",
        "record_count":2,"training_eligible_count":0,"source_run":RUN,"source_commit":PIN,"generation":str(GEN.relative_to(ROOT)),
        "files_sha256":{k:sha(v) for k,v in sorted(files.items())},"authority":False,"learning_authorized":False,"dispatch_authorized":False,"gs_delta":0})
    if DEST.exists():
        prior=json.loads(DEST.read_bytes());check(prior)
        req(prior==state,"STATE_CONFLICT")
    else:DEST.parent.mkdir(parents=True,exist_ok=True);DEST.write_text(json.dumps(state,indent=2,sort_keys=True)+"\n")
    # Original Conductor parser is exercised after checkout; it may prefer origin/main,
    # which is rechecked in the workflow after persistence.
    check(json.loads(DEST.read_bytes()))
    print("AIFC_READMISSION_READY=9/9; TRAINING_ELIGIBLE=0")
if __name__=="__main__":main()
