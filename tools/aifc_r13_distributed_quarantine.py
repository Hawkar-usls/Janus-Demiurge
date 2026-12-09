"""Read-only candidate quarantine for actual AIFC replicas, no runtime authority."""
import hashlib,json,os,sys,urllib.request,urllib.error,zipfile
from io import BytesIO
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.beacon_external_receiver import seal,check
from tools.conductor_organism_observation import lifecycle_observation
HASH="c3ff94f3cffd422996a3a68f484727eb2d357963b97d045efaf117cd71d05ab8"
RECEIPT="62102895143400b9cca8d68ff2abfaf0ee6ba2125cf1245aed3103998e208893"
SOURCE="6997df6c15b04e39061c6d795829ecb3f0907ff6"
PINS={
"BEACON":("Hawkar-usls/Janus-Demiurge","a78ad655a211c30e3954a1bbc1eff71082967e92",48408014880,"18a2af340c950469bea408908ed796ae9372ad35","c436b981e8eb43fc5563d2c109fbc2d463fbfe82bd052bb6074cd15fc680e2fd"),
"NIMB":("Hawkar-usls/Demi_Head","55df7be25a18a2ca780fd4452e77f63a68fb60cc",48407738387,"0c1778284e34f8efa4149c5fbc6c61c36c580ffb","577583425997adbc9b8b8cb2e611eb5d96417148e40bc9d7b094ed33dc90477e")}
def sha(b):return hashlib.sha256(b).hexdigest()
def req(ok,m):
    if not ok:raise ValueError(m)
def get(url):
    headers={"User-Agent":"JANUS-R13-QUARANTINE"}
    if url.startswith("https://api.github.com/"):
        headers.update({"Authorization":"Bearer "+os.environ["GH_TOKEN"],"Accept":"application/vnd.github+json"})
    else: req(url.startswith("https://raw.githubusercontent.com/"),"HOST")
    with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=20) as f:b=f.read(1000000)
    req(0<len(b)<1000000,"SIZE")
    return b
def raw(repo,head,path):return get("https://raw.githubusercontent.com/"+repo+"/"+head+"/"+path)
def fetch(role):
    repo,head,run,commit,expected=PINS[role]
    base="research/aifc_causal_immunity/48405426641/"
    info=json.loads(get(f"https://api.github.com/repos/{repo}/actions/runs/{run}"))
    return {"zip":raw(repo,head,base+"original.zip"),"json":raw(repo,head,base+"candidate-admission.json"),"receipt":raw(repo,head,base+"consumer-receipt.json"),"run":info}
def verify(role,v):
    repo,head,run,commit,expected=PINS[role]
    req(sha(v["zip"])==HASH and sha(v["json"])==RECEIPT,"PAYLOAD_DIGEST")
    with zipfile.ZipFile(BytesIO(v["zip"])) as z:
        req(z.namelist()==["candidate-admission.json"] and z.read("candidate-admission.json")==v["json"],"ZIP_BINDING")
    p=json.loads(v["receipt"]);body={k:x for k,x in p.items() if k!="sha256"}
    # Existing BEACON and NIMB seals coincide for this ASCII-only receipt.
    check(p)
    req(p["sha256"]==expected,"RECEIVING_SEAL")
    req(body=={"schema":"janus.aifc.r13.consumer.v1","role":role,"consumer_repo":repo,"consumer_run":str(run),"consumer_sha":commit,"source_repo":"Hawkar-usls/AIFC","source_export_sha":SOURCE,"source_run":48405426641,"source_artifact":16336415185,"original_zip_sha256":HASH,"receipt_sha256":RECEIPT,"decision":"CANDIDATE_RECEIVED_VERIFIED","scientific_status":"HOLD","learning_authorized":False,"authority":False,"gs_delta":0},"RECEIVING_BINDING")
    q=v["run"]
    req(q["id"]==run and q["head_sha"]==commit and q["status"]=="completed" and q["conclusion"]=="success","RUN_BINDING")
    life=lifecycle_observation({"state":"RUN_HISTORY_OBSERVED","runs":[q]})
    return {"state":"VERIFIED_CANDIDATE_REPLICA","repo":repo,"commit":head,"receipt_sha256":expected,"workflow":life,"learning_authorized":False}
def evaluate(rows):
    observations={}
    for role in PINS:
        v=rows.get(role)
        if v is None:observations[role]={"state":"UNKNOWN","reason":"UNAVAILABLE"}
        else:
            try:observations[role]=verify(role,v)
            except (ValueError,KeyError,TypeError,zipfile.BadZipFile) as e:observations[role]={"state":"QUARANTINE","reason":str(e)}
    valid=all(v["state"]=="VERIFIED_CANDIDATE_REPLICA" for v in observations.values())
    return {"replicas":observations,"decision":"CANDIDATE_CHAIN_VERIFIED" if valid else "CANDIDATE_CHAIN_HOLD","anarchy_state":"HOMEOSTASIS_CANDIDATE" if valid else ("UNREST" if any(v["state"]=="QUARANTINE" for v in observations.values()) else "UNKNOWN"),"scientific_status":"HOLD","authority":False,"learning_authorized":False,"dispatch_authorized":False,"gs_delta":0}
def main():
    rows={}
    for role in PINS:
        try:rows[role]=fetch(role)
        except (OSError,ValueError,KeyError) as e:
            print("REPLICA_READ_UNKNOWN",role,type(e).__name__,str(e)[:200],flush=True)
            rows[role]=None
    report=evaluate(rows)
    req(report["decision"]=="CANDIDATE_CHAIN_VERIFIED","LIVE_CHAIN_NOT_VERIFIED:"+json.dumps(report))
    import copy
    tests={}
    for role in PINS:
        bad=copy.deepcopy(rows);bad[role]["zip"]+=b"X"
        tests[role+"_tamper"]=evaluate(bad)["replicas"][role]["state"]=="QUARANTINE"
        bad=copy.deepcopy(rows);bad[role]=None
        tests[role+"_missing"]=evaluate(bad)["replicas"][role]["state"]=="UNKNOWN" and evaluate(bad)["decision"]=="CANDIDATE_CHAIN_HOLD"
    bad=copy.deepcopy(rows);bad["BEACON"]["receipt"]=bad["NIMB"]["receipt"]
    tests["cross_role_replay"]=evaluate(bad)["replicas"]["BEACON"]["state"]=="QUARANTINE"
    req(all(tests.values()),"NEGATIVE_CONTROL")
    out=seal({"schema":"janus.aifc.r13.distributed_quarantine.v1","run":os.environ["GITHUB_RUN_ID"],"head":os.environ["GITHUB_SHA"],"observed_at":datetime.now(timezone.utc).isoformat(),"live":report,"controls":tests,"native_enforcement":False,"external_independence":False})
    p=Path("research/aifc_causal_immunity/48405426641/quarantine")/os.environ["GITHUB_RUN_ID"]
    p.mkdir(parents=True,exist_ok=False);(p/"report.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    print("DISTRIBUTED_QUARANTINE_PASS 2/2 REPLICAS; 5/5 NEGATIVE_CONTROLS; SCIENTIFIC_HOLD")
if __name__=="__main__":main()
