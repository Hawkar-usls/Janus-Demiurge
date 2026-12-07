"""KEY R5: fail-closed evidence preflight. Never changes GS or grants admission."""
import hashlib,json,math,re
from pathlib import Path
from urllib.request import build_opener,HTTPRedirectHandler
from urllib.error import HTTPError

ROOT="https://raw.githubusercontent.com/Hawkar-usls/janus-meta-registry/"
SOURCES={
 "law":("586dda9b1e88c4b4abaa132a05d1c8f4fd2e4407","JANUS-KEY-LAW-OF-RESOURCE-VALUE-2026-12-07.json"),
 "session":("368c4cfdefe60b2e0bf826102e00a42b55a10073","JANUS-0XARCHIVE-MCP-FIRST-SESSION-2026-12-07.json"),
 "shadow":("85a802109f81e4f27e9879fae0dc462b5864623e","JANUS-TACHYON-BEACON-SHADOW-2026-12-07.json"),
 "continuity":("d7a6faa633000f3b6130658c98eba7de7216bce2","JANUS-TACHYON-SENSORY-CONTINUITY-2026-12-07.json"),
}
class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None
def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(x):return hashlib.sha256(canonical(x)).hexdigest()
def hash_ok(x):return isinstance(x,str) and re.fullmatch("[0-9a-f]{64}",x) is not None
def number(x):return type(x) in (int,float) and math.isfinite(x) and 0<=x<=1e12
def fetch(name):
    commit,path=SOURCES[name];url=ROOT+commit+"/data/"+path
    with build_opener(NoRedirect()).open(url,timeout=15) as r:raw=r.read(524289)
    if len(raw)>524288:raise ValueError("source cap")
    return json.loads(raw),{"url":url,"sha256":hashlib.sha256(raw).hexdigest()}
def preflight(c,known_ids=()):
    reasons=[]
    def require(ok,reason):
        if not ok:reasons.append(reason)
    require(c.get("schema")=="janus.key.acquisition_candidate.v1","SCHEMA")
    cid=c.get("capability_id")
    require(isinstance(cid,str) and bool(re.fullmatch("[A-Za-z0-9_.:-]{1,120}",cid or "")),"CAPABILITY_ID")
    require(cid not in known_ids,"DUPLICATE_CAPABILITY")
    require(c.get("kind")=="learned_capability","NOT_LEARNED_CAPABILITY")
    for k in ("terms_verified","owner_consent_or_not_required","source_disconnected","checkpoint_restored","independent_exam_declared","native_weights_changed","regression_exam_complete"):
        require(c.get(k) is True,k.upper())
    require(c.get("paid_commitment") is False,"PAID_OR_UNKNOWN")
    require(c.get("external_calls_during_exam")==0 and type(c.get("external_calls_during_exam")) is int,"EXTERNAL_ASSISTANCE")
    for k in ("precommit_sha256","train_manifest_sha256","exam_manifest_sha256","baseline_weights_sha256","candidate_weights_sha256","restored_weights_sha256","exam_receipt_sha256","regression_receipt_sha256"):
        require(hash_ok(c.get(k)),k.upper())
    require(c.get("baseline_weights_sha256")!=c.get("candidate_weights_sha256"),"UNCHANGED_WEIGHTS")
    require(c.get("candidate_weights_sha256")==c.get("restored_weights_sha256"),"CHECKPOINT_MISMATCH")
    # Distinct hashes are necessary, not sufficient proof of disjoint datasets.
    require(c.get("train_manifest_sha256")!=c.get("exam_manifest_sha256") and c.get("overlap_count")==0 and type(c.get("overlap_count")) is int,"DATA_OVERLAP_OR_UNKNOWN")
    require(isinstance(c.get("exam_n"),int) and type(c.get("exam_n")) is int and 30<=c.get("exam_n",0)<=1000000,"INSUFFICIENT_EXAM")
    vals=[c.get(k) for k in ("baseline","candidate","restored","minimum_gain","max_retention_loss","regression_max_loss","regression_tolerance")]
    gain=None
    if all(number(v) for v in vals) and c.get("direction") in ("higher","lower"):
        b,a,r,m,t,g,gt=vals;sign=1 if c["direction"]=="higher" else -1
        gain=sign*(a-b)
        require(m>0 and gain>=m,"NO_REQUIRED_GAIN")
        require(sign*(r-b)>=m and sign*(a-r)<=t,"RETENTION_FAILED")
        require(g<=gt,"REGRESSION")
    else:reasons.append("INVALID_METRICS")
    costs=c.get("costs")
    valid=isinstance(costs,dict) and set(costs)=={"api_credits","runner_seconds","elapsed_seconds","paid_usd"} and all(number(v) for v in costs.values())
    require(valid,"COST_UNKNOWN")
    if valid:require(costs["paid_usd"]==0,"NONZERO_PAID_COST")
    return {"status":"HOLD" if reasons else "REVIEW_ELIGIBLE_NOT_ADMITTED","reasons":reasons,"raw_metric_gain":gain,"raw_costs":costs if valid else None,"eta":None,"gs_delta":None,"promotion":False,"independent_verification":"REQUIRED","note":"Preflight validates declarations and arithmetic, not signatures, chronology, split contents or reviewer independence."}

def classify(d):
    session=d["session"];shadow=d["shadow"];continuity=d["continuity"]
    assert d["law"]["id"]=="KEY-LAW-OF-RESOURCE-VALUE"
    assert session["status"]=="AUTHENTICATED_MCP_SESSION_PASS_PERSISTENCE_PENDING"
    assert shadow["status"]=="MEASURED_SHADOW_HOLD"
    assert continuity["status"]=="RESUME_PASS_ADMISSION_HOLD"
    metrics=[{"target":target,"horizon":row["h"],"n":row["n"],"delta_mae":row["baseline"]-row["model"]} for target in ("quote_volume","trade_count") for row in shadow["beacon"][target]]
    return {"provider":"0xArchive","integration":{"status":"INFRASTRUCTURE_ONLY","catalog_tools":session["first_page_tools"],"market_tool_calls":session["market_tool_calls"],"bonus_confirmed":session["bonus_confirmed"]},"historical_prediction":{"status":"HOLD","source":"Binance spot historical, not MCP","positive":sum(x["delta_mae"]>0 for x in metrics),"negative":sum(x["delta_mae"]<0 for x in metrics),"metrics":metrics,"limitations":shadow["limitations"]},"continuity":{"status":"ENGINEERING_EVIDENCE_ONLY","checkpoint_equivalence":continuity["checkpoint_equivalence"],"native_neural_training":continuity["limitations"]["native_neural_training"]},"new_capabilities_admitted":0,"gs_changed":False,"eta":None,"cost_normalization":"NOT_CALIBRATED"}
def main():
    docs={};receipts={}
    for name in SOURCES:docs[name],receipts[name]=fetch(name)
    report={"schema":"janus.key.alchemy.audit.v1","mode":"PINNED_REGISTRY_REPLAY","sources":receipts,"audit":classify(docs),"status":"EVIDENCE_REPLAY_PASS_ADMISSION_HOLD","live_calls_to_provider":0,"native_training_performed":False}
    Path("key-alchemy-audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report["audit"],allow_nan=False))
if __name__=="__main__":main()
