"""KEY R3.6B.4: read-only resource outcome intake for existing CONDUCTOR.
Do not treat delivery/replay as new useful work or unknown as a negative label.
No provider calls, dispatch, training, or authority changes.
"""
import base64,hashlib,json,re
from tools.beacon_external_receiver import check,seal
ROOT="Hawkar-usls/Janus-Demiurge"
TARGET="Hawkar-usls/Demi_Head"
OLD="5e8ea42d27bb67ccb5bb04a8aee9669c687d417d"
NEW="18642cc710f48e13910222618cf412807091a24e"
ACK="5b8533fb7ee3d0f9a695c16a48960d16df40233d"
SOURCES=(
    (ROOT,OLD,"key-r36b-exam/result.json","74955ed0d0c493941369acb11a191d5569340200"),
    (ROOT,OLD,"key-r36b-exam/claim.json","8915f50be68743d576490cefa76e57a6237e9626"),
    (TARGET,ACK,"resource-inbox/key-r36b/48614679017/receiver-ack.json","0c01ef3b5f3ac4f5fa3f0af6a8b41ffe58a289c9"),
    (ROOT,NEW,"key-r36b3/result.json","0a3e3c9008cfbecba7ef3cf562720e2922b63ea8"),
    (ROOT,NEW,"key-r36b3/claim.json","aacdb8798973bb4451a3abb39056185da1be5343"),
)
RUNS=((ROOT,48614679017),(TARGET,48616131491),(TARGET,48616234649),(ROOT,48619327866),(ROOT,48619521481))
def need(ok,msg):
    if not ok:raise ValueError(msg)
def blob(raw):
    return hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
def source(read,spec):
    repo,commit,path,expected=spec
    r=read(f"repos/{repo}/contents/{path}?ref={commit}")
    need(isinstance(r,dict) and r.get("encoding")=="base64" and r.get("sha")==expected,"SOURCE_UNKNOWN")
    content=r.get("content")
    need(isinstance(content,str) and len(content)<=90000,"SOURCE_BOUND")
    raw=base64.b64decode("".join(content.split()),validate=True)
    need(len(raw)<=65536 and blob(raw)==expected,"SOURCE_BLOB")
    v=json.loads(raw);check(v)
    need(v.get("production") is False and type(v.get("paid_budget")) is int and v["paid_budget"]==0,"AUTHORITY")
    return v
def run(read,repo,rid):
    v=read(f"repos/{repo}/actions/runs/{rid}")
    need(isinstance(v,dict) and v.get("id")==rid and v.get("status")=="completed" and v.get("conclusion")=="success" and v.get("run_attempt")==1,"RUN_UNKNOWN")
    return {"repository":repo,"run_id":rid,"created_at":v.get("created_at"),"updated_at":v.get("updated_at")}
def observe(manifest,enrollment,read):
    rows=[]
    for key,v in sorted(manifest["members"].items()):
        repo=v.get("repo")
        rows.append({"organ":key,"repository":None if v.get("class")=="PRIVATE_GATED" else repo,"route_state":"HOLD_NO_LIVE_RECEIVER_ADMISSION","execution_authority":False})
    report={"schema":"janus.key.r36b4.routing_observation.v1","routes":rows,"public_repositories_observed":enrollment.get("public_repositories_observed"),"events":[],"verified_runs":[],"unique_resource_tasks":0,"delivered_tasks":0,"usefulness_labels":0,"training_rows":0,"tachyon_status":"HOLD_INSUFFICIENT_CAUSAL_OUTCOMES","tachyon_min_train_samples":50,"forecast":None,"dispatch_count":0,"provider_calls":0,"paid_budget":0,"production":False,"authority_delta":0,"gs_delta":0}
    try:
        r,c,a,n,k=[source(read,s) for s in SOURCES]
        runs=[run(read,*s) for s in RUNS]
        need(r["schema"]=="janus.key.r36b.result.v1" and c["schema"]=="janus.key.r36b.claim.v1" and a["schema"]=="janus.graf.key.r36b2.receiver_ack.v1","OLD_SCHEMA")
        need(r["run"]==c["run"]=="48614679017" and r["claim_sha256"]==c["sha256"] and a["source_run"]==r["run"] and a["source_commit"]==OLD and a["source_result_sha256"]==r["sha256"] and a["target_repository"]==TARGET and a["result"]==r["payload"],"DELIVERY_BINDING")
        need(n["schema"]=="janus.key.r36b3.result.v1" and k["schema"]=="janus.key.r36b3.claim.v1" and n["producer_run"]==k["run"]=="48619327866" and n["claim_sha256"]==k["sha256"] and n["slot"]==k["slot"],"NEW_BINDING")
        need(all(type(x.get("provider_calls")) is int and x["provider_calls"]==0 for x in (r,a,n)),"PROVIDER")
        report.update(verified_runs=runs,unique_resource_tasks=2,delivered_tasks=1,events=[
            {"event_id":r["sha256"],"producer_run":r["run"],"reservation":c["sha256"],"delivery":"VERIFIED_HISTORICAL_ACK","receiver":TARGET,"ack":a["sha256"],"usefulness":None,"training_admitted":False},
            {"event_id":n["sha256"],"producer_run":n["producer_run"],"reservation":k["sha256"],"delivery":"UNKNOWN_NO_ACK","receiver":None,"ack":None,"usefulness":None,"training_admitted":False}],status="VERIFIED_HISTORICAL_RESOURCE_FEEDBACK")
    except (ValueError,KeyError,TypeError,OSError,AttributeError):
        report["status"]="HOLD_SOURCE_UNKNOWN_OR_INVALID"
    return seal(report)
