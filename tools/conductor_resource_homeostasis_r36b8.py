"""Read-side resource homeostasis for the original CONDUCTOR.
Current observations never inherit execution authority from historical receipts.
"""
import json,re,os
from pathlib import Path
from tools.beacon_external_receiver import seal,check
from tools.conductor_resource_adaptive_r36b7 import get_json,PIN,POLICY_BLOB
from tools.conductor_organism_observation import gh_read
ROOT="Hawkar-usls/Janus-Demiurge"
METABOLIC_PIN="9f9001a239852536d20a3e121484bc3aa4f8ee7d"
METABOLIC_BLOB="c37a82636d95b7e4153f5cc017be5199777322d4"
METABOLIC_PATH="demiurge/conductor/state/KEY_METABOLIC_FEEDBACK_R36B9.json"
LIMIT=9_000_000_000
def cache_gate(read,repo):
    if not isinstance(repo,str) or not re.fullmatch(r"Hawkar-usls/[A-Za-z0-9_.-]+",repo):
        return {"state":"UNKNOWN","used_bytes":None,"headroom_bytes":None,"write_authorized":False}
    x=read(f"repos/{repo}/actions/cache/usage")
    v=x.get("active_caches_size_in_bytes") if isinstance(x,dict) else None
    if type(v) is not int or v<0:return {"state":"UNKNOWN","used_bytes":None,"headroom_bytes":None,"write_authorized":False}
    return {"state":"HOLD_CAPACITY" if v>=LIMIT else "OBSERVED_HEADROOM_NOT_RESERVED","used_bytes":v,"headroom_bytes":max(0,LIMIT-v),"limit_bytes":LIMIT,"write_authorized":False}
def newest_by_workflow(runs):
    # A skipped/new active run does not overwrite the last completed result.
    groups={}
    for r in runs:
        if not isinstance(r,dict) or not isinstance(r.get("name"),str):continue
        if r.get("status")!="completed" or r.get("conclusion") not in ("success","failure","timed_out","cancelled","action_required"):continue
        k=r["name"]
        if k not in groups:groups[k]=r
    return groups
def observe(inventory,cross,read=gh_read,policy=None):
    check(inventory);check(cross)
    out={"schema":"janus.key.r36b8.organic_homeostasis.v1","status":"HOLD","authority_delta":0,"production":False,"dispatch_count":0,"provider_calls":0,"paid_budget":0,"gs_delta":0,"training_rows":0}
    if inventory.get("status")!="LIVE_CANONICAL_AND_PINNED_HISTORICAL_RECONCILED":return seal(out)
    # Current checked-out R3.5 inventory is reconciled with the inherited snapshot;
    # a disappearing ID is never silently deleted.
    if policy is None:
        try:policy=json.loads(Path("protocol/KEY_RESOURCE_IMMUNITY_R35.json").read_bytes())
        except (OSError,ValueError):policy={}
    ids={x["id"] for x in inventory["historical"]}
    live=policy.get("historical_ids")
    valid=isinstance(live,list) and all(isinstance(x,str) and x for x in live) and len(live)==len(set(live))
    union=ids|set(live) if valid else ids
    rows=[]
    for x in inventory["canonical"]:
        repo=x["repository"];last=newest_by_workflow(x["runs"])
        failures=[{"workflow":k,"run_id":v["id"],"conclusion":v["conclusion"]} for k,v in last.items() if v["conclusion"]!="success"]
        # Observe cache usage for the two relevant resource/storage nodes only;
        # all other cache capacities are unknown, not zero.
        gate=cache_gate(read,repo) if repo in (ROOT,"Hawkar-usls/janus-lapis") else {"state":"NOT_MEASURED","used_bytes":None,"write_authorized":False}
        rows.append({"id":x["id"],"repository":repo,"role":x["role"],"workflow_observation":x["workflow_observation"],"latest_completed_workflow_failures":failures,"cache":gate,"runtime_liveness":"UNKNOWN","execution_authority":False})
    inherited={"status":"HOLD_HISTORICAL_RECEIPT_UNKNOWN"}
    try:
        a,h=get_json(read,ROOT,METABOLIC_PATH,METABOLIC_PIN,METABOLIC_BLOB);check(a)
        if a["schema"]!="janus.key.metabolic_homeostasis.r36b8" or a["run_id"]!="48586545475" or a["production_authority"] is not False or a["external_model_calls"]!=0 or a["new_optimizer_updates"]!=0:raise ValueError("METABOLIC_SCOPE")
        inherited={"status":"HISTORICAL_OBSERVATION_ONLY","source_sha256":h,"receipt":a["sha256"],"controls_passed":a["controls_passed"],"rowan_local_units_used":a["rowan_local_units_used"],"copilot_balance":None,"i0_intelligence_per_credit":None,"i0_net_cache_savings":None,"new_optimizer_updates":0}
    except (KeyError,TypeError,ValueError,OSError,AttributeError):pass
    out.update(status="ORGANIC_RESOURCE_OBSERVATION",manifest_commit=inventory["manifest_commit"],inventory_sha256=inventory["sha256"],historical_catalog_status="CURRENT_CHECKOUT_RECONCILED" if valid else "PIN_ONLY_CURRENT_UNKNOWN",historical_union=sorted(union),new_historical_ids=sorted(union-ids),missing_from_current_catalog=sorted(ids-set(live)) if valid else None,canonical_count=len(rows),organs=rows,cache_over_capacity=sum(x["cache"]["state"]=="HOLD_CAPACITY" for x in rows),inherited_metabolic=inherited,local_crossover={"status":cross["status"],"observed_best":cross.get("observed_best"),"resource_id":cross.get("resource_id"),"training_rows":0},tachyon_status="HOLD_NO_INDEPENDENT_LABELS",limits=["Read-only workflow and quota observation, not runtime health or admission","No cache eviction, writing, paid budget, or live routing","Current cache quota queried only for Demiurge and LAPIS; other organs not measured","Historical I0/ROWAN receipt is not current authority or current balance"])
    return seal(out)
def main():
    import sys
    i,c=[json.loads(Path(p).read_bytes()) for p in sys.argv[1:3]]
    a=observe(i,c);Path(sys.argv[3]).write_text(json.dumps(a,sort_keys=True,indent=2)+"\n")
    print("KEY_R36B8_ORGANIC",json.dumps(a,sort_keys=True),flush=True)
if __name__=="__main__":main()
