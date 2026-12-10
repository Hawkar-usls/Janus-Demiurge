"""KEY R3.4: central, public-card-only GOLEM/AURA request admission.
Reuse the pinned original anonymous provider adapter; no caller credentials or
arbitrary prompts, no retry, no paid fallback. Manual main workflow only.
"""
import argparse, hashlib, json, os, re, sys
from datetime import datetime, timezone
from pathlib import Path
from tools.key_cat_log_daily import Hold, sha, write_once
from tools.key_external_ai_egress import request, require_scope
PIN="4fc527a2edc76f67e032eae856096b23f923dc00"
BLOBS={"golem_ai_horde_anonymous.py":"b8cbc1e15bb1c56b974762234262e08edbd1ae61","genesis_beetle_model_consumption.py":"feb2c49e05c4c951b55ad4fc27591b2961fa63a9"}
CARDS={
 "uncertainty":"What single observation would most reduce uncertainty?",
 "counterexample":"What would a reasonable person who disagrees examine first?",
 "lineage":"Where is the first point where lineage becomes uncertain?",
 "assumption":"Which assumption would change the reading most if it were false?"}
def envelope(card):
    if card not in CARDS:raise Hold("KEY_PUBLIC_CARD_DENIED")
    payload={"card_id":card,"question":CARDS[card],"scope":"FROZEN_PUBLIC_AURA_CARD"}
    return request("AURA","external-research","aura-public-"+card,payload)
def adapter():
    p=Path("inputs/genesis/tools").resolve()
    for name,h in BLOBS.items():
        raw=(p/name).read_bytes()
        if hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=h:raise Hold("KEY_ADAPTER_BLOB")
    sys.path.insert(0,str(p))
    import golem_ai_horde_anonymous as original
    if not set(CARDS.values())<=original.PUBLIC_AURA_QUESTIONS:raise Hold("KEY_ADAPTER_CARD_DRIFT")
    return original.query_public
def execute(card,*,env,token,transport,reserve=write_once,day=None):
    require_scope(env)
    if env.get("GITHUB_EVENT_NAME")!="workflow_dispatch" or not token:raise Hold("KEY_EXPLICIT_DISPATCH_ONLY")
    q=envelope(card);day=day or datetime.now(timezone.utc).date().isoformat()
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}",day):raise Hold("KEY_DAY")
    rid=env["GITHUB_RUN_ID"]
    claim={**q,"schema":"janus.key.public_card.claim.v1","provider":"ai_horde_anonymous","utc_day":day,"run_id":rid,"adapter_commit":PIN,"max_generation_posts":1,"max_status_polls":6,"max_cancellations":1}
    # One immutable shared daily slot across all AURA cards. Failed/ambiguous write
    # consumes no further provider attempt. No refunds or second routes.
    name="external-ai-horde-day-"+day
    commit=reserve("reservations",name,claim,token)
    if not isinstance(commit,str) or not re.fullmatch(r"[a-f0-9]{40}",commit):raise Hold("KEY_CLAIM_UNVERIFIED")
    report={"schema":"janus.key.public_card.result.v1","request":q,"claim_commit":commit,"adapter_commit":PIN,"run_id":rid,"provider":"ai_horde_anonymous","paid_budget":0,"authority_delta":0,"training_admitted":False,"attempts":1,"status":"UNKNOWN","network_model_response_observed":False}
    try:
        out=transport(CARDS[card],execute=True)
        if not isinstance(out,dict) or out.get("paid_fallback") is not False or out.get("private_context_exported") is not False or out.get("auto_training_allowed") is not False or out.get("attempts")!=1 or type(out.get("polls")) is not int or not 0<=out["polls"]<=6:raise Hold("KEY_PROVIDER_RECEIPT")
        answer=out.get("response")
        ok=out.get("status")=="REAL_ANONYMOUS_RESPONSE__UNVERIFIED" and out.get("source")=="ACTUAL_ANONYMOUS_HTTP" and out.get("network_model_response_observed") is True and isinstance(answer,str) and 0<len(answer)<=650 and hashlib.sha256(answer.encode()).hexdigest()==out.get("response_sha256")
        report.update(status="EXTERNAL_CANDIDATE__UNVERIFIED" if ok else "UNKNOWN_NO_VERIFIED_RESPONSE",network_model_response_observed=bool(ok),provider_status=str(out.get("status","UNKNOWN"))[:80],polls=out["polls"],answer_sha256=out.get("response_sha256") if ok else None)
        # Raw text belongs to candidate artifact only; no public ledger text or automatic execution.
        if ok:report["candidate_text"]=answer
    except Exception as exc:
        report["failure_class"]=type(exc).__name__
    durable={k:v for k,v in report.items() if k!="candidate_text"}
    durable["receipt_sha256"]=sha(durable)
    saved=reserve("metabolism","external-ai-horde-"+rid,durable,token)
    if not isinstance(saved,str) or not re.fullmatch(r"[a-f0-9]{40}",saved):raise Hold("KEY_OUTCOME_UNVERIFIED")
    report["durable_receipt_commit"]=saved
    return report
def main():
    p=argparse.ArgumentParser();p.add_argument("--card",choices=sorted(CARDS),default="uncertainty");p.add_argument("--execute",action="store_true");p.add_argument("--out",type=Path,default=Path("key-public-card.json"));a=p.parse_args()
    if a.execute:
        require_scope(os.environ)
        if os.environ.get("GITHUB_EVENT_NAME")!="workflow_dispatch":raise Hold("KEY_EXPLICIT_DISPATCH_ONLY")
        out=execute(a.card,env=os.environ,token=os.environ.get("KEY_HISTORY_WRITE_TOKEN",""),transport=adapter())
    else:out={"status":"PLAN_ONLY_NO_NETWORK","request":envelope(a.card),"authority_delta":0,"paid_budget":0}
    a.out.write_text(json.dumps(out,ensure_ascii=False,sort_keys=True)+"\n")
    print("KEY_PUBLIC_CARD",json.dumps({k:v for k,v in out.items() if k!="candidate_text"},sort_keys=True))
if __name__=="__main__":main()
