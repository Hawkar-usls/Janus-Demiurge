"""Bounded, user-reviewed one-session Copilot research admission and settlement.
Provider billing remains external evidence. No global grant or production route.
"""
import hashlib,json,os,time,datetime,sys,re,sqlite3
from pathlib import Path
from decimal import Decimal
ROOT=Path("credit-metabolism")
KEY_PIN="26787209bf1a717c9e4ccd1d086b1f65364d55bd"
ROWAN_PIN="078844f55ab093ed26708e9fb4713d2fd0492d87"
OBSERVED="2026-12-10T18:44:55Z"
TTL=3600
RESERVE=30
FLOOR=1000
PROTECTED=150
PROMPTS={
"p1":"ROWAN pipeline completed mutants?",
"p2":"ROWAN pipeline pilot status?",
"p3":"ROWAN pipeline coordination status?",
"p4":"ROWAN latest completed source run?",
"r1":"ROWAN BBC1 quantile 5 mutation?",
"r2":"ROWAN BBC1 quantile 15 mutation?",
"r3":"ROWAN BBC1 quantile 30 mutation?",
"r4":"ROWAN BBC1 quantile 45 mutation?",
"o1":"COUSTEAU ARGO cohort size 2022?",
"o2":"COUSTEAU ARGO cohort size 2023?",
"o3":"COUSTEAU ARGO cohort size 2024?",
"o4":"COUSTEAU ARGO salinity selected model?"}
PROMPT=("You are a teacher of robust semantic recall for a small byte-token neural model. "
"Rewrite each question once in concise English, keep uppercase terms and digits verbatim, preserve the requested field. "
"Do not infer, supply, or guess answers. No external tools, code, links, commentary or extra fields. "
"Return a JSON object only, with twelve original IDs as keys and question strings ending in ? as values, no more than 80 ASCII characters each. "
"Training questions: "+json.dumps(PROMPTS,sort_keys=True,separators=(",",":")))
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def write(p,x):p.write_bytes(canonical(x)+b"\n")
def timestamp(s):return int(datetime.datetime.fromisoformat(s.replace("Z","+00:00")).timestamp())
def pinned(root,pin):
    import subprocess
    assert subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()==pin
def modules():
    pinned(Path("key-original"),KEY_PIN);pinned(Path("rowan-original"),ROWAN_PIN)
    sys.path.insert(0,str(Path("key-original").resolve()))
    sys.path.insert(0,str(Path("rowan-original/tools").resolve()))
    from tools.key_resource_immunity import request_plan
    from tools.beacon_external_receiver import seal,check
    from scavenger_r21_atlas import QuotaLedger,Hold
    return request_plan,seal,check,QuotaLedger,Hold
def plan():
    ROOT.mkdir(exist_ok=False)
    req,seal,check,Ledger,Hold=modules()
    now=int(time.time());observed=timestamp(OBSERVED);expiry=observed+TTL
    assert observed<=now<expiry, "REVIEWED_BALANCE_STALE"
    assert os.environ["GITHUB_REPOSITORY"]=="Hawkar-usls/Janus-Demiurge" and os.environ["GITHUB_RUN_ATTEMPT"]=="1"
    # Public receipt exposes a conservative reviewed floor, not personal billing rows.
    evidence=seal({"schema":"janus.key.reviewed_copilot_quota.v1","observed_at":OBSERVED,"source":"authorized Yaksa read-only GitHub Billing API","reviewed_available_floor_credits":FLOOR,"net_overage_observed_zero":True,"extra_spend_policy":"ZERO","budget_settings_live_read":False,"account_owner_reviewed_historical_zero_overage":True,"provider_signature":False})
    ledger=Ledger(ROOT/"rowan.sqlite")
    ledger.observe("copilot-included-credit",FLOOR,observed,expiry,timestamp("2027-01-01T00:00:00Z"),evidence["sha256"],reviewed=True)
    p=req("module:KEY","code","r36b20-copilot-teacher")
    assert check(p)["catalog_member"] and p["paid_budget"]==0 and not p["execution_authority"]
    request="copilot-teacher-"+os.environ["GITHUB_RUN_ID"]
    reservation=ledger.reserve(request,{"copilot-included-credit":RESERVE},now)
    assert ledger.inspect("copilot-included-credit",now)["remaining"]>=PROTECTED
    # Original ROWAN enforces duplicate and stale refusal, not a global ledger.
    for rid,when in ((request,now),("expired-probe",expiry)):
        try:ledger.reserve(rid,{"copilot-included-credit":1},when)
        except Hold:pass
        else:raise AssertionError("ROWAN_REPLAY_OR_STALE")
    envelope=seal({"schema":"janus.key.copilot_credit_metabolism.plan.v1","run":os.environ["GITHUB_RUN_ID"],"commit":os.environ["GITHUB_SHA"],"attempt":1,"key_plan":p,"quota_evidence":evidence,"reservation":reservation,"expiry":expiry,"session_cap_soft_credits":15,"reserved_credits":RESERVE,"protected_floor_credits":PROTECTED,"teacher_prompt":PROMPT,"prompt_sha256":sha(PROMPT.encode()),"scope":"ONE_USER_REQUESTED_RESEARCH_SESSION_ON_PERSONAL_PUBLIC_REPOSITORY","provider_route":"official_copilot_cli_github_token","additional_paid_budget_usd":0,"global_runtime_authority":False,"production_authority":False,"provider_invocations":0})
    write(ROOT/"plan.json",envelope)
    print("KEY_ROWAN_RESERVATION",json.dumps({"plan_sha":envelope["sha256"],"reserved":RESERVE,"session_soft_cap":15,"duplicate_and_stale_refused":True,"global_authority":False}))
def verify():
    req,seal,check,Ledger,Hold=modules()
    p0=json.loads((ROOT/"plan.json").read_bytes());p=check(p0)
    r=json.loads(Path("teacher-output/teacher.json").read_bytes())
    assert r["run"]==p["run"]==os.environ["GITHUB_RUN_ID"] and r["commit"]==p["commit"]==os.environ["GITHUB_SHA"] and r["plan_sha"]==p0["sha256"]
    assert r["prompt_sha"]==p["prompt_sha256"] and r["invocations"]==1
    # Per-item structural validation is independent of transport formatting.
    # Quarantine retains only safe bounded question text, never raw CLI logs.
    questions=r["questions"];rejected=r["rejected"]
    assert set(questions).isdisjoint(rejected) and set(questions)|set(rejected)==set(PROMPTS)
    assert r["response_canonical_sha256"]==sha(canonical(questions))
    fixture=json.loads(Path("tests/fixtures/semantic-assimilation-r36b14.json").read_bytes())
    answers={v["id"].removesuffix("-replay"):v["answer"] for v in fixture if v["kind"]=="replay"}
    historical={v["query"].strip().casefold() for v in fixture}
    # Historical questions are used solely as an exclusion set. Never train on them.
    accepted={};excluded={}
    for k,q in questions.items():
        assert isinstance(q,str) and len(q)<=80 and q.endswith("?")
        if q.strip().casefold() in historical:excluded[k]="KNOWN_DEVELOPMENT_QUERY"
        elif re.search(r"(?<!\w)"+re.escape(answers[k])+r"(?!\w)",q,re.I) and not re.search(r"(?<!\w)"+re.escape(answers[k])+r"(?!\w)",PROMPTS[k],re.I):excluded[k]="POSSIBLE_ANSWER_LEAK"
        else:accepted[k]={"question":q,"source_prompt_sha256":sha(PROMPTS[k].encode()),"review":"SEMANTIC_EQUIVALENCE_REQUIRED"}
    admitted=bool(accepted) and not r["tool_activity"] and r["exit_code"]==0
    report=seal({"schema":"janus.key.durable_teacher_memory.v1","plan_sha":p0["sha256"],"run":p["run"],"teacher":r,"candidate_items":accepted,"excluded":excluded,"status":"CACHED_TEACHER_CANDIDATE" if admitted else "HOLD_TEACHER_INTEGRITY","semantic_equivalence_verified":False,"native_assimilation_measured":False,"billed_credit_delta":None,"billing_settled":False,"reserve_released":False,"ipc":None,"external_output_authority":False,"production_authority":False,"gs_delta":0})
    write(ROOT/"receipt.json",report)
    print("DURABLE_TEACHER_MEMORY",json.dumps({"sha":report["sha256"],"status":report["status"],"nano_aiu":r["session_total_nano_aiu"],"structure_questions":len(questions),"novel_candidates":len(accepted),"rejected":rejected,"excluded":excluded,"billing_settled":False,"ipc":None}))
if __name__=="__main__":{"plan":plan,"verify":verify}[sys.argv[1]]()
