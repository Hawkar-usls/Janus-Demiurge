"""Evidence-bound multi-resource routing. Plans only; no secrets or provider execution."""
import json,hashlib,unittest,sys
from pathlib import Path
from tools.key_r25_resource_memory import check_memory
from tools.key_r29_resource_autonomy import sha
P=Path("protocol/KEY_R32_RESOURCE_FEDERATION.json")
def load(s):
    raw=(Path(s["root"])/s["path"]).read_bytes()
    if hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=s["blob"]:raise ValueError("source_blob")
    return json.loads(raw)
def catalog():
    p=json.loads(P.read_text());assert p["paid_budget"]==0
    d={k:load(v) for k,v in p["sources"].items()}
    obs=load(p["observation"]);h=obs.pop("receipt_sha256");assert sha(obs)==h
    g=load(p["manifest"])
    check_memory(Path("."),Path("history"))
    assert d["hf"]["actual"]["auth_pass"] and d["hf"]["actual"]["uploads"]==0
    assert d["ia"]["actual"]["auth_pass"] and d["ia"]["actual"]["uploads"]==0
    assert d["arxiv"]["actual"]["metadata"]==5 and d["arxiv"]["actual"]["retry"]["new_metadata"]==0
    assert d["oxarchive"]["actual"]["data_pass"] and d["market"]["rows"]==336
    r=d["market"];h=r.pop("receipt_sha256");assert sha(r)==h
    assert r["metrics"]["selected_before_test"]=="zero" and not r["metrics"]["beats_zero_test"]
    rows={a["id"]:{"capabilities":a["capabilities"],"state":"HOLD","blocker":a["blocker"]} for a in g["providers"]}
    assert len(rows)==14 and all(a["execution"]=="HOLD" for a in g["providers"])
    for m in obs["meter_observations"]:
        rows[m["provider"]].update(state="METER_OBSERVED",remaining=m["remaining"])
    rows["nvidia"].update(state="EXAM_EVIDENCE_ONLY",blocker="ROWAN_NVIDIA_ZERO__NO_EXECUTION")
    rows["firecrawl"].update(state="BOUNDED_EXISTING_ROUTE",blocker="R29_EXISTING_GATE_ONLY")
    rows.update({
      "huggingface":{"capabilities":["private_model_storage","dataset_storage"],"state":"AUTH_ONLY","blocker":"roundtrip_and_scope_unverified"},
      "internet_archive":{"capabilities":["public_archive"],"state":"AUTH_ONLY","blocker":"public_license_and_roundtrip_unverified"},
      "arxiv":{"capabilities":["scientific_search"],"state":"DATA_PASS","blocker":"draft_intake_no_live_schedule"},
      "oxarchive":{"capabilities":["market_timeseries"],"state":"HISTORICAL_DATA_PASS","blocker":"fresh_quota_and_no_paid_fallback_required"},
      "github":{"capabilities":["code_execution","versioned_evidence","evaluation"],"state":"EXISTING_CI","blocker":"existing_repository_permissions_and_budget"},
    })
    return rows
ROUTES={
 "scientific_research":["arxiv","github","tavily","firecrawl","exa"],
 "market_research":["oxarchive","github","arxiv"],
 "speech":["github","huggingface","cloudflare","nvidia","cohere"],
 "training":["github","huggingface","modal","nvidia"],
 "semantic_search":["github","nvidia","cohere","cloudflare","exa"],
 "public_preservation":["github","internet_archive"],
 "private_checkpoint":["huggingface","github"],
 "reasoning":["github","nvidia","openrouter","gemini","cloudflare","cohere","sambanova","vercel","inference"],
 "game_research":["steam","github"],
 "tool_research":["agentik","github"]}
def plan(task,rows,visibility="private"):
    if task not in ROUTES or visibility not in ("private","public_reviewed"):return {"task":task,"status":"HOLD","routes":[],"execution_authority":False}
    ids=ROUTES[task]
    if visibility!="public_reviewed":ids=[x for x in ids if x!="internet_archive"]
    # Route description is not authority to transmit data, invoke inference or write a repository.
    return {"task":task,"status":"CANDIDATE_PLAN","routes":[{"id":i,**rows[i]} for i in ids],"execution_authority":False,"paid_budget":0}
class Tests(unittest.TestCase):
    def test_no_unknown(self):self.assertEqual(plan("unknown",{})["status"],"HOLD")
    def test_private(self):self.assertEqual([x["id"] for x in plan("public_preservation",{"github":{}})["routes"]],["github"])
    def test_public(self):self.assertEqual(len(plan("public_preservation",{"github":{},"internet_archive":{}},"public_reviewed")["routes"]),2)
    def test_no_execution(self):self.assertFalse(plan("market_research",dict.fromkeys(ROUTES["market_research"],{}))["execution_authority"])
    def test_no_market_for_speech(self):self.assertNotIn("oxarchive",ROUTES["speech"])
    def test_all(self):self.assertEqual(len(set().union(*map(set,ROUTES.values()))),19)
if __name__=="__main__":
    if sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]])
    else:
        rows=catalog()
        out={"schema":"janus.key.r32.routing.exam.v1","resources":rows,"count":len(rows),"plans":[plan(t,rows,"public_reviewed" if t=="public_preservation" else "private") for t in ROUTES],"paid_operations":0,"provider_calls":0,"execution_authority":False,"gs_delta":None}
        out["receipt_sha256"]=sha(out)
        Path("key-r32-report.json").write_text(json.dumps(out,indent=2)+"\n")
        print("KEY_R32_REPORT "+json.dumps(out))
