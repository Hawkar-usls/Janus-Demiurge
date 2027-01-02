"""KEY universal capability federation: receipt-bound plans, no execution authority.
Reuse the original GOLEM manifest and KEY memory verifier. Never read secrets."""
import hashlib,json,sys,unittest
from pathlib import Path
from tools.key_r25_resource_memory import check_memory,digest, reserve_transition, PROVIDERS
BASE="57eedfe3b26bc07d798ddab816ced5b2921dcee5"
REGISTRY="a305a7eea7f4848a7100c53c6cc9b9d77627887f"
HISTORY="ffe53425ab27eea3150a471f3814c755b6282495"
PINS={
"hf":("JANUS-KEY-HF-READONLY-AUTH-RESULT","4bfb927e0a5e671d580f5f93d54a3d834e1da59e"),
"ia":("JANUS-KEY-IA-READONLY-AUTH-RESULT","d46459721642a42606fef2a11a4c49e5b828e397"),
"ox":("JANUS-KEY-OXARCHIVE-READONLY-EXAM-RESULT","b0fb595fa9e9f6659ab198a365dfedecf53bed7e"),
"arxiv":("JANUS-KEY-ARXIV-SCIENTIFIC-METABOLISM-R1","c90c0b6b49e3fdf5ed87036df99cb17ff339f1cc"),
"market":("JANUS-TACHYON-KEY-MARKET-TEMPORAL-R1-FREE-QUOTA-RETRY-RAW","fa280d496cf2cb26404684efdd29290d5f197e89")}
REPO="Hawkar-usls/Janus-Demiurge"
def load(path):return json.loads(path.read_text())
def blob(raw):return hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
def receipt(d):
    h=d["receipt_sha256"]
    assert digest({k:v for k,v in d.items() if k!="receipt_sha256"})==h
    return d
def entry(i,c,e,b,repo=REPO):
    return {"id":i,"capabilities":c,"evidence":e,"blocker":b,"repo":repo,"execution":"HOLD"}
def catalog(old,docs,obs):
    assert len(old["providers"])==14 and len({p["id"] for p in old["providers"]})==14
    assert "groq" in old["excluded"] and not any(p["id"] in old["excluded"] for p in old["providers"])
    assert all(p["execution"]=="HOLD" for p in old["providers"])
    rows={p["id"]:entry(p["id"],p["capabilities"],p["evidence"],p["blocker"],p["repo"]) for p in old["providers"]}
    a={k:v["actual"] for k,v in docs.items() if k!="market"}
    assert a["hf"]["auth_pass"] and a["hf"]["authenticated"]["role"]=="fineGrained"
    assert a["ia"]["auth_pass"] and a["ia"]["uploads"]==0
    assert a["ox"]["data_pass"] and a["ox"]["free_limit_match"]
    assert a["arxiv"]["retry_conclusion"]=="success" and a["arxiv"]["triaged"]==5 and a["arxiv"]["training_admitted"]==0
    m=receipt(docs["market"]);assert m["status"]=="HISTORICAL_EXAM_COMPLETE" and m["rows"]==336
    assert obs["sources"]["rowan"]["summary"]["limit"]==0 and not obs["external_execution_authority"]
    meters={r["provider"]:r for r in obs["meter_observations"]}
    for p in ("tavily","firecrawl"):
        assert meters[p]["status"]=="READ_ONLY_PASS"
        rows[p]["historical_remaining"]=meters[p]["remaining"]
    rows["nvidia"]["evidence"]="RETRIEVAL_6_OF_6_AND_PRIOR_FAILURE"
    for p in [
      entry("huggingface",["model_storage","dataset_storage"],"AUTH_PASS","storage_roundtrip_and_license_pending"),
      entry("internet_archive",["public_archive"],"AUTH_PASS","public_only_write_roundtrip_pending"),
      entry("arxiv",["scientific_discovery"],"METADATA_AND_DEDUP_PASS","global_rate_and_license_review_pending"),
      entry("oxarchive",["market_timeseries"],"HISTORICAL_336_ROWS_PASS","fresh_free_quota_and_data_rights_pending"),
      entry("github",["repository_memory","ci_evaluation"],"EXISTING_CI_AND_HISTORY","runner_budget_and_write_authority_separate"),
      entry("rowan",["budget_control"],"NVIDIA_LEDGER_ZERO","global_atomic_budget_not_verified")]:
        assert p["id"] not in rows;rows[p["id"]]=p
    rows["oxarchive"]["historical_remaining"]=m["quota"]["x-credits-remaining"]
    return rows
def plan(rows,needs,visibility,unavailable=()):
    if visibility not in ("public","private","restricted"):raise ValueError("visibility")
    if not needs or len(needs)!=len(set(needs)):raise ValueError("needs")
    routes={}
    for need in needs:
        candidates=[]
        for k,p in sorted(rows.items()):
            if need not in p["capabilities"]:continue
            reason=p["blocker"]
            if k in unavailable:reason="PROVIDER_UNAVAILABLE"
            elif visibility!="public" and k not in ("github","rowan"):reason="DATA_POLICY_HOLD"
            candidates.append({"provider":k,"historical_evidence":p["evidence"],"reason":reason,"execution":"HOLD"})
        routes[need]={"candidates":candidates,"decision":"REVIEW_CANDIDATES" if any(x["reason"] not in ("PROVIDER_UNAVAILABLE","DATA_POLICY_HOLD") for x in candidates) else "HOLD"}
    return {"routes":routes,"paid_budget_microusd":0,"execution_authority":False,"training_authority":False}
CASES={
"science":["scientific_discovery","web_search","web_extract","embedding","repository_memory"],
"model_learning":["dataset_storage","model_storage","training","ci_evaluation","budget_control"],
"temporal":["market_timeseries","scientific_discovery","tabular","repository_memory","budget_control"],
"speech":["speech","reasoning","model_storage","ci_evaluation"],
"engineering":["code","reasoning","web_search","repository_memory"],
"public_heritage":["public_archive","repository_memory"],
"games":["game_statistics","hardware_survey"]}
class Tests(unittest.TestCase):
    def setUp(self):
        self.r={"a":entry("a",["web_search"],"AUTH","quota"),"b":entry("b",["web_search"],"AUTH","quota"),"ia":entry("ia",["public_archive"],"AUTH","write")}
    def test_all(self):self.assertEqual(len(plan(self.r,["web_search"],"public")["routes"]["web_search"]["candidates"]),2)
    def test_failover(self):self.assertEqual(plan(self.r,["web_search"],"public",["a"])["routes"]["web_search"]["candidates"][0]["reason"],"PROVIDER_UNAVAILABLE")
    def test_all_down(self):self.assertEqual(plan(self.r,["web_search"],"public",["a","b"])["routes"]["web_search"]["decision"],"HOLD")
    def test_private(self):self.assertEqual(plan(self.r,["public_archive"],"private")["routes"]["public_archive"]["decision"],"HOLD")
    def test_unknown(self):self.assertEqual(plan(self.r,["unknown"],"public")["routes"]["unknown"]["decision"],"HOLD")
    def test_no_authority(self):
        p=plan(self.r,["web_search"],"public");self.assertFalse(p["execution_authority"]);self.assertEqual(p["paid_budget_microusd"],0)
    def test_no_duplicates(self):
        with self.assertRaises(ValueError):plan(self.r,["web_search","web_search"],"public")
    def test_zero_budget(self):
        s={"schema":"janus.rowan.resource.v1","paid_budget_microusd":0,"remaining":dict.fromkeys(PROVIDERS,0),"reservations":{}}
        for p in PROVIDERS:
            with self.assertRaises(ValueError):reserve_transition(s,"exam",{p:1})
def main(old,history,registry,out):
    # Read the pinned original GOLEM manifest, not a recreated catalogue.
    source=load(old/"protocol/GOLEM_RESOURCE_FEDERATION_R15.json")
    check_memory(Path("."),history)
    obs=receipt(load(history/"key-history/observations/47563231783.json"))
    assert obs["receipt_sha256"]=="1dcfa268b6bc7a25fc3143f4ad8817987443251035bc8d83e34affa0139eb41f"
    docs={}
    for k,(name,h) in PINS.items():
        raw=(registry/"data"/(name+".json")).read_bytes();assert blob(raw)==h
        docs[k]=json.loads(raw)
    rows=catalog(source,docs,obs)
    plans={k:plan(rows,v,"public") for k,v in CASES.items()}
    used={p["provider"] for v in plans.values() for r in v["routes"].values() for p in r["candidates"]}
    assert set(rows)-used=={"agentik"} # tool execution deliberately separate
    plans["tool_review"]=plan(rows,["tool_execution"],"public")
    events=[];prev=None
    for k,v in plans.items():
        e={"task":k,"previous":prev,"plan":v};e["sha256"]=digest(e);prev=e["sha256"];events.append(e)
    report={"schema":"janus.key.universal.symbiosis.v1","principle":"Use all available resource capabilities by purpose, joining knowledge, memory and computation, not one provider.",
        "original_catalog_count":14,"catalog_count":len(rows),"providers":rows,"excluded":source["excluded"],
        "plans":plans,"events":events,"journal_head":prev,"source_pins":{"golem":BASE,"history":HISTORY,"registry":REGISTRY},
        "registry_blobs":{k:v[1] for k,v in PINS.items()},"historical_observation":obs["observed_utc"],
        "paid_operations":0,"provider_calls":0,"execution_authority":False,"production_changed":False,"native_training":False,
        "scope":"Offline planning on historical source-bound evidence. No current provider health, quota or billing guarantee; no live failover, dispatch or automatic training."}
    report["receipt_sha256"]=digest(report);out.write_text(json.dumps(report,indent=2)+"\n")
    print("KEY_UNIVERSAL "+json.dumps({k:v for k,v in report.items() if k not in ("providers","plans","events")}),flush=True)
if __name__=="__main__":
    if sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]])
    else:main(*(Path(v) for v in sys.argv[2:]))
