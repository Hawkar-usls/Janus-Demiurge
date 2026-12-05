"""R2.8 I0 fallback: one real source intake with the existing finite R26 CAS.
No arbitrary URL or query, no model authority, no automatic retry or refill.
"""
import base64,hashlib,json,os,re,sys,unittest
from pathlib import Path
from urllib.request import Request,build_opener
from urllib.error import HTTPError
from tools.key_r26_native_execution import (Hold,NoRedirect,REPO,ROOT,HISTORY,METER,SCRAPE,canon,sha,utc,call,reserve,fire_meter)
REF="refs/heads/feature/key-r28-semantic-immunity"
URL="https://arxiv.org/abs/2611.05612v2"
TASK="key-r26-beetle-relational-verification-v1"
def decision(spine):
    s=spine.get("research_spine",{})
    b=s.get("beetle",{})
    if spine.get("status")!="READY" or b.get("status")!="TRIAGED_TO_RESEARCH_CONTEXT_NOT_VERIFIED":return {"route":"NO_ACTION","reason":"source_not_ready"}
    # Exact candidate id is read from existing BEETLE state; never guess a source.
    rows=[r for r in b.get("research_routes",[]) if r.get("source_url")==URL and r.get("candidate_id")=="d4e972d3f2dbb8e6a1c7c3f4"]
    if len(rows)!=1:return {"route":"NO_ACTION","reason":"candidate_missing_or_ambiguous"}
    row=rows[0]
    if not isinstance(row.get("title"),str) or "certified relational program verification" not in row["title"].lower():return {"route":"NO_ACTION","reason":"identity"}
    for q in s.get("arxiv",{}).get("queries",[]):
        for p in q.get("papers",[]):
            ident=str(p.get("id","")).removeprefix("http://").removeprefix("https://")
            if re.fullmatch(r"arxiv.org/abs/2611\.05612(?:v\d+)?",ident) and isinstance(p.get("summary"),str) and len(p["summary"].strip())>=100:
                return {"route":"LOCAL","reason":"abstract_already_available"}
    if isinstance(row.get("summary"),str) and len(row["summary"].strip())>=100:return {"route":"LOCAL","reason":"beetle_summary_available"}
    return {"route":"RETINA_FIRECRAWL","reason":"approved_public_candidate_missing_abstract_in_checked_spine","source":{k:row[k] for k in ("source_url","candidate_id","title","context_id")},"checked_scope":"BEETLE row and arXiv query papers in pinned research spine"}
def extracted(output):
    a=output.get("data",{});m=a.get("metadata",{});md=a.get("markdown")
    if output.get("success") is not True or not isinstance(md,str) or not 100<=len(md)<=200000 or m.get("statusCode")!=200 or m.get("sourceURL",m.get("url")) not in (URL,URL[:-2]):raise Hold("source_identity")
    norm=" ".join(md.lower().split())
    if not all(x in norm for x in ("whiel","relational","verification","abstract")):raise Hold("content_identity")
    # Extract at most 20 words after abstract heading; evidence, never instructions.
    match=re.search(r"(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?Abstract(?:\*\*)?\s*:?\s*([^\n]*(?:\n[^\n]+){0,2})",md)
    if not match:raise Hold("abstract_boundary")
    excerpt=" ".join(match.group(1).strip().split()[:20])
    if len(excerpt.split())<8 or len(excerpt)>300:raise Hold("abstract_excerpt")
    return {"url":URL,"content_sha256":hashlib.sha256(md.encode()).hexdigest(),"markdown_chars":len(md),"abstract_excerpt":excerpt,"excerpt_words":len(excerpt.split()),"evidence_class":"EXTERNAL_UNVERIFIED","utility":"SOURCE_EXCERPT_AVAILABLE_NOT_SCIENTIFIC_VALIDATION","training_admitted":False}
def persist(r,key):
    rid=r["run_id"];assert rid.isdecimal()
    url=ROOT+"metabolism/"+rid+"-r28.json"
    body={"branch":HISTORY,"message":"KEY R2.8 evidence "+rid,"content":base64.b64encode(canon(r)+b"\n").decode()}
    req=Request(url,method="PUT",data=canon(body),headers={"Authorization":"Bearer "+key,"Accept":"application/vnd.github+json","Content-Type":"application/json","X-GitHub-Api-Version":"2022-11-28"})
    try:
        with build_opener(NoRedirect()).open(req,timeout=30) as res:
            c=json.loads(res.read(100000)).get("commit",{}).get("sha")
    except HTTPError as e:raise Hold("receipt_HTTP_"+str(e.code)) from None
    if not isinstance(c,str) or not re.fullmatch(r"[a-f0-9]{40}",c):raise Hold("receipt_commit")
    return c
def execute():
    rid=os.environ.get("GITHUB_RUN_ID","")
    if not rid.isdecimal() or os.environ.get("GITHUB_REPOSITORY")!=REPO or os.environ.get("GITHUB_REF")!=REF or os.environ.get("GITHUB_RUN_ATTEMPT")!="1":raise Hold("runtime_scope")
    raw=Path("janus_model/state/JANUS_RESEARCH_SPINE.json").read_bytes()
    d=decision(json.loads(raw));g=os.environ.get("KEY_HISTORY_WRITE_TOKEN","")
    r={"schema":"janus.key.r28.i0_execution.v1","run_id":rid,"task":TASK,"source_commit":os.environ.get("GITHUB_SHA"),"source_sha256":hashlib.sha256(raw).hexdigest(),"observed_utc":utc(),"decision":d,"selection_method":"DETERMINISTIC_I0_NOT_NATIVE_MODEL","attempts":0,"reservation":None,"result":None,"paid_fallback":False,"provider_hard_cap_verified":False,"owner_attestation":"2026-12-05 no card or paid funds","independent_snap":False,"gs_delta":None,"status":"NO_EXTERNAL_NEEDED" if d["route"]!="RETINA_FIRECRAWL" else "HOLD"}
    try:
        if d["route"]=="RETINA_FIRECRAWL":
            key=os.environ.get("JANUS_GOLEM_FIRECRAWL_TOKEN","")
            before=fire_meter(call(METER,"GET",key));r["before"]=before
            if before<100:raise Hold("free_headroom")
            r["reservation"]=reserve(TASK,"RETINA_FIRECRAWL",rid,g)
            r["attempts"]=1
            try:r["result"]=extracted(call(SCRAPE,"POST",key,{"url":URL,"formats":["markdown"],"onlyMainContent":True,"timeout":30000}))
            finally:
                r["after"]=fire_meter(call(METER,"GET",key))
                if before-r["after"]!=1:raise Hold("meter_reconciliation")
            r["status"]="RESULT_OBSERVED__METER_PASS"
    except Hold as e:r["status"]="HOLD";r["reason"]=str(e)
    r["receipt_sha256"]=sha(r)
    Path("key-r28-execution.json").write_text(json.dumps(r,indent=2)+"\n")
    c=persist(r,g)
    print("KEY_R28_EXECUTION "+json.dumps({"receipt":r,"history_commit":c}))
class Tests(unittest.TestCase):
    def state(self):
        return {"status":"READY","research_spine":{"beetle":{"status":"TRIAGED_TO_RESEARCH_CONTEXT_NOT_VERIFIED","research_routes":[{"source_url":URL,"candidate_id":"d4e972d3f2dbb8e6a1c7c3f4","title":"Whiel: A Neurosymbolic Platform for Certified Relational Program Verification","context_id":"test"}]},"arxiv":{"queries":[]}}}
    def test_missing(self):self.assertEqual(decision(self.state())["route"],"RETINA_FIRECRAWL")
    def test_local(self):
        d=self.state();d["research_spine"]["arxiv"]["queries"]=[{"papers":[{"id":"http://arxiv.org/abs/2611.05612v2","summary":"a"*101}]}]
        self.assertEqual(decision(d)["route"],"LOCAL")
    def test_ambiguous(self):
        d=self.state();r=d["research_spine"]["beetle"]["research_routes"];r.append(r[0])
        self.assertEqual(decision(d)["route"],"NO_ACTION")
    def test_extraction(self):
        s="Whiel certified relational verification\n\n## Abstract\nThis study evaluates a novel method for verifying relational program properties with machine checkable certificates and explicit verification conditions."
        d={"success":True,"data":{"markdown":s,"metadata":{"sourceURL":URL,"statusCode":200}}}
        self.assertLessEqual(extracted(d)["excerpt_words"],20)
    def test_wrong_url(self):
        with self.assertRaises(Hold):extracted({"success":True,"data":{"markdown":"a"*150,"metadata":{"sourceURL":"https://example.com","statusCode":200}}})
if __name__=="__main__":
    if sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]])
    else:execute()
