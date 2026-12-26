"""Bounded KEY / BEETLE arXiv intake. Reuse Research Spine and native triage.
Metadata candidates only; no gradient signal, provider credentials or paid fallback."""
import hashlib,json,re,sys,unittest,os
from datetime import datetime,timezone
from pathlib import Path
from janus_model.extensions import research_spine as spine
from tools import beetle_runtime_consumer as beetle
from tools.key_r29_resource_autonomy import sha
QUERY='cat:cs.LG AND (all:"continual learning" OR all:"catastrophic forgetting")'
MAX=5
def normalize(p):
    m=re.fullmatch(r"https?://arxiv\.org/abs/(\d{4}\.\d{4,5})v([1-9]\d*)",p.get("id",""))
    if not m:raise ValueError("arxiv_id")
    title=" ".join(p.get("title","").split())
    summary=p.get("summary","")
    if not title or not summary or len(title)>1000 or len(summary)>1200:raise ValueError("metadata")
    for k in ("published","updated"):
        d=datetime.fromisoformat(p[k].replace("Z","+00:00"))
        if d.tzinfo is None:raise ValueError("date")
    if not isinstance(p.get("categories"),list) or "cs.LG" not in p["categories"]:raise ValueError("category")
    ident=m[1]+"v"+m[2]
    return {"id":ident,"base_id":m[1],"version":int(m[2]),"url":"https://arxiv.org/abs/"+ident,
      "title":title,"authors":p["authors"],"published":p["published"],"updated":p["updated"],"categories":p["categories"],
      "summary_prefix_sha256":hashlib.sha256(summary.encode()).hexdigest(),"summary_prefix_chars":len(summary),
      "source_status":"PREPRINT_METADATA_UNVERIFIED","training_admitted":False,"license_verified":False}
def collect(result,seen):
    if result.get("query")!=QUERY or result.get("source")!=spine.ARXIV_ENDPOINT:raise ValueError("query_binding")
    if result.get("status")!="PASS":return [],[],result.get("status","HOLD")
    ps=result.get("papers")
    if not isinstance(ps,list) or len(ps)>MAX or result.get("paper_count")!=len(ps) or result.get("paper_set_sha256")!=spine.sha256_bytes(spine.canonical_bytes(ps)):raise ValueError("set_integrity")
    fresh=[];duplicates=[];known=dict(seen)
    for p in ps:
        r=normalize(p);i=r["base_id"];v=r["version"]
        if known.get(i,0)>=v:duplicates.append(r["id"]);continue
        known[i]=v;fresh.append(r)
    # Keep highest version in this batch, retaining lower version as duplicate.
    latest={}
    for r in fresh:
        i=r["base_id"]
        if i in latest:duplicates.append(latest[i]["id"])
        latest[i]=r
    return list(latest.values()),duplicates,"PASS" if ps else "EMPTY"
def triage(rows):
    batch=sha(rows)[:20]
    packet={"schema":"janus.beetle.repo_memory_batch.v1","target_repository":beetle.REPOSITORY,"batch_id":batch,"claim_ceiling":beetle.CLAIM_CEILING,"items":[
      {"schema":"janus.beetle.repo_memory_item.v1","target_repository":beetle.REPOSITORY,"epistemic_status":"DISCOVERY_INBOX__UNVERIFIED__NO_PROOF_AUTHORITY","url":r["url"],"title":r["title"],"candidate_id":r["id"],"context_id":"KEY_ARXIV_CONTINUAL_LEARNING","direction_id":"cognition_memory_reverse","score":84} for r in rows]}
    entry={"batch_id":batch,"sequence":1,"sha256":beetle.digest(beetle.canonical_bytes(packet))}
    return beetle.triage(packet,entry,beetle.digest(Path(beetle.__file__).read_bytes()))
def history(path):
    seen={}
    for f in sorted(path.glob("*.json")):
        d=json.loads(f.read_text());h=d.pop("receipt_sha256")
        if sha(d)!=h or d.get("schema")!="janus.key.arxiv.cycle.v1":raise ValueError("history_integrity")
        for r in d["new_metadata"]:seen[r["base_id"]]=max(seen.get(r["base_id"],0),r["version"])
    return seen
def execute(hist,out):
    assert os.environ.get("GITHUB_REPOSITORY")==beetle.REPOSITORY
    assert os.environ.get("GITHUB_RUN_ATTEMPT")=="1"
    seen=history(hist)
    result=spine.query_arxiv(QUERY,max_results=MAX,timeout=30)
    fresh,duplicates,status=collect(result,seen)
    b=triage(fresh)
    report={"schema":"janus.key.arxiv.cycle.v1","run_id":os.environ["GITHUB_RUN_ID"],"utc":datetime.now(timezone.utc).isoformat(),"source_commit":os.environ["GITHUB_SHA"],
      "query":QUERY,"source":spine.ARXIV_ENDPOINT,"status":status,"prior_unique_ids":len(seen),"observed_count":len(result.get("papers",[])),
      "paper_set_sha256":result.get("paper_set_sha256"),"new_metadata":fresh,"duplicates":duplicates,"beetle_triage":b,
      "autodidact_candidates":[{"id":r["id"],"source":r["url"],"status":"REVIEW_REQUIRED","training_admitted":False,"required":["license_review","method_review","independent_evidence","heldout_exam"]} for r in fresh],
      "arxiv_queries":1,"paid_provider_calls":0,"paid_operations":0,"pdf_downloads":0,"native_autodidact_called":False,"weights_changed":False,"gs_delta":None}
    report["receipt_sha256"]=sha(report)
    out.write_text(json.dumps(report,ensure_ascii=True,indent=2)+"\n")
    print("KEY_ARXIV_REPORT "+json.dumps(report,ensure_ascii=True),flush=True)
class Tests(unittest.TestCase):
    def paper(self,v=1):
        return {"id":"http://arxiv.org/abs/2612.01234v"+str(v),"title":"Example continual learning","authors":["Example"],"published":"2026-12-01T00:00:00Z","updated":"2026-12-02T00:00:00Z","categories":["cs.LG"],"summary":"Example abstract."}
    def result(self,ps):
        return {"query":QUERY,"source":spine.ARXIV_ENDPOINT,"status":"PASS","papers":ps,"paper_count":len(ps),"paper_set_sha256":spine.sha256_bytes(spine.canonical_bytes(ps))}
    def test_version(self):
        rows,dup,s=collect(self.result([self.paper(),self.paper(2),self.paper(2)]),{})
        self.assertEqual([r["version"] for r in rows],[2]);self.assertEqual(len(dup),2)
    def test_history(self):self.assertEqual(collect(self.result([self.paper()]),{"2612.01234":1})[0],[])
    def test_bad_hash(self):
        r=self.result([self.paper()]);r["paper_set_sha256"]="bad"
        with self.assertRaises(ValueError):collect(r,{})
    def test_bad_url(self):
        p=self.paper();p["id"]="https://example.com/abs/2612.01234v1"
        with self.assertRaises(ValueError):normalize(p)
    def test_beetle(self):
        r=triage([normalize(self.paper())]);self.assertEqual(r["items_triaged"],1);self.assertFalse(r["capabilities"]["is_direct_gradient_signal"])
    def test_hold(self):
        self.assertEqual(collect({"query":QUERY,"source":spine.ARXIV_ENDPOINT,"status":"UNAVAILABLE"},{}),([],[],"UNAVAILABLE"))
if __name__=="__main__":
    if sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]])
    else:execute(Path(sys.argv[2]),Path(sys.argv[3]))
