"""R2.1 durable fair queue and static extraction. Single-writer workflow, blob CAS."""
import base64,hashlib,json,os,re,unittest
from pathlib import Path
from urllib.request import Request,build_opener
from urllib.parse import quote
from urllib.error import HTTPError
from tools.key_cat_log_daily import NoRedirect,sha,write_once,BRANCH,REPO
from tools.algorithmic_r21_scan import scan
from janus_model.algorithmic.deep_ir import extract,smoke,execute,VERSION
URL="https://api.github.com/repos/"+REPO+"/contents/key-history/metabolism/algorithmic-r21-state.json"
def request(url,token=None,method="GET",body=None,limit=4000000):
    headers={"User-Agent":"JANUS-R21","Accept":"application/vnd.github+json"}
    if token:headers["Authorization"]="Bearer "+token
    if body is not None:headers["Content-Type"]="application/json"
    with build_opener(NoRedirect()).open(Request(url,headers=headers,method=method,data=None if body is None else json.dumps(body).encode()),timeout=25) as r:raw=r.read(limit+1)
    if len(raw)>limit:raise ValueError("bound")
    return raw
def previous(token):
    try:r=json.loads(request(URL+"?ref="+quote(BRANCH,safe=""),token))
    except HTTPError as e:
        if e.code==404:return None,{"schema":"janus.r21.queue.v1","generation":0,"entries":[],"parent":None}
        raise
    raw=base64.b64decode(r["content"]);got=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
    if got!=r["sha"]:raise ValueError("state blob")
    d=json.loads(raw);h=d.pop("state_sha256")
    if sha(d)!=h:raise ValueError("state hash")
    d["state_sha256"]=h;return got,d
def merge(old,rows):
    out=[dict(x) for x in old["entries"]];ids={x["blob"] for x in out}
    for x in rows:
        if x["blob"] not in ids:
            ids.add(x["blob"]);out.append({**x,"status":"PENDING"})
    if len(out)>4000:raise ValueError("queue capacity HOLD")
    return out
def read_source(x):
    if not re.fullmatch(r"Hawkar-usls/[A-Za-z0-9_.-]+",x["repo"]) or not re.fullmatch("[a-f0-9]{40}|[a-f0-9]{64}",x["tree"]) or not re.fullmatch("[a-f0-9]{40}|[a-f0-9]{64}",x["blob"]) or any(p in ("",".","..") for p in x["path"].split("/")):raise ValueError("pin")
    raw=request("https://raw.githubusercontent.com/"+x["repo"]+"/"+x["tree"]+"/"+quote(x["path"],safe="/"),limit=180000)
    fn=hashlib.sha256 if len(x["blob"])==64 else hashlib.sha1
    if fn(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=x["blob"]:raise ValueError("source blob")
    return raw
def review(x):
    if not x["path"].endswith(".py"):return {"status":"HOLD_LANGUAGE","candidates":[]}
    try:
        raw=read_source(x);c=extract(raw)
        for z in c:z["smoke"]=smoke(z["ir"])
        return {"status":"STATIC_CANDIDATE" if c else "HOLD_UNSUPPORTED_AST","candidates":c,"source_sha256":hashlib.sha256(raw).hexdigest()}
    except (OSError,ValueError,SyntaxError,UnicodeError) as e:return {"status":"HOLD_READ_OR_PARSE","reason":type(e).__name__,"candidates":[]}
def main():
    token=os.environ["KEY_HISTORY_WRITE_TOKEN"];rid=os.environ["GITHUB_RUN_ID"]
    if os.environ.get("GITHUB_REPOSITORY")!=REPO or os.environ.get("GITHUB_REF")!="refs/heads/main" or os.environ.get("GITHUB_RUN_ATTEMPT")!="1" or not rid.isdecimal():raise ValueError("scope")
    oldsha,old=previous(token);d=scan();entries=merge(old,d["review_queue"])
    batch=[]
    pending=[v for v in entries if v["status"]=="PENDING"]
    revisit=[v for v in entries if v["status"]=="HOLD_UNSUPPORTED_AST" and v.get("extractor")!=VERSION]
    chosen=pending[:8]+revisit[:4]
    if len(chosen)<12:chosen+=(pending[8:]+revisit[4:])[:12-len(chosen)]
    for x in chosen:
        z=review(x);x.update({"status":z["status"],"review_run":rid,"extractor":VERSION});batch.append({"source":dict(x),**z})
    seen=set(old.get("known_ir",[]));new=[]
    for r in batch:
        for c in r["candidates"]:
            h=c["ir_sha256"];c["duplicate_ir"]=h in seen
            if h not in seen:seen.add(h);new.append(h)
    state={"schema":"janus.r21.queue.v1","generation":old["generation"]+1,"parent":old.get("state_sha256"),"entries":entries,"known_ir":sorted(seen)}
    state["state_sha256"]=sha(state)
    receipt={"schema":"janus.r21.extraction.receipt.v1","run_id":rid,"source_commit":os.environ["GITHUB_SHA"],"parent":old.get("state_sha256"),"state_sha256":state["state_sha256"],"observed_repos":d["observed"],"queue_total":len(entries),"pending":sum(x["status"]=="PENDING" for x in entries),"processed":len(batch),"extractor":VERSION,"reconsidered":sum(x in revisit for x in chosen),"new_ir":len(new),"batch":batch,"home":False,"auto_admission":False,"provider_calls":0,"paid_budget":0}
    receipt["receipt_sha256"]=sha(receipt);print("RECEIPT_COMMIT",write_once("metabolism","algorithmic-r22-extract-"+rid,receipt,token))
    body={"message":"R2.1 queue generation "+str(state["generation"]),"branch":BRANCH,"content":base64.b64encode((json.dumps(state,sort_keys=True,separators=(",",":"))+"\n").encode()).decode()}
    if oldsha:body["sha"]=oldsha
    r=json.loads(request(URL,token,"PUT",body));print("STATE_COMMIT",r["commit"]["sha"]);print("RESULT",json.dumps({k:v for k,v in receipt.items() if k!="batch"}))
class Tests(unittest.TestCase):
    def test_extract(self):
        r=extract(b"def f(x,y):\n return x*y+2\ndef bad(x):\n return open(x)\n")
        self.assertEqual(len(r),1);self.assertEqual(execute(r[0]["ir"],[3,4]),14)
    def test_no_exec(self):self.assertEqual(extract(b"import os\ndef f(x):\n return os.system(x)\n"),[])
    def test_merge(self):
        old={"entries":[{"blob":"a","status":"HOLD_LANGUAGE"}]};r=merge(old,[{"blob":"a"},{"blob":"b"}]);self.assertEqual([x["status"] for x in r],["HOLD_LANGUAGE","PENDING"])
    def test_duplicate(self):self.assertEqual(len(merge({"entries":[]},[{"blob":"b"},{"blob":"b"}])),1)
    def test_loop(self):
        z=extract(b"def f(n):\n s=0\n for i in range(n):\n  if i%2==0:\n   s+=i\n return s\n")[0]["ir"]
        for n in range(65):self.assertEqual(execute(z,[n]),sum(i for i in range(n) if i%2==0))
        with self.assertRaises(ValueError):execute(z,[65])
    def test_dependencies_hold(self):self.assertEqual(extract(b"def f(x):\n return helper(x)\n"),[])
    def test_bound(self):
        with self.assertRaises(ValueError):execute(extract(b"def f(x):\n return x\n")[0]["ir"],[10001])
if __name__=="__main__":
    import sys
    if len(sys.argv)>1 and sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]])
    else:main()
