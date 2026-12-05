"""Live Git CAS race on run-specific synthetic ledger. No provider credentials/calls."""
import base64, concurrent.futures, hashlib,json,os,re,threading
from urllib.request import Request,build_opener,HTTPRedirectHandler
from urllib.error import HTTPError
from pathlib import Path
REPO="Hawkar-usls/Janus-Demiurge"
HISTORY="janus/key-observation-history"
class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*a,**kw):return None
def canon(d):return json.dumps(d,sort_keys=True,separators=(",",":")).encode()
def main():
    rid=os.environ["GITHUB_RUN_ID"]
    assert rid.isdecimal() and os.environ["GITHUB_REPOSITORY"]==REPO and os.environ["GITHUB_REF"]=="refs/heads/feature/key-r27-decision-intelligence" and os.environ["GITHUB_RUN_ATTEMPT"]=="1"
    root="https://api.github.com/repos/"+REPO+"/contents/key-history/rowan/r27-cas-"+rid+".json"
    key=os.environ["KEY_HISTORY_WRITE_TOKEN"]
    def call(method,body=None):
        url=root+("?ref="+HISTORY if method=="GET" else "")
        req=Request(url,method=method,data=None if body is None else canon(body),headers={"Authorization":"Bearer "+key,"Accept":"application/vnd.github+json","Content-Type":"application/json","X-GitHub-Api-Version":"2022-11-28"})
        try:
            with build_opener(NoRedirect()).open(req,timeout=20) as r:return r.status,json.loads(r.read(100000))
        except HTTPError as e:return e.code,{}
    def write(d,blob=None):
        b={"branch":HISTORY,"message":"KEY R2.7 synthetic CAS race "+rid,"content":base64.b64encode(canon(d)).decode()}
        if blob:b["sha"]=blob
        return call("PUT",b)
    initial={"schema":"janus.key.r27.synthetic_cas.v1","remaining":1,"winner":None,"paid_budget":0,"execution_authority":False}
    status,created=write(initial);assert status==201
    barrier=threading.Barrier(2,timeout=25)
    def contender(name):
        s,r=call("GET");assert s==200
        raw=base64.b64decode(r["content"]);old=json.loads(raw)
        blob=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
        assert blob==r["sha"] and old==initial
        barrier.wait()
        s,out=write({**old,"remaining":0,"winner":name},blob)
        return {"contender":name,"prior_blob":blob,"http":s,"commit":out.get("commit",{}).get("sha")}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(contender,["A","B"]))
    s,final=call("GET");assert s==200
    d=json.loads(base64.b64decode(final["content"]))
    winners=[r for r in rows if r["http"]==200]
    ok=len(winners)==1 and all(r["http"] in (200,409,422) for r in rows) and d["remaining"]==0 and d["winner"]==winners[0]["contender"] and len({r["prior_blob"] for r in rows})==1
    receipt={"schema":"janus.key.r27.cas_receipt.v1","run_id":rid,"initial_commit":created.get("commit",{}).get("sha"),"contenders":rows,"final":d,"final_blob":final["sha"],"pass":ok,"provider_calls":0,"production_ledger_changed":False}
    Path("key-r27-cas.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("KEY_R27_CAS "+json.dumps(receipt))
    if not ok:raise SystemExit(2)
if __name__=="__main__":main()
