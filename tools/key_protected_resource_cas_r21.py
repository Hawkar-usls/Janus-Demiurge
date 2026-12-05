"""Real Git contents CAS race on isolated synthetic resource ledger. No provider spend."""
import base64,concurrent.futures,hashlib,json,os,re,sys,urllib.request,urllib.error
from tools.key_r25_resource_memory import reserve_transition,PROVIDERS,digest
from tools.key_universal_resource_symbiosis import blob
from tools.key_r29_resource_autonomy import NoRedirect
BRANCH="feature/key-protected-resource-cas-r21"
REPO="Hawkar-usls/Janus-Demiurge"
def main():
    assert os.environ["GITHUB_REPOSITORY"]==REPO and os.environ["GITHUB_REF"]=="refs/heads/"+BRANCH and os.environ["GITHUB_RUN_ATTEMPT"]=="1"
    run=os.environ["GITHUB_RUN_ID"];assert re.fullmatch(r"[0-9]+",run)
    path="research/key-cas-exams/"+run+".json"
    url="https://api.github.com/repos/"+REPO+"/contents/"+path
    key=os.environ["GH_TOKEN"]
    def request(method,body=None):
        headers={"Authorization":"Bearer "+key,"Accept":"application/vnd.github+json","Content-Type":"application/json","User-Agent":"JANUS-KEY-CAS-EXAM","X-GitHub-Api-Version":"2022-11-28"}
        req=urllib.request.Request(url+("?ref="+BRANCH if method=="GET" else ""),method=method,headers=headers,data=None if body is None else json.dumps(body).encode())
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect()).open(req,timeout=20) as r:return r.status,json.loads(r.read(100000))
        except urllib.error.HTTPError as e:return e.code,{}
    def read():
        status,d=request("GET");assert status==200
        raw=base64.b64decode(d["content"]);assert blob(raw)==d["sha"]
        return json.loads(raw),d["sha"]
    def put(d,old=None):
        body={"message":"KEY isolated CAS exam "+run,"branch":BRANCH,"content":base64.b64encode((json.dumps(d,sort_keys=True)+"\n").encode()).decode()}
        if old:body["sha"]=old
        return request("PUT",body)[0]
    state={"schema":"janus.rowan.resource.v1","paid_budget_microusd":0,"remaining":{p:1 if p in ("tavily","firecrawl") else 0 for p in PROVIDERS},"reservations":{}}
    assert request("GET")[0]==404 and put(state)==201
    a,h=read();assert a==state
    plans={k:reserve_transition(a,k,{"tavily":1,"firecrawl":1}) for k in ("contender_a","contender_b")}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures={k:pool.submit(put,v,h) for k,v in plans.items()}
        result={k:f.result() for k,f in futures.items()}
    assert sorted(result.values()) in ([200,409],[200,422]),result
    final,new=read();winner=next(k for k,v in result.items() if v==200)
    assert final==plans[winner] and h!=new and final["remaining"]==dict.fromkeys(PROVIDERS,0)
    for task in ("contender_a","contender_b","third"):
        try:reserve_transition(final,task,{"tavily":1})
        except ValueError:pass
        else:raise AssertionError("double allocation")
    # Test stale revision with same candidate regardless of winner; no retry.
    stale=put(plans[winner],h);assert stale in (409,422)
    assert read()==(final,new)
    report={"schema":"janus.key.r21.cas.exam.v1","run":run,"ledger_path":path,"branch":BRANCH,"http":result,"stale_http":stale,"winner":winner,"before_blob":h,"after_blob":new,"final":final,"actual_git_cas":True,"synthetic_quota":True,"provider_calls":0,"paid_operations":0,"production_ledger_changed":False,"execution_authority":False,"scope":"Two simultaneous GitHub PUT requests to one isolated ledger; original four-provider transition reused; no actual provider reservation or global CAS integration."}
    report["receipt_sha256"]=digest(report)
    print("KEY_CAS_R21 "+json.dumps(report),flush=True)
if __name__=="__main__":main()
