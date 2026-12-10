"""Live whole-organism inventory and bounded crossover exam, no new authority."""
import base64,hashlib,json,math,tempfile
from pathlib import Path
from tools.beacon_external_receiver import check,seal
from tools.conductor_resource_routing_r36b4 import blob,need
from tools.conductor_resource_economy_r36b6 import timed,prewarm,disk_read
from tools.conductor_resource_learning_r36b5 import summary
from tools.conductor_organism_observation import gh_read
PIN="26787209bf1a717c9e4ccd1d086b1f65364d55bd"
POLICY_BLOB="2af825ebed9ad4a74d38a9530c9cc2fec445a2d3"
def get_json(read,repo,path,ref,expected=None):
    d=read(f"repos/{repo}/contents/{path}?ref={ref}")
    need(isinstance(d,dict) and d.get("encoding")=="base64","SOURCE")
    raw=base64.b64decode("".join(d["content"].split()),validate=True)
    need(len(raw)<=262144 and blob(raw)==d.get("sha") and (expected is None or expected==d["sha"]),"BLOB")
    return json.loads(raw),hashlib.sha256(raw).hexdigest()
def inventory(obs,read=gh_read):
    out={"schema":"janus.key.r36b7.organ_inventory.v1","status":"HOLD","manifest_commit":obs.get("manifest_sha"),"observed_at":obs.get("observed_at"),"canonical":[],"historical":[],"new_public_candidates":[],"authority_delta":0,"production":False}
    try:
        m,h=get_json(read,"Hawkar-usls/Janus","organism/JANUS_ORGANISM_v1.json",obs["manifest_sha"])
        need(h==obs["manifest_sha256"] and set(m["members"])==set(obs["organs"]),"MANIFEST_BIND")
        p,_=get_json(read,"Hawkar-usls/Janus-Demiurge","protocol/KEY_RESOURCE_IMMUNITY_R35.json",PIN,POLICY_BLOB)
        hist=p["historical_ids"];need(isinstance(hist,list) and len(hist)==len(set(hist)) and all(isinstance(i,str) for i in hist),"CATALOG")
        current=[]
        for k,v in sorted(m["members"].items()):
            a=obs["organs"][k];private=v.get("class")=="PRIVATE_GATED"
            current.append({"id":"member:"+k,"repository":None if private else v.get("repo"),"role":v.get("role"),"class":v.get("class"),"declared_authority":v.get("authority"),"emits":v.get("emits",[]),"consumes":v.get("consumes",[]),"workflow_observation":a["observation"]["state"],"runs":[{z:r.get(z) for z in ("id","name","status","conclusion","head_sha","updated_at")} for r in a["observation"].get("runs",[])[:10]],"runtime_liveness":"UNKNOWN","execution_authority":False})
        public=obs["enrollment"];seen={r["repository"].lower():r for r in public["entries"]}
        old=[{"id":i,"state":"PUBLIC_REPOSITORY_OBSERVED" if i.startswith("repo:") and i[5:].lower() in seen else "HISTORICAL_UNATTESTED","execution_authority":False} for i in sorted(hist)]
        new=[r["repository"] for r in public["entries"] if r["organ_key"] is None and "repo:"+r["repository"].lower() not in hist]
        out.update(status="LIVE_CANONICAL_AND_PINNED_HISTORICAL_RECONCILED",canonical=current,historical=old,new_public_candidates=sorted(new),canonical_count=len(current),historical_count=len(old),public_repositories_observed=public["public_repositories_observed"],public_inventory_complete=public["inventory_complete"],observed_canonical=sum(x["workflow_observation"]=="RUN_HISTORY_OBSERVED" for x in current),coverage_complete=False,historical_catalog_commit=PIN,historical_catalog_blob=POLICY_BLOB)
    except (ValueError,KeyError,TypeError,OSError,AttributeError):out["status"]="HOLD_INVENTORY_UNAVAILABLE"
    return seal(out)
def sieve_summary():
    a=bytearray(b"\x01")*4097;a[:2]=b"\x00\x00"
    for p in range(2,65):
        if a[p]:a[p*p:4097:p]=b"\x00"*(((4096-p*p)//p)+1)
    primes=[i for i,v in enumerate(a) if v]
    return summary({"prime_count":len(primes),"prime_sum":sum(primes),"prime_sha256":hashlib.sha256(",".join(map(str,primes)).encode()).hexdigest()})
def crossover(obs,prior,read=gh_read):
    check(prior)
    out={"schema":"janus.key.r36b7.crossover.v1","status":"HOLD","training_rows":0,"production":False,"authority_delta":0,"provider_calls":0,"paid_budget":0,"gs_delta":0}
    try:
        need(prior["status"]=="MEASURED_THREE_ROUTE_ADVISORY","PRIOR")
        e=next(x for x in obs["resource_routing_r36b4"]["events"] if x["delivery"]=="VERIFIED_HISTORICAL_ACK")
        need(e["event_id"]==prior["resource_id"],"RESOURCE")
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"cal.json"
            _,setup=timed(lambda:prewarm(p,read,e))
            a,c=timed(sieve_summary);b,w=timed(lambda:disk_read(p,e));need(a==b,"PARITY")
            from statistics import median
            cs=[timed(sieve_summary)[1]["wall_ns"] for _ in range(12)]
            ws=[timed(lambda:disk_read(p,e))[1]["wall_ns"] for _ in range(12)]
            c=int(median(cs));w=int(median(ws));s=setup["wall_ns"]
            threshold=math.ceil(s/(c-w)) if c>w else None
            n=min(8192,max(32,2*threshold)) if threshold else 512
            plan=seal({"resource_id":e["event_id"],"compute_ns":c,"warm_ns":w,"setup_ns":s,"estimated_break_even":threshold,"demand":n,"predicted":"prewarm" if s+n*w<n*c else "compute","authority":False})
            print("KEY_R36B7_FROZEN",json.dumps(plan,sort_keys=True),flush=True)
            def compute():
                for _ in range(n):need(sieve_summary()==a,"COMPUTE_PARITY")
            def cached():
                q=Path(t)/"eval.json";prewarm(q,read,e)
                for _ in range(n):need(disk_read(q,e)==a,"CACHE_PARITY")
            _,ct=timed(compute);_,wt=timed(cached)
            best="compute" if ct["wall_ns"]<=wt["wall_ns"] else "prewarm"
            out.update(status="MEASURED_BOUNDED_CROSSOVER",resource_id=e["event_id"],plan=plan,cost={"compute":ct,"prewarm":wt},observed_best=best,correct=best==plan["predicted"],outputs_match=True,distinct_new_resource_tasks=0,limits=["Same resource as R3.6B.6, faster independent sieve baseline","Fetch each request not measured at high demand to bound GitHub traffic","Controlled repeated demand, no independent utility label or autonomous dispatch"])
    except (ValueError,KeyError,TypeError,OSError,StopIteration,AttributeError):out["status"]="HOLD_CROSSOVER_INVALID"
    return seal(out)
def main():
    import sys
    obs=json.loads(Path(sys.argv[1]).read_bytes());prior=json.loads(Path(sys.argv[2]).read_bytes())
    i=inventory(obs);c=crossover(obs,prior)
    for n,v in (("KEY_R36B7_ORGANS",i),("KEY_R36B7_CROSSOVER",c)):
        Path("runtime",n+".json").write_text(json.dumps(v,sort_keys=True,indent=2)+"\n")
    print("KEY_R36B7_ORGANS",json.dumps(i,sort_keys=True),flush=True)
    print("KEY_R36B7_CROSSOVER",json.dumps(c,sort_keys=True),flush=True)
if __name__=="__main__":main()
