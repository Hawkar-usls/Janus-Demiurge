"""Bounded EYE adapter, chained DNA, no automatic execution of discovered source."""
import hashlib,json
from pathlib import Path
from janus_model.algorithmic.metabolism import load as prior_load,run as prior_run
from janus_model.algorithmic.runtime import digest
from janus_model.algorithmic import eye_solver as eye
ROOT=Path(__file__).resolve().parents[2]
def load():
    d=json.loads((ROOT/"protocol/ALGORITHMIC_DNA_R20.json").read_text());prior=prior_load()
    if d["schema"]!="janus.algorithmic.dna.v2" or d["home"] is not False or d["paid_budget"]!=0 or digest(prior[0])!=d["parent"]:raise ValueError("DNA lineage")
    s=d["candidate"];raw=(ROOT/s["local"]).read_bytes()
    if hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=s["blob"]:raise ValueError("source pin")
    return d,prior
def validate_model(m):
    if not isinstance(m,dict) or set(m)!={"cause_classes","tests","requirements","already_acquired"}:raise ValueError("model shape")
    causes=m["cause_classes"];tests=m["tests"];r=m["requirements"]
    def name(s):return isinstance(s,str) and 0<len(s)<=32
    if not isinstance(causes,list) or not 2<=len(causes)<=6 or any(not name(s) for s in causes) or len(set(causes))!=len(causes):raise ValueError("causes")
    if not isinstance(tests,list) or len(tests)>8:raise ValueError("tests")
    if not isinstance(r,dict) or set(r)!={"required_independent_separators_per_pair","unknown_independence_conflicts","max_exact_tests","max_tied_solutions"} or type(r["required_independent_separators_per_pair"]) is not int or r["required_independent_separators_per_pair"] not in (1,2) or r["unknown_independence_conflicts"] is not True or r["max_exact_tests"]!=8 or r["max_tied_solutions"]!=8:raise ValueError("requirements")
    ids=set()
    for t in tests:
        if not isinstance(t,dict) or set(t)!={"id","cost","distinguishes","failure_domains","depends_on","available"} or not name(t["id"]) or t["id"] in ids or type(t["cost"]) is not int or not 0<=t["cost"]<=10000 or type(t["available"]) is not bool:raise ValueError("test shape")
        ids.add(t["id"])
        for field in ("failure_domains","depends_on"):
            if not isinstance(t[field],list) or len(t[field])>8 or any(not name(x) for x in t[field]):raise ValueError("metadata")
        if not isinstance(t["distinguishes"],list) or len(t["distinguishes"])>15 or any(not isinstance(p,list) or len(p)!=2 or any(not name(x) or x not in causes for x in p) or p[0]==p[1] for p in t["distinguishes"]):raise ValueError("pairs")
    ac=m["already_acquired"]
    if not isinstance(ac,list) or any(not name(x) or x not in ids for x in ac):raise ValueError("acquired")
    deps={t["id"]:t["depends_on"] for t in tests}
    def visit(k,seen):
        if k in seen or k not in deps:raise ValueError("dependency")
        for x in deps[k]:visit(x,seen|{k})
    for k in deps:visit(k,set())
    if any(x not in ac for k in ac for x in deps[k]):raise ValueError("acquired closure")
def plan(m):
    validate_model(m);causes,tests,r,ac=eye.parse(m);s=eye.search(causes,tests,r,ac)
    if not s["solutions"]:return {"status":"HOLD","reason":s["status"],"subsets_examined":s["examined"]}
    chosen=s["solutions"][0]
    return {"status":"PLAN_CANDIDATE","additional_tests":sorted(chosen-ac),"cost":eye.cost(chosen,tests,ac),"subsets_examined":s["examined"],"scope":"DECLARED_MEASUREMENT_MODEL_ONLY"}
def run(req,loaded=None):
    d,prior=load() if loaded is None else loaded
    if not isinstance(req,dict) or len(json.dumps(req,allow_nan=False).encode())>32000:raise ValueError("bound")
    k=req.get("kind")
    if k not in ("witness_plan","claim_witness_plan"):return prior_run(req,prior)
    if set(req)!=({"kind","model"} if k=="witness_plan" else {"kind","model","claim"}):raise ValueError("request shape")
    if k=="claim_witness_plan":
        a=prior_run({"kind":"claim","claim":req["claim"]},prior)["result"]["assessment"]
        result=plan(req["model"]) if a["admissible"] else {"status":"HOLD","reason":"TOPA_REJECT"}
    else:result=plan(req["model"])
    out={"schema":"janus.algorithmic.r20.execution.v1","dna_sha256":digest(d),"request_sha256":digest(req),"method":"TOPA_THEN_EYE" if k=="claim_witness_plan" else "EYE_MINIMUM_WITNESS","result":result,"world_truth":False,"home":False,"provider_calls":0}
    out["receipt_sha256"]=digest(out);return out
