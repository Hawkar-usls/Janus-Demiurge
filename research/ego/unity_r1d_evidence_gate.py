"""Read-only R1D admission audit; same-owner runner is not independent custody."""
import argparse, hashlib, io, json, math, random, re, subprocess, sys, zipfile
from pathlib import Path

REPO="Hawkar-usls/Janus-Demiurge"
RUN=48171293791
TARGET="1b66b4ea08c078fabd3da50f0036017f0e0c9d6f"
PREDECESSOR="4b02d189a068c4f0c082523db5ae1a679dbadb58"
EGO_BLOBS={"critic.py":"940d3cbae91a11a7d59a01aa8113df81740c8e90","incorruptible.py":"4cf792753725b385a72b90cde0f283ce96bc5b7f"}
ROLES=("question","answer")
ARMS=("frozen","isolated","joint")
def require(ok,why):
    if not ok:raise ValueError(why)
def sha(x):return hashlib.sha256(x).hexdigest()
def blob(x):return hashlib.sha1(b"blob "+str(len(x)).encode()+b"\0"+x).hexdigest()
def decode(x):
    def pairs(items):
        d={}
        for k,v in items:
            require(k not in d,"duplicate JSON key")
            d[k]=v
        return d
    return json.loads(x,object_pairs_hook=pairs,parse_constant=lambda x:(_ for _ in ()).throw(ValueError("nonfinite JSON")))
def write(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
def api(path):return subprocess.check_output(["gh","api",path],stderr=subprocess.PIPE,timeout=120)
def parse(q,attrs):
    if not isinstance(q,str) or q.count("?")!=1 or not q.strip().endswith("?"):return None
    z=re.sub(r"[^a-z0-9 ]","",q.casefold()).strip()
    subject=r"(?:the hidden item|the item|the hidden object|the object|it|the hidden candidate|the candidate)"
    hits=[]
    for a in attrs:
        v,tail=a.split(" ",1)
        prefix=("is "+subject+" " if v=="is" else "does "+subject+" "+("have" if v=="has" else {"uses":"use","conducts":"conduct","needs":"need"}.get(v,v))+" ")
        if re.fullmatch(prefix+re.escape(tail),z):hits.append(a)
    return hits[0] if len(hits)==1 else None
def ledger_audit(events):
    previous=None
    for e in events:
        d=dict(e);h=d.pop("sha256")
        require(d["previous"]==previous and sha(json.dumps(d,sort_keys=True,allow_nan=False).encode())==h,"ledger chain broken")
        previous=h
    return previous
def score_arm(v,fixtures,f):
    require(len(v["pairs"])==64 and len(v["dialogues"])==16,"incomplete test")
    correct=repeat=uninformative=exact=0
    for p,case in zip(v["pairs"],fixtures):
        require(p["seed"]==case["seed"] and len(p["branches"])==2,"pair binding")
        table=case["table"];root=case["root"];attrs=list(next(iter(table.values())))
        flags=[]
        for row,a in zip(p["branches"],(False,True)):
            require(row["answer"] is a,"branch order")
            rem=case["branches"][str(a).lower()]["remaining"]
            attr=parse(row["raw"],attrs)
            ok=attr==case["branches"][str(a).lower()]["unique_best"]
            require(attr==row["property"] and row["correct"] is ok,"incorrect claimed pair score")
            repeat+=int(attr==root);uninformative+=int(attr is None or f.gain(table,rem,attr)==0);flags.append(ok)
        require(p["both_correct"] is all(flags),"pair aggregate mismatch")
        correct+=all(flags)
    for d,case in zip(v["dialogues"],fixtures[:16]):
        table=case["table"];root=case["root"];attrs=list(next(iter(table.values())))
        secret=random.Random(case["seed"]).choice(list(table));rem=list(table);asked=set()
        require(d["seed"]==case["seed"] and d["secret"]==secret and 1<=len(d["turns"])<=3,"dialogue binding")
        stopped=False
        for idx,t in enumerate(d["turns"]):
            require(not stopped and len(rem)>1,"dialogue continued after stop")
            attr=parse(t["q"],attrs)
            if idx==0:require(attr==root,"supplied root mismatch")
            repeat+=int(attr in asked);uninformative+=int(attr is None or f.gain(table,rem,attr)==0)
            if attr is None or attr in asked or not f.gain(table,rem,attr):
                require(t["valid"] is False and "answer" not in t,"invalid question credited")
                stopped=True;continue
            asked.add(attr);expected="YES" if table[secret][attr] else "NO"
            ok=t["answer"]==expected
            require(t["expected"]==expected and t["valid"] is ok,"peer answer mismatch")
            if not ok:stopped=True;continue
            rem,status=f.update(table,rem,attr,t["answer"]=="YES","VERIFIED")
            require(status=="VERIFIED","invalid reduction")
        ok=rem==[secret] and d["guess"]==secret
        require(d["remaining"]==rem and d["native_exact"] is ok,"native final mismatch")
        exact+=ok
    actual={"paired":correct,"native_exact":exact,"repeats":repeat,"uninformative":uninformative}
    require(all(v[k]==x for k,x in actual.items()),"arm summary mismatch")
    return actual
def gates(r,s):
    a=r["arms"];j=a["joint"];i=a["isolated"];z=a["frozen"];p=r["protocol"]
    require(p["criteria"]=={"paired_min":58,"paired_total":64,"native_dialogue_min":15,"native_dialogue_total":16,"zero_repeats":True,"retention_itemwise":True,"cost_ratio_max":1.10,"per_arm_cpu_ns_cap":7200000000000,"per_arm_token_cap":500000,"independent_ego_required":True},"protocol drift")
    for arm in ARMS:
        v=a[arm]
        for role in ROLES:
            protected=p["protected_items"][role];lost=v["retention"][role]["lost"]
            require(len(protected)==len(set(protected))==v["retention"][role]["protected"] and set(lost)<=set(protected),"retention claim malformed")
        require(type(v["cpu_ns"]) is int and v["cpu_ns"]>0 and type(v["tokens"]) is int and v["tokens"]>0,"resource claim malformed")
    g={"causal_90pct":s["joint"]["paired"]>=58,"zero_repeats":s["joint"]["repeats"]==0,"zero_uninformative":s["joint"]["uninformative"]==0,
       "retention_itemwise":all(not x["lost"] for x in j["retention"].values()),
       "native_exact_90pct":s["joint"]["native_exact"]>=15,
       "joint_beats_isolated_and_frozen":j["paired"]>max(i["paired"],z["paired"]) and j["native_exact"]>max(i["native_exact"],z["native_exact"]),
       "cost_comparable":j["cpu_ns"]<=1.10*i["cpu_ns"] and j["tokens"]<=1.10*i["tokens"] and all(v["cpu_ns"]<=7200000000000 and v["tokens"]<=500000 for v in (j,i)),
       "real_verified_exchange":j["verified_cross_replay"]>0,
       "both_weights_changed":all(j["hashes"][role]!=p["parent_hash"][role] for role in ROLES)}
    require(r["gates"]==g,"reported gate mismatch")
    require(r["status"]==("LOCAL_PASS_EGO_HOLD" if all(g.values()) else "SHADOW_FAIL"),"verdict mismatch")
    return g
def check_events(events,r):
    from collections import Counter
    n=Counter((x.get("arm"),x.get("role")) for x in events if x.get("type")=="update")
    require(n==Counter({(a,role):64 for a in ("isolated","joint") for role in ROLES}),"update count mismatch")
    frozen=[e for e in events if e.get("type")=="weights_frozen"]
    require([e["arm"] for e in frozen]==list(ARMS),"freeze order mismatch")
    for e in frozen:require(e["hashes"]==r["arms"][e["arm"]]["hashes"],"freeze hash mismatch")
    require(r["arms"]["frozen"]["hashes"]==r["protocol"]["parent_hash"],"frozen parent drift")
def selftest(critic,inc):
    tests={}
    def reject(name,fn):
        try:fn()
        except (ValueError,KeyError,TypeError,AssertionError):tests[name]=True
        else:raise AssertionError(name+" was accepted")
    reject("duplicate_json",lambda:decode('{"x":1,"x":2}'))
    reject("nonfinite_json",lambda:decode('{"x":NaN}'))
    reject("broken_ledger",lambda:ledger_audit([{"sha256":"0"*64,"previous":None}]))
    reject("wrong_change",lambda:critic.review(TARGET,{"NATIVE_LANGUAGE":{"verdict":"PASS","receipt_sha256":"0"*64,"change_sha":PREDECESSOR}}))
    reject("untrusted_key",lambda:inc.verify_signature(b"fake",{},b"0"*64,"0"*64))
    v=critic.review(TARGET,{"NATIVE_LANGUAGE":{"verdict":"PASS","receipt_sha256":"0"*64,"change_sha":TARGET}})
    require(v["results"]["NATIVE_LANGUAGE"]["verdict"]=="UNKNOWN" and v["authority"] is False,"unsigned pass escaped")
    tests["unsigned_claim_stays_unknown"]=True
    require(parse("Does the hidden item have a roof?",["has a roof"])=="has a roof" and parse("Does it have a roof? Is it blue?",["has a roof"]) is None,"parser controls")
    tests["parser_controls"]=True
    return tests
def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    ep=Path(a.ego)/"research/ego"
    for name,h in EGO_BLOBS.items():require(blob((ep/name).read_bytes())==h,"EGO origin mismatch")
    sys.path.insert(0,str(ep));import critic,incorruptible
    sys.path.insert(0,str(Path(a.target)/"tools"));import unity_causal_fixture as f
    require(subprocess.check_output(["git","-C",a.target,"rev-parse","HEAD"],text=True).strip()==TARGET,"target source mismatch")
    checks=selftest(critic,incorruptible)
    report={"target":TARGET,"run":RUN,"selftests":checks,"status":"HOLD","home":"HOLD","gs_delta":0,"production_admission":False,
            "independent_ego":False,"native_open_domain_speech":"NOT_TESTED","retention_independently_reproduced":False,
            "limitations":["same-owner audit runner; no independent custodian enrolled","historical retention is reported as lost-item lists, raw item outputs are unavailable in R1D report","resource counters and tensor hashes are producer claims, not independent model reproduction","no automatic training or promotion"]}
    try:
        run=decode(api(f"repos/{REPO}/actions/runs/{RUN}"))
        require(run["id"]==RUN and run["head_sha"]==TARGET,"run binding mismatch")
        report["run_status"]=run["status"];report["run_conclusion"]=run["conclusion"]
        if run["status"]!="completed":
            report["status"]="HOLD_SOURCE_RUNNING"
        else:
            arts=decode(api(f"repos/{REPO}/actions/runs/{RUN}/artifacts"))["artifacts"]
            found=[x for x in arts if x["name"]=="intellectual-unity-r1d-evidence"]
            require(len(found)==1,"missing or ambiguous artifact")
            art=found[0];binding=art["workflow_run"]
            require(binding["id"]==RUN and binding["head_sha"]==TARGET and not art["expired"],"artifact binding mismatch")
            raw=api(f"repos/{REPO}/actions/artifacts/{art['id']}/zip")
            require(art["digest"]=="sha256:"+sha(raw),"archive digest mismatch")
            report["artifact"]={"id":art["id"],"sha256":sha(raw)}
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                names=z.namelist()
                require(len(names)==len(set(names)) and len(names)<=100 and sum(x.file_size for x in z.infolist())<=250*1024*1024 and z.testzip() is None,"archive integrity failure")
                if "report.json" not in names:
                    report["status"]="HOLD_INCOMPLETE_REPORT"
                else:
                    r=decode(z.read("report.json"));p=r["protocol"]
                    require(r["version"]=="R1D" and r["production_admission"] is False and r["independent_ego"] is False and r["home"]=="HOLD" and r["gs_delta"]==0,"unsafe report")
                    require(p==decode(z.read("protocol.json")) and p["test_seeds"]==list(range(141500,141564)) and p["train_seeds"]==list(range(140400,140496)),"protocol identity mismatch")
                    cases=[f.fixture(s,"test") for s in p["test_seeds"]]
                    train=[f.fixture(s,"train") for s in p["train_seeds"]]
                    require(f.digest(cases)==p["test_sha"] and f.digest(train)==p["train_sha"],"fixture digest mismatch")
                    require(not {f.digest(x["topology"]) for x in cases}&{f.digest(x["topology"]) for x in train},"topology leakage")
                    events=decode(z.read("ledger.json"));report["ledger_tail"]=ledger_audit(events);check_events(events,r)
                    scores={arm:score_arm(r["arms"][arm],cases,f) for arm in ARMS}
                    g=gates(r,scores)
                    local=all(g.values());quarantine="quarantined-candidate.pt" in names
                    require(r["candidate_saved_quarantine"] is local and quarantine==local,"candidate quarantine policy violated")
                    if quarantine:report["quarantine_file_sha256"]=sha(z.read("quarantined-candidate.pt"))
                    report.update(status="LOCAL_EVIDENCE_CONSISTENT__EGO_HOLD" if local else "LOCAL_FAILURE_CONFIRMED__HOME_HOLD",scores=scores,gates=g,reported_retention=r["arms"]["joint"]["retention"],reported_resources={arm:{k:r["arms"][arm][k] for k in ("cpu_ns","tokens")} for arm in ARMS})
    except (ValueError,KeyError,TypeError,AssertionError,OSError,subprocess.SubprocessError,zipfile.BadZipFile) as exc:
        report.update(status="HOLD_EVIDENCE_ERROR",error_type=type(exc).__name__,error=str(exc)[:400])
    # Original shadow critic deliberately does NOT authenticate same-owner claims.
    obs={}
    if "gates" in report:
        for exam,keys in (("SEMANTIC_UNDERSTANDING",("causal_90pct","zero_repeats","zero_uninformative")),("CONTINUAL_LEARNING",("retention_itemwise",)),("RESOURCE_INDEPENDENCE",("cost_comparable",))):
            v={k:report["gates"][k] for k in keys};obs[exam]={"verdict":"PASS" if all(v.values()) else "FAIL","receipt_sha256":critic.seal(v),"change_sha":TARGET}
    report["original_ego"]=critic.review(TARGET,obs)
    report["original_plan"]=incorruptible.shadow_plan({},budget=0)
    write(out/"report.json",report)
    print("EGO_R1D_GATE",json.dumps({k:v for k,v in report.items() if k not in ("original_ego","original_plan","reported_retention")},ensure_ascii=True),flush=True)
    if report["status"]=="HOLD_EVIDENCE_ERROR":raise SystemExit(1)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("ego","target","out"):p.add_argument("--"+k,required=True)
    main(p.parse_args())
