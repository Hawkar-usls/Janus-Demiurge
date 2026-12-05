"""R3.2 wave 1: execute original component functions in isolated fixtures.
Research engineering measurements, not native cognition or live admission.
No external services, model training, private data or production mutation.
"""
import hashlib, json, os, random, subprocess, sys, time, unittest
from pathlib import Path
from collections import Counter
from janus_gear_score_r3 import SLOTS, sha, metric, observation, catalog, dashboard
from janus_gear_score_r31 import BASE_RECEIPT, validate, verify_chain

BASE="aa5c209488a9cc00bd3b533db33c01c4366642c2"
ANCHOR="c8c1d5e126ddb86d758ddc3065096ccb836b4baf099b21f6951c5d708b18d617"
SUITES={
 "BEACON": ("test_beacon_anti_equivocation_immunity","tests/test_beacon_anti_equivocation_immunity.py","65f0d31bdfcee808685bf43ab54d2a29b1083d2c",12,"signed fork detection and local archive; not distributed consensus"),
 "BEETLE": ("test_beetle_runtime_consumer","tests/test_beetle_runtime_consumer.py","55ac1bbd3cd31f52614e9823c50f5ec9445de272",16,"delivery processing, replay and discovery context; not independent external truth"),
 "MEMORY_CORTEX": ("test_memory_cortex_growth","tests/test_memory_cortex_growth.py","9fe650debf64bb4ac55eaf30867456041db9df04",26,"versioned intake, retention and abstention; temporary fixture repositories"),
 "HRAIN": ("test_janus_hrain_memory_cortex","tests/test_janus_hrain_memory_cortex.py","ab369f26d0ef875cee05ea7ab0e4a14dd891f69f",11,"source-bound context assembly and containment; not neural retrieval accuracy"),
 "ROWAN": ("test_rowan_research_council","tests/test_rowan_research_council.py","143359ee7d9bd4bf173ababdf0e28f1eca509637",10,"source-bound research council only; free-credit accounting not measured"),
}
class Recorder(unittest.TestResult):
    def __init__(self):
        super().__init__(); self.cases={}
    def addSuccess(self,t):
        super().addSuccess(t);self.cases[t.id()]="PASS"
    def addFailure(self,t,e):
        super().addFailure(t,e);self.cases[t.id()]="FAIL"
    def addError(self,t,e):
        super().addError(t,e);self.cases[t.id()]="ERROR"
    def addSkip(self,t,r):
        super().addSkip(t,r);self.cases[t.id()]="SKIP"
    def addExpectedFailure(self,t,e):
        super().addExpectedFailure(t,e);self.cases[t.id()]="EXPECTED_FAILURE"
    def addUnexpectedSuccess(self,t):
        super().addUnexpectedSuccess(t);self.cases[t.id()]="UNEXPECTED_SUCCESS"
    def addSubTest(self,t,sub,err):
        super().addSubTest(t,sub,err)
        if err:self.cases[t.id()]="SUBTEST_FAILURE"

def one_suite(root, owner):
    module,path,blob,expected,scope=SUITES[owner]
    assert subprocess.check_output(["git","hash-object",str(root/path)],text=True).strip()==blob
    suite=unittest.defaultTestLoader.loadTestsFromName(module)
    assert suite.countTestCases()==expected, (owner,suite.countTestCases(),expected)
    t=time.monotonic();r=Recorder();suite.run(r)
    assert r.testsRun==expected and len(r.cases)==expected, (owner,r.testsRun,r.cases)
    return {"owner":owner,"scope":scope,"kind":"ORIGINAL_REGRESSION_FIXTURES",
        "suite_blob":blob,"suite_path":path,"cases":r.cases,"total":expected,
        "correct":sum(v=="PASS" for v in r.cases.values()),"wall_seconds":time.monotonic()-t,
        "retention":"suite includes historical checks; no cross-checkpoint delta",
        "efficiency_gain":None,"autonomy_gain":None,"transfer_gain":None}

def chronos():
    from restored.chronosync_batch_planner import plan_batch
    rng=random.Random(32001);cases={};t=time.process_time()
    # Fresh cases generated after pinning source; specification oracle, not a
    # learned forecast. Verify ordering, counts, rate state and authority.
    for i in range(160):
        n=rng.randrange(0,40);cap=rng.randrange(1,41)
        labels=[rng.choice(("CRITICAL","NORMAL","COLD")) for _ in range(n)]
        data=[{"source":str(j),"timestamp":j,"priority":p,"data":j,"conflict_key":str(j%7)} for j,p in enumerate(labels)]
        expected=[j for p in ("CRITICAL","NORMAL","COLD") for j,q in enumerate(labels) if p==q][:cap]
        try:
            r=plan_batch(data,max_batch=cap)
            counts=Counter(str(j%7) for j in expected)
            good=([p["sequence"] for p in r["selected"]]==expected
                 and r["deferred_count"]==n-len(expected)
                 and r["selected_count"]==len(expected)
                 and r["unresolved_conflict_keys"]==sorted(k for k,v in counts.items() if v>1)
                 and not any(r["authority"].values())
                 and r["rate_state"]==("ACCELERATE" if n>10 else "IDLE_BACKOFF" if n==0 else "HOLD"))
            cases[str(i)]="PASS" if good else "FAIL"
        except Exception:cases[str(i)]="ERROR"
    return {"owner":"CHRONOS","scope":"restored Chronosync priority planning, not native clock or scheduler execution",
        "kind":"GENERATED_SPECIFICATION_CASES","suite_path":"restored/chronosync_batch_planner.py",
        "suite_blob":"52f99187dace9cdd16f85cebaedcecaa1bae043e","seed":32001,"cases":cases,
        "total":len(cases),"correct":sum(v=="PASS" for v in cases.values()),"cpu_seconds":time.process_time()-t,
        "retention":None,"efficiency_gain":None,"autonomy_gain":None,"transfer_gain":None}

def main(source,history_file,out):
    source=Path(source).resolve();out=Path(out);out.mkdir(parents=True,exist_ok=True)
    assert subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"],text=True).strip()==BASE
    history=json.loads(Path(history_file).read_text());verify_chain(history,ANCHOR)
    report=validate(history[0]["report"],BASE_RECEIPT)
    prev=report["observations"];oldcat=report["catalog"];oldslots={r["owner"] for r in prev}
    # The test files import the pinned modules from the isolated checkout,
    # not the current experiment tree. Avoid module shadowing from R3 imports.
    runner=Path(__file__).resolve()
    raw=[]
    for owner in (*SUITES,"CHRONOS"):
        child=subprocess.run([sys.executable,str(runner),"--child",owner,str(source)],cwd=source,
            env={**os.environ,"PYTHONPATH":str(source)+os.pathsep+str(source/"tests")},
            text=True,capture_output=True,timeout=120)
        if child.returncode:
            raise RuntimeError(owner+" "+child.stdout[-2000:]+" "+child.stderr[-2000:])
        raw.append(json.loads(child.stdout.splitlines()[-1]))
    entries=list(oldcat["entries"].values());rows=list(prev)
    for r in raw:
        owner=r["owner"];assert owner not in oldslots
        r["source_commit"]=BASE;r["receipt_sha256"]=sha(r)
        e=metric("r32_"+owner.lower(),owner,"R32_ENGINEERING_DIAGNOSTIC","r32:wave1:"+owner,r["scope"])
        entries.append(e)
        rows.append(observation(e,r["receipt_sha256"],sha({"source_commit":BASE}),
            {"source_commit":BASE,"suite_path":r["suite_path"],"suite_blob":r["suite_blob"]},
            r["correct"],r["total"],status="REEXECUTED",extra={"claim":"ENGINEERING_ONLY","kind":r["kind"]}))
    cat=catalog(entries);dash=dashboard(cat,rows)
    rejected={r["owner"] for r in rows if r["status"]=="REJECTED_CANDIDATE"}
    measured={r["owner"] for r in rows if r["status"]!="REJECTED_CANDIDATE"}
    result={"schema":"janus.gs.r32.wave1.v1","source_commit":BASE,"previous_history_head":ANCHOR,
        "baseline_receipt":BASE_RECEIPT,"registered":len(SLOTS),"any_exam":len(rejected|measured),
        "research_measured":len(measured),"rejected_only":len(rejected-measured),
        "unmeasured":sorted(set(SLOTS)-rejected-measured),"new_exams":raw,"catalog":cat,
        "observations":rows,"dashboard":dash,"live_total":None,"global_cap":None,
        "production_changed":False,"catalog_revision":"research candidate; not appended to fixed R31 history",
        "scope":"Fresh execution of pinned component implementations; authored fixtures, not independent general intelligence."}
    result["receipt_sha256"]=sha(result)
    (out/"report.json").write_text(json.dumps(result,indent=2,ensure_ascii=False))
    print("R32 "+json.dumps({k:v for k,v in result.items() if k not in ("catalog","observations","dashboard","new_exams")}),flush=True)
    for r in raw:
        print("R32_ORGAN "+json.dumps({k:v for k,v in r.items() if k!="cases"}),flush=True)

if __name__=="__main__":
    if sys.argv[1]=="--child":
        owner,source=sys.argv[2:];root=Path(source)
        # Original modules are loaded inside this fresh subprocess.
        if owner=="CHRONOS":
            assert subprocess.check_output(["git","hash-object",str(root/"restored/chronosync_batch_planner.py")],text=True).strip()=="52f99187dace9cdd16f85cebaedcecaa1bae043e"
            print(json.dumps(chronos()))
        else:print(json.dumps(one_suite(root,owner)))
    else:main(*sys.argv[1:])
