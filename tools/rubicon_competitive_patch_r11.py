"""R1.1 partial competitive exam: original historical MonkeyPatcher, no external calls.
A/C/D intentionally HOLD; one historical defect family is not general intelligence.
"""
import argparse, copy, hashlib, importlib.util, json, os, random, sys, tempfile, time
from pathlib import Path

PINS={"monkey":"3ca93604b92819e5107e12e8e6735787b9249899","integrator":"d9418cf1b2ce70e3f9d4dd2c431b9deef67bcd99","trend":"62e81e319ab4a17bd4d98b873373f20e211a2472","history":"86683bcc75ec7fa8d153628316f08ea5dc1f7734"}
def require(ok, reason):
    if not ok: raise ValueError(reason)
def canon(obj): return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(raw): return hashlib.sha256(raw).hexdigest()
def blob(raw): return hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
def exact(path,key):
    raw=path.read_bytes()
    require(blob(raw)==PINS[key],"SOURCE_DRIFT_"+key)
    return raw
def load(path,key):
    exact(path,key)
    # Preserve the original MonkeyPatcher's exact reviewed-module identity contract.
    names={"monkey":"janus_reviewed_monkey","integrator":"janus_reviewed_integrator","trend":"janus_reviewed_trend"}
    name=names[key]
    require(name not in sys.modules,"LOADER_IDENTITY_COLLISION_"+key)
    spec=importlib.util.spec_from_file_location(name,path)
    require(spec is not None and spec.loader is not None,"LOADER_SPEC_"+key)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod
def observe(monkey,integ,trend,history,source,case,patched):
    seen=[]; errors=[]; start=time.perf_counter_ns()
    with tempfile.TemporaryDirectory() as d:
        target=integ.ModuleIntegrator(root_dir=d)
        other=integ.ModuleIntegrator(root_dir=d)
        original=type(target).update
        receiver=monkey.MonkeyPatcher(target)
        class Late:
            def __init__(self): pass
            def update(self): seen.append(["late",case["value"]])
        class First:
            def __init__(self): pass
            def update(self):
                seen.append(["first",case["value"]])
                if case["append"] and "Late" not in target.modules:
                    target.register_module_class("Late",Late)
                    target._init_module("Late")
                    require("Late" in target.modules and "Late" in target.integration_history,"LATE_FIXTURE_INIT")
        class Second:
            def __init__(self): pass
            def update(self):
                seen.append(["second",case["value"]])
                if case["fault"]: raise ValueError("controlled callback failure")
        for cls in (First,Second):
            target.register_module_class(cls.__name__,cls)
            target._init_module(cls.__name__)
        require(set(target.modules)=={"First","Second"} and set(target.integration_history)=={"First","Second"},"FIXTURE_INIT")
        require(all(target.integration_history[n]["success"]==1 and target.integration_history[n]["fail"]==0 for n in ("First","Second")),"FIXTURE_HISTORY")
        def run():
            for tick in range(2):
                try: target.update()
                except RuntimeError as e: errors.append([tick,type(e).__name__])
        if patched:
            receiver.load_state(copy.deepcopy(history))
            require(receiver.propose_membership_transfer(target_blob=monkey.INTEGRATOR_BLOB,forecaster_factory=trend.MetricTrendForecaster)["status"]=="HYPOTHESIS_ONLY","HISTORY_NOT_ADMITTED")
            with receiver.reviewed_integrator_probation(target,source_bytes=source,forecaster_factory=trend.MetricTrendForecaster):
                require(other.update.__func__ is original,"ISOLATION")
                run()
        else: run()
        expected=[["first",case["value"]],["second",case["value"]]]*2+([["late",case["value"]]] if case["append"] else [])
        fail=target.integration_history["Second"]["fail"]
        rollback=target.update.__func__ is original and other.update.__func__ is original and "update" not in vars(target)
        require(rollback,"ROLLBACK")
    return {"success":seen==expected and not errors and fail==(2 if case["fault"] else 0),"trace_sha256":sha(canon(seen)),"errors":errors,"rollback_exact":rollback,"elapsed_ns":time.perf_counter_ns()-start}
def run_exam(a):
    old=Path("inputs/legacy"); hist=Path("inputs/registry/data/MONKEY_PATCHER_R2_5_CAUSAL_MEMORY_R24_48424630536.json")
    monkey=load(old/"janus_genesis/monkey_patcher.py","monkey")
    ip=old/"janus_genesis/module_integrator.py"; integ=load(ip,"integrator")
    require(integ.ModuleIntegrator.__module__=="janus_reviewed_integrator","REVIEWED_INTEGRATOR_IDENTITY")
    require(Path(integ.__file__).resolve()==ip.resolve(),"REVIEWED_INTEGRATOR_PATH")
    trend=load(old/"restored/metric_trend_forecaster.py","trend")
    raw=exact(hist,"history"); obj=json.loads(raw); history=obj["history"]
    require(sha(json.dumps(history,sort_keys=True).encode())==obj["history_python_sorted_json_sha256"],"HISTORY_HASH")
    rng=random.Random(a.seed); cases=[{"id":i,"append":bool(i%2),"fault":bool(i//2%2),"value":rng.randrange(1,10**8)} for i in range(32)]
    rng.shuffle(cases); rows=[]
    for case in cases:
        baseline=observe(monkey,integ,trend,history,ip.read_bytes(),case,False)
        native=observe(monkey,integ,trend,history,ip.read_bytes(),case,True)
        rows.append({"case":case,"baseline":baseline,"B":native})
    wins=sum(not r["baseline"]["success"] and r["B"]["success"] for r in rows)
    losses=sum(r["baseline"]["success"] and not r["B"]["success"] for r in rows)
    report={"schema":"janus.rubicon.competitive_patch.r11.partial.v1","run_id":os.environ.get("GITHUB_RUN_ID"),"commit":os.environ.get("GITHUB_SHA"),"seed":a.seed,"cases_sha256":sha(canon(cases)),"source_blobs":PINS,"family":"historical_module_integrator_membership_mutation","arms":{"A":{"status":"HOLD_ACTIVE_RUBICON_ENTRYPOINT","score":None},"B":{"status":"MEASURED_HISTORICAL_PROBATION","score":sum(r["B"]["success"] for r in rows),"baseline":sum(r["baseline"]["success"] for r in rows),"total":len(rows),"wins":wins,"losses":losses},"C":{"status":"HOLD_KEY_ROWAN","score":None},"D":{"status":"HOLD_A_C","score":None}},"rows":rows,"provider_calls":0,"independent_custody":False,"production_admitted":False,"gs_delta":0,"status":"PARTIAL_NO_FOUR_ARM_VERDICT"}
    report["sha256"]=sha(canon(report)); a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_bytes(canon(report)+b"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="rows"},sort_keys=True))
    require(losses==0 and wins>0,"NO_POSITIVE_RETAINED_EFFECT")
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    try:
        run_exam(a)
    except Exception as exc:
        # Diagnostic-only, never count an exception as a successful exam.
        import traceback
        a.out.parent.mkdir(parents=True,exist_ok=True)
        previous=json.loads(a.out.read_bytes()) if a.out.exists() else None
        report={"schema":"janus.rubicon.competitive_patch.r11.failure.v1",
                "status":"EXAM_ERROR","seed":a.seed,"run_id":os.environ.get("GITHUB_RUN_ID"),
                "commit":os.environ.get("GITHUB_SHA"),"error_type":type(exc).__name__,
                "error":str(exc),"traceback":traceback.format_exc(),
                "partial_report":previous,"provider_calls":0,"gs_delta":0,"production_admitted":False}
        report["sha256"]=sha(canon(report))
        a.out.write_bytes(canon(report)+b"\n")
        raise
if __name__=="__main__": main()
