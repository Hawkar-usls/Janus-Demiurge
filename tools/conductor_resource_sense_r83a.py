"""R8.3A: resource observation of the existing CONDUCTOR process.
Advisory only; the child is started once, its exit status is preserved.
No thermal substitution, no additional runner, no external provider calls.
"""
import hashlib,importlib.util,json,math,os,re,subprocess,sys,time
from pathlib import Path
from janus_model.extensions.temporal_address import seal
from restored import argus_pressure_observer as argus,technoviking_event_loop_observer as tech
DEMI="62ec46ba0b95e5e076ba4bf5a6943b64eddeaee8"
GUARDIAN_BLOB="443dee11c9ab4ce56150310839ea07aa58488b08"
MAX_SAMPLES=256
def load_guardian():
    root=Path("demihead-r83a")
    p=root/"tools/github_runner_guardian_r1.py"
    if subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True,timeout=5).strip()!=DEMI:raise ValueError("DEMI_PIN")
    raw=p.read_bytes()
    if hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=GUARDIAN_BLOB:raise ValueError("GUARDIAN_BLOB")
    spec=importlib.util.spec_from_file_location("r83a_guardian",p);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod
def point(guardian,deadline):
    start=time.monotonic();cpu=time.thread_time()
    guest=guardian.sample()
    quota=guest.get("effective_cpu_quota")
    if not isinstance(quota,(int,float)) or not math.isfinite(quota) or quota<=0:raise ValueError("QUOTA_UNKNOWN")
    # ARGUS's original threshold was absolute; normalize to the measured CPU quota.
    a=argus.observe_proc(cpu_warn=quota,mem_warn=90.)
    load=a["load"]["load_1m"]/quota
    # ARGUS guest RAM classification is not a cgroup admission decision.
    return {"monotonic_ns":time.monotonic_ns(),"lag_ms":max(0.,(start-deadline)*1000),"guest":guest,"argus":a,"load_1m_per_effective_cpu":load,"observer_cpu_seconds":time.thread_time()-cpu,"observer_wall_seconds":time.monotonic()-start}
def main():
    args=sys.argv[1:]
    # No arbitrary command interface: exact existing module and its CLI arguments.
    if not args or args[0]!="--":raise SystemExit("R83A_ARGS")
    cmd=[sys.executable,"-m","tools.demiurge_conductor",*args[1:]]
    run=os.environ.get("GITHUB_RUN_ID","");attempt=os.environ.get("GITHUB_RUN_ATTEMPT","")
    source=os.environ.get("CYCLE_SOURCE_SHA","")
    valid=(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main" and re.fullmatch(r"[0-9]+",run) and re.fullmatch(r"[0-9]+",attempt) and re.fullmatch(r"[0-9a-f]{40}",source))
    if not valid:return subprocess.call(cmd)
    rows=[];errors=[];begin=time.monotonic();setup_cpu=time.thread_time()
    try:guardian=load_guardian()
    except Exception as exc:guardian=None;errors.append({"phase":"load","type":type(exc).__name__})
    setup_cost=time.thread_time()-setup_cpu
    child=subprocess.Popen(cmd)
    interval=5.;deadline=time.monotonic();capped=False
    try:
        while guardian is not None and child.poll() is None:
            if len(rows)>=MAX_SAMPLES:capped=True;break
            try:
                row=point(guardian,deadline);rows.append(row)
                g=row["guest"];cpu_psi=g.get("cpu_pressure_avg10");mem_psi=g.get("memory_pressure_avg10")
                interval=5. if cpu_psi is None or mem_psi is None or cpu_psi>=30 or mem_psi>=10 or row["argus"]["pressure"]["state"]=="PRESSURE" else min(30.,interval*2)
            except Exception as exc:
                errors.append({"phase":"sample","type":type(exc).__name__});break
            deadline=time.monotonic()+interval
            try:child.wait(timeout=interval)
            except subprocess.TimeoutExpired:pass
        rc=child.wait()
    except BaseException:
        # On interruption, only manage our own child; never touch other jobs.
        if child.poll() is None:child.terminate();child.wait()
        raise
    try:
        c=time.thread_time()
        lag=tech.observe_lag([v["lag_ms"] for v in rows]) if rows else None
        status="OBSERVED" if rows and not errors and not capped else "PARTIAL" if rows else "UNKNOWN"
        body={"schema":"janus.conductor.resource_sense.r83a.v1","run":run,"attempt":attempt,"cycle_source_sha":source,"demihead_commit":DEMI,"guardian_blob":GUARDIAN_BLOB,"status":status,"child_exit_code":rc,"samples":rows,"sample_count":len(rows),"sampling_capped":capped,"errors":errors,"technoviking":lag,"observer_cpu_seconds":setup_cost+sum(v["observer_cpu_seconds"] for v in rows)+time.thread_time()-c,"elapsed_seconds":time.monotonic()-begin,"scope":"actual local Conductor process lifetime; guest telemetry not child runner telemetry; sampled lag not full event loop; only sampling/import/summary CPU, excludes checkout and receipt write; no resource scheduling authority","physical_temperature":None,"physical_power":None,"account_capacity":None,"authority_delta":0,"gs_delta":0}
        result=seal(body)
        path=Path("demiurge/conductor/state/R83_RESOURCE_SENSE")/(run+"-"+attempt+".json")
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("x",encoding="utf-8") as f:json.dump(result,f,sort_keys=True,indent=2,allow_nan=False);f.write("\n")
        print("R83A_RESOURCE_SENSE="+json.dumps({k:result[k] for k in ("run","status","sample_count","observer_cpu_seconds","child_exit_code","sha256")}),file=sys.stderr,flush=True)
    except Exception as exc:
        print("R83A_OBSERVATION_UNKNOWN="+type(exc).__name__,file=sys.stderr,flush=True)
    return rc if rc>=0 else 128-rc
if __name__=="__main__":raise SystemExit(main())
