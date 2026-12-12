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
class MoonlightClock:
    """Three-mode observation cadence, not a neural or scheduling authority.
    Escalate immediately on measured pressure; relax only after quiet evidence.
    Unknown telemetry requests the fastest permitted observation, not a healthy label.
    """
    def __init__(self):
        self.phase="ALLEGRETTO";self.quiet=0
    def step(self,row):
        g=row["guest"];cpu=g.get("cpu_pressure_avg10");mem=g.get("memory_pressure_avg10")
        pressure=row["argus"]["pressure"]["state"]
        valid=all(type(v) in (int,float) and math.isfinite(v) and 0<=v<=100 for v in (cpu,mem)) and pressure in ("NOMINAL","PRESSURE")
        old=self.phase
        if not valid:
            self.phase="PRESTO";self.quiet=0;reason="UNKNOWN_FAST_REOBSERVATION"
        elif cpu>=30 or mem>=10 or pressure=="PRESSURE":
            self.phase="PRESTO";self.quiet=0;reason="OBSERVED_PRESSURE"
        elif cpu<=15 and mem<=5 and pressure=="NOMINAL":
            self.quiet+=1
            if old=="PRESTO":
                self.phase="ALLEGRETTO" if self.quiet>=2 else "PRESTO"
                if self.phase=="ALLEGRETTO":self.quiet=0
            else:
                self.phase="ADAGIO" if self.quiet>=3 else "ALLEGRETTO"
            reason="QUIET_EVIDENCE"
        else:
            self.quiet=0;self.phase="PRESTO" if old=="PRESTO" else "ALLEGRETTO";reason="INTERMEDIATE_HYSTERESIS"
        interval={"ADAGIO":30.,"ALLEGRETTO":10.,"PRESTO":5.}[self.phase]
        return {"previous":old,"phase":self.phase,"reason":reason,"quiet_streak":self.quiet,"next_interval_seconds":interval,"telemetry_known":valid,"authority":False}
def moonlight_history():
    """Replay exact already observed rows, never fabricate pressure or outcome."""
    from janus_model.extensions.temporal_address import verified
    root=Path("demiurge/conductor/state/R83_RESOURCE_SENSE")
    expected={"49021716917":"2f9f9d934715e20f62766234489be09219ed01c53cec4c4985f52b67ce273e02","49021751231":"3f6145527cf91d747e4d5b163220c2086fe2d410c86c24937a5d0bd071661d01"}
    from collections import Counter
    results=[]
    for run,expected_hash in expected.items():
        p=root/(run+"-1.json")
        if p.is_symlink() or not p.is_file() or p.stat().st_size>2_000_000:raise ValueError("MOONLIGHT_HISTORY_FILE")
        r=json.loads(p.read_bytes())
        if not verified(r) or r["sha256"]!=expected_hash or r["run"]!=run or r["attempt"]!="1" or r["schema"]!="janus.conductor.resource_sense.r83a.v1" or r["authority_delta"]!=0 or r["status"]!="OBSERVED" or r["sample_count"]!=len(r["samples"]) or len(r["samples"])>MAX_SAMPLES:raise ValueError("MOONLIGHT_HISTORY_BIND")
        m=MoonlightClock();d=[m.step(row) for row in r["samples"]]
        results.append({"source_run":run,"source_sha256":expected_hash,"rows":len(d),"phase_counts":dict(Counter(z["phase"] for z in d)),"transitions":sum(z["previous"]!=z["phase"] for z in d),"unknown_rows":sum(not z["telemetry_known"] for z in d)})
    return {"status":"REAL_HISTORICAL_ROWS_REPLAYED","sources":results,"rows":sum(z["rows"] for z in results),"new_hardware_samples":0,"scope":"offline policy decisions on existing sampling times; not observed alternative timing, savings or proof of pressure response"}
def fish_value():
    """FISH R1: price measured neural improvement from durable YO receipts.
    Read-only, no new runner, no scheduler or promotion authority.
    Historical evidence is not a new training event.
    """
    from janus_model.extensions.temporal_address import verified
    from statistics import mean
    root=Path("janus_model/state")
    def load(path):
        if path.is_symlink() or not path.is_file() or not 0<path.stat().st_size<=2_000_000:raise ValueError("FISH_FILE")
        obj=json.loads(path.read_bytes())
        if not verified(obj) or obj.get("authority") is not False:raise ValueError("FISH_SEAL")
        return obj
    h=load(root/"population-r7/head.json")
    parent=h["sha256"]
    if not re.fullmatch("[a-f0-9]{64}",parent):raise ValueError("FISH_PARENT")
    folder=root/"population-yo-r1"/parent
    if not (folder/"result.json").is_file():
        return {"status":"UNKNOWN","reason":"YO_DURABLE_RESULT_NOT_AVAILABLE","parent":parent,"new_gradient_updates":0}
    p=load(folder/"plan.json");r=load(folder/"result.json")
    if p.get("schema")!="janus.population.yo.r1.plan.v1" or r.get("schema")!="janus.population.yo.r1.result.v1" or p["parent"]!=parent or r["parent"]!=parent or r["plan_sha256"]!=p["sha256"] or r["run"]!=p["run"] or r["production_promotion"] is not False:raise ValueError("FISH_BIND")
    agents=sorted(h["agents"])
    if len(agents)!=2 or set(p["parents"])!=set(agents) or set(r["arms"])!={"FIXED","YO"}:raise ValueError("FISH_ARMS")
    if any(p["parents"][a]!=h["agents"][a]["working"]["tensor_sha256"] for a in agents):raise ValueError("FISH_TENSORS")
    def num(x,positive=False):
        if type(x) not in (int,float) or not math.isfinite(x) or (positive and x<=0):raise ValueError("FISH_NUMBER")
        return float(x)
    arms={}
    for mode in ("FIXED","YO"):
        arm=r["arms"][mode];rows=arm["agents"]
        if set(rows)!=set(agents):raise ValueError("FISH_AGENTS")
        cpu=num(arm["train_cpu_seconds"],True);wall=num(arm["train_wall_seconds"],True)
        details={}
        for a in agents:
            v=rows[a]
            if v["gradient_updates"]!=p["steps"] or v["requests"]!=p["query_budget"] or [z["batch_sha256"] for z in v["trace"]]!=p["batch_hashes"][a]:raise ValueError("FISH_MATCH")
            before=num(v["before"][a],True);after=num(v["after"][a],True)
            protected=max(0.,*(num(v["after"][k],True)/num(v["before"][k],True)-1 for k in (*agents,"anchor") if k!=a))
            details[a]={"relative_own_nll_gain":(before-after)/before,"protected_relative_regression":protected,"local_gate":v["local_gate"] is True,"requests":v["requests"],"accepted":v["accepted"]}
        gain=mean(z["relative_own_nll_gain"] for z in details.values())
        gate=all(z["local_gate"] for z in details.values())
        arms[mode]={"agents":details,"mean_relative_nll_gain":gain,"train_cpu_seconds":cpu,"train_wall_seconds":wall,"gradient_updates":sum(z["gradient_updates"] for z in rows.values()),"all_local_gates":gate,"gain_per_cpu_second":gain/cpu,"cpu_seconds_per_unit_positive_gain":cpu/gain if gain>0 and gate else None}
    for a in agents:
        if r["arms"]["FIXED"]["agents"][a]["before"]!=r["arms"]["YO"]["agents"][a]["before"]:raise ValueError("FISH_BASE")
    if sum(z["gradient_updates"] for z in arms.values())!=r["gradient_updates"]:raise ValueError("FISH_COUNT")
    delta=arms["YO"]["gain_per_cpu_second"]-arms["FIXED"]["gain_per_cpu_second"]
    return {"status":"OBSERVED_HISTORICAL_MATCHED_NLL_COST","parent":parent,"source_run":r["run"],"source_receipt_sha256":r["sha256"],"arms":arms,"yo_minus_fixed_gain_per_cpu_second":delta,"new_gradient_updates":0,"independent_capability_gain":None,"selection_authority":False,"scope":"training CPU only; excludes corpus setup/evaluation/custody; not monetary price, not full lifecycle cost; one seed, no promotion or independent EGO exam"}
def hero_r1(fish):
    """HERO R1.1: compare every declared admissible arm of the existing YO exam.
    Read-only realized cost proxy. Unknown utilities never become zero or rejection.
    No extra training, runner, provider calls, scheduling or promotion.
    """
    modes=("FIXED","YO")
    out={"schema":"janus.hero.opportunity.r1.v1",
         "registry_commit":"1fc94ea3a3e78b68625f384f6974f999bb39ce3f",
         "registry_blob":"46dac8707bdfb2916a1852bfb06fd58a30898dfb",
         "status":"HOLD_NO_MATCHED_EVIDENCE","source_receipt_sha256":None,
         "declared_arms":list(modes),"observed_arms":{},"coverage":0.0,
         "best_observed_proxy":None,"best_admissible_proxy":None,
         "expected_utility":None,"action_success_probability":None,
         "decision_deadline":None,"urgency":None,"risk":None,
         "information_value":None,"new_gradient_updates":0,
         "authority":False,"gs_delta":0,"provider_calls":0,
         "scope":"Historical matched YO arms only; not all possible methods, not a new experiment."}
    if fish.get("status")!="OBSERVED_HISTORICAL_MATCHED_NLL_COST":
        return out
    arms=fish.get("arms",{})
    if set(arms)!=set(modes) or not re.fullmatch(r"[0-9a-f]{64}",fish.get("source_receipt_sha256") or ""):
        return out
    out["source_receipt_sha256"]=fish["source_receipt_sha256"]
    for mode in modes:
        row=arms[mode]
        gain=row.get("mean_relative_nll_gain")
        cpu=row.get("train_cpu_seconds")
        if any(type(v) not in (int,float) or not math.isfinite(v) for v in (gain,cpu)) or cpu<=0:
            continue
        out["observed_arms"][mode]={"relative_nll_gain":gain,"cpu_seconds":cpu,
           "realized_gain_per_cpu_second":gain/cpu,"local_gate":row.get("all_local_gates") is True,
           "gradient_updates_in_source":row.get("gradient_updates")}
    out["coverage"]=len(out["observed_arms"])/len(modes)
    if out["coverage"]!=1:
        out["status"]="HOLD_INCOMPLETE_COMPARISON"
        return out
    observed=out["observed_arms"]
    def top(labels):
        if not labels:return None
        best=max(observed[k]["realized_gain_per_cpu_second"] for k in labels)
        return [k for k in labels if observed[k]["realized_gain_per_cpu_second"]==best]
    out["best_observed_proxy"]=top(list(modes))
    out["best_admissible_proxy"]=top([k for k in modes if observed[k]["local_gate"] and observed[k]["relative_nll_gain"]>0])
    out["status"]="ALL_DECLARED_ARMS_OBSERVED__PROXY_ONLY"
    out["next"]="INDEPENDENT_HELDOUT_REPLICATION_AND_BOUNDED_NEW_ARMS"
    return out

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
    moon=MoonlightClock();moon_cpu=0.;legacy_interval=5.
    scouts=None;scout_error=None;scout_cpu=0.;scout_wall=0.
    sc=time.thread_time();sw=time.monotonic()
    try:
        from tools.conductor_resource_scouts_r85a import Scouts,publish_head
        scouts=Scouts(run,attempt)
    except Exception as exc:scout_error=type(exc).__name__
    scout_cpu+=time.thread_time()-sc;scout_wall+=time.monotonic()-sw
    try:
        while guardian is not None and child.poll() is None:
            if len(rows)>=MAX_SAMPLES:capped=True;break
            try:
                row=point(guardian,deadline);rows.append(row)
                g=row["guest"];cpu_psi=g.get("cpu_pressure_avg10");mem_psi=g.get("memory_pressure_avg10")
                legacy_interval=5. if cpu_psi is None or mem_psi is None or cpu_psi>=30 or mem_psi>=10 or row["argus"]["pressure"]["state"]=="PRESSURE" else min(30.,legacy_interval*2)
                mc=time.thread_time()
                decision=moon.step(row)
                interval=decision["next_interval_seconds"]
                row["moonlight_r1"]={**decision,"legacy_counterfactual_interval_seconds":legacy_interval}
                moon_cpu+=time.thread_time()-mc
                if scouts is not None:
                    sc=time.thread_time();sw=time.monotonic()
                    try:row["resource_scouts_r85a"]=scouts.step(row,interval)
                    except Exception as exc:scout_error=type(exc).__name__;scouts=None
                    scout_cpu+=time.thread_time()-sc;scout_wall+=time.monotonic()-sw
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
        fish_cpu=time.thread_time()
        try:fish=fish_value()
        except Exception as exc:fish={"status":"UNKNOWN","reason":type(exc).__name__,"new_gradient_updates":0}
        body["fish_value_r1"]={**fish,"observer_cpu_seconds":time.thread_time()-fish_cpu,"authority":False,"gs_delta":0}
        hero_cpu=time.thread_time()
        try:hero=hero_r1(fish)
        except Exception as exc:hero={"status":"UNKNOWN","reason":type(exc).__name__,"authority":False,"gs_delta":0,"new_gradient_updates":0}
        body["hero_r1"]={**hero,"observer_cpu_seconds":time.thread_time()-hero_cpu}
        print("HERO_R1",json.dumps(body["hero_r1"],sort_keys=True),flush=True)
        from collections import Counter
        phase_rows=[v["moonlight_r1"] for v in rows if "moonlight_r1" in v]
        body["moonlight_r1"]={"schema":"janus.conductor.moonlight.r1.v1","status":"OBSERVED" if phase_rows and len(phase_rows)==len(rows) else "PARTIAL" if phase_rows else "UNKNOWN","sample_count":len(phase_rows),"phase_counts":dict(Counter(z["phase"] for z in phase_rows)),"transition_count":sum(z["previous"]!=z["phase"] for z in phase_rows),"unknown_fast_observations":sum(z["reason"]=="UNKNOWN_FAST_REOBSERVATION" for z in phase_rows),"observer_policy_cpu_seconds":moon_cpu,"actual_sampling_policy":"MOONLIGHT_HYSTERESIS_V1","legacy_comparator":"counterfactual decisions on same sampled rows only; not a matched intervention or measured savings","sampling_capped":capped,"training_updates":0,"authority":False,"gs_delta":0}
        history_cpu=time.thread_time()
        try:history=moonlight_history()
        except Exception as exc:history={"status":"UNKNOWN","reason":type(exc).__name__,"new_hardware_samples":0}
        body["moonlight_r1"]["historical_replay"]={**history,"cpu_seconds":time.thread_time()-history_cpu}
        sc=time.thread_time();sw=time.monotonic()
        try:scout_summary=scouts.summary() if scouts is not None else {"status":"UNKNOWN","reason":scout_error,"updates":None,"authority":False}
        except Exception as exc:scout_summary={"status":"UNKNOWN","reason":type(exc).__name__,"updates":None,"authority":False}
        scout_cpu+=time.thread_time()-sc;scout_wall+=time.monotonic()-sw
        body["resource_scouts_r85a"]={**scout_summary,"observer_thread_cpu_seconds":scout_cpu,"observer_wall_seconds":scout_wall,"cost_scope":"includes import, restore, scoring, SGD and summary; excludes git child CPU, receipt serialization and head write","authority":False,"gs_delta":0}
        result=seal(body)
        path=Path("demiurge/conductor/state/R83_RESOURCE_SENSE")/(run+"-"+attempt+".json")
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("x",encoding="utf-8") as f:json.dump(result,f,sort_keys=True,indent=2,allow_nan=False);f.write("\n")
        if scouts is not None and scout_summary.get("status")=="OBSERVED":
            try:publish_head(run,result)
            except Exception as exc:print("R85A_HEAD_HOLD="+type(exc).__name__,file=sys.stderr,flush=True)
        print("R85A_RESOURCE_SCOUTS="+json.dumps({k:body["resource_scouts_r85a"].get(k) for k in ("status","updates","metrics","observer_thread_cpu_seconds")}),file=sys.stderr,flush=True)
        print("R83A_RESOURCE_SENSE="+json.dumps({k:result[k] for k in ("run","status","sample_count","observer_cpu_seconds","child_exit_code","sha256")}),file=sys.stderr,flush=True)
    except Exception as exc:
        print("R83A_OBSERVATION_UNKNOWN="+type(exc).__name__,file=sys.stderr,flush=True)
    return rc if rc>=0 else 128-rc
if __name__=="__main__":raise SystemExit(main())
