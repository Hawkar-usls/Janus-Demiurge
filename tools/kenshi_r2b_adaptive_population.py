"""KENSHI R2B: paired historical resident neural workload, no production authority.
Original SPAWNCH trajectory, Kenshi runtime, CONDUCTOR decision replay, and
Mass Entity native training worker. Same tasks/weights, distinct residency.
"""
import argparse, json, os, pathlib, resource, sys, time
from tools import mass_entity_r12_neural_swarm as mass
from tools.conductor_r3_metabolism_exam import read, STATE, PINS, PARENTS, ROOT, verify_cycle
from tools.conductor_organism_observation import gh_read
from tools.demiurge_conductor import validate_policy, canonical_sha, admitted_buttons, decision_prompt, native_select
from janus_model.extensions.temporal_address import seal, verified
from janus_model.extensions.native_continuity import atomic
from janus_model.checkpoint_admission import PROMOTED, preflight

def require(ok,why):
    if not ok: raise RuntimeError(why)
def load(p):return json.loads(p.read_bytes())
def save(p,obj):atomic(p,mass.canonical(obj)+b"\n")
def h(p):return mass.sha(p.read_bytes())
def bind(a):
    require(os.getenv("GITHUB_ACTIONS")=="true" and os.getenv("GITHUB_REPOSITORY")==ROOT,"RUNNER")
    sys.path.insert(0,str(a.spawnch.resolve()/"tools"))
    from spawnch_poroelastic_r11 import trajectory
    sys.path.insert(0,str(a.swarm.resolve()/"tools"))
    from kenshi_swarm_runtime import KenshiSpiralSwarmRuntime
    return trajectory,KenshiSpiralSwarmRuntime
def prepare(a):
    trajectory,_=bind(a)
    from daddy_keymaster import broker
    key=broker.check_policy(broker.load(pathlib.Path("daddy_keymaster/POLICY.json")))
    require(key["paid_resources"] is False and key["providers"]["github_actions"]["free_only"] is True,"KEY")
    mass.init_worker(str(a.corpus),str(a.archive))
    m=load(a.archive/"manifest.json")
    require(m["manifest_sha256"]==mass.sha(mass.canonical({k:v for k,v in m.items() if k!="manifest_sha256"}))=="1bf4ef9975ad038966ee7719188e73cb6d259f815b91b2fcb2fdc85fa2750054","ARCHIVE_PIN")
    require(preflight(PROMOTED)==m["parent_checkpoint_sha256"],"PARENT")
    # Verify historical CONDUCTOR decision and child run via original read-only API.
    st=read(STATE,PINS[0]);r=read("demiurge/conductor/runs/"+st["last_cycle_id"]+".json",PINS[0])
    witness=verify_cycle(st,r)
    parent=gh_read(f"repos/{ROOT}/actions/runs/{PARENTS[0]}")
    require(parent and parent["conclusion"]=="success" and parent["head_sha"]==r["source_sha"],"CONDUCTOR_PARENT_RUN")
    pol=load(a.conductor/"demiurge/JANUS_CONDUCTOR_POLICY.json")
    lp=load(a.conductor/"demiurge/DEMIURGE_LAUNCHER_POLICY.json")
    validate_policy(pol)
    require(canonical_sha(pol)==r["policy_sha256"] and canonical_sha(lp)==r["launcher_policy_sha256"] and preflight(PROMOTED)==r["native_checkpoint_sha256"],"CONDUCTOR_POLICY")
    d=r["decisions"][1];history=r["child_runs"][:1];used={history[0]["workflow"]}
    active=[{"path":".github/workflows/"+x["workflow"],"state":x["state"]} for x in r["startup_inventory"]]
    candidates=admitted_buttons(pol,lp,a.conductor/".github/workflows",active,d["current_phase"],used,1)
    candidates=[c for c in candidates if c["workflow"]==pol["startup_sequence"][1]]
    require(len(candidates)==d["candidate_count"]==1,"CONDUCTOR_ADMISSION")
    prompt=decision_prompt(source_sha=r["source_sha"],current_phase=d["current_phase"],step_count=1,history=history,signals=d["signals"],candidates=candidates)
    require(mass.sha(prompt.encode())==d["prompt_sha256"],"CONDUCTOR_PROMPT")
    selected,_=native_select(PROMOTED,prompt,candidates,current_phase=d["current_phase"],history=history,policy=pol)
    require({k:selected[k] for k in ("kind","phase","workflow")}==d["chosen"] and selected["phase"]=="THINK","CONDUCTOR_CHOICE")
    packs={x["id"]:x for x in mass.C["manifest"]["keymaster_contributors"]};ids=list(m["entries"])
    require(len(ids)==17 and len(packs)==8,"COHORT")
    specs=[]
    for i,aid in enumerate(ids):
        e=m["entries"][aid]
        p=a.archive/e["path"];model,_=mass.load_checkpoint(p,expected_sha256=e["sha256"])
        require(mass.tensorhash(model)==e["tensor_sha256"],"HISTORICAL_TENSOR");del model
        matches=[k for k in packs if k in aid];k=matches[0] if matches else list(packs)[i%len(packs)]
        specs.append({"agent_id":aid,"parent_path":str((p if e["native_gate"] else PROMOTED).resolve()),
            "parent_sha":e["sha256"] if e["native_gate"] else m["parent_checkpoint_sha256"],
            "pack_id":k,"pack_sha":packs[k]["training_pack_sha256"],"source_sha":packs[k]["head_sha"],"biography_sha256":e["biography_sha256"]})
    tiers=[n for _,phase,n in trajectory(tiers=(4,8,17),cycles=1) if phase=="EXPAND"]
    require(tiers==[4,8,17],"SPAWNCH")
    plan=seal({"schema":"janus.kenshi.r2b.plan.v1","run_id":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"head":os.environ["GITHUB_SHA"],
        "source_digest":mass.C["manifest"]["source_digest"],"corpus_manifest_sha256":h(a.corpus/"corpus_manifest.json"),"holdout_sha256":h(a.corpus/"holdout.txt"),"archive_manifest_sha256":h(a.archive/"manifest.json"),
        "conductor_witness":witness,"conductor_selected":d["chosen"],"specs":specs,"tiers":tiers,"steps":mass.STEPS,
        "scope":"Historical 17 resident neural candidate tasks on real source packs, CONDUCTOR historical replay not live dispatch; fixed 4/8/17 partition; full warm parent cache vs demand-loaded parent cache. No extra dummy work.","paid_calls":0})
    save(a.out/"plan.json",plan);print("KENSHI_R2B_PLAN",plan["sha256"],flush=True)
def arm(a,mode):
    _,Runtime=bind(a);plan=load(a.out/"plan.json")
    require(verified(plan) and plan["run_id"]==os.environ["GITHUB_RUN_ID"] and plan["attempt"]==os.environ["GITHUB_RUN_ATTEMPT"] and plan["head"]==os.environ["GITHUB_SHA"],"PLAN")
    require(plan["corpus_manifest_sha256"]==h(a.corpus/"corpus_manifest.json") and plan["holdout_sha256"]==h(a.corpus/"holdout.txt") and plan["archive_manifest_sha256"]==h(a.archive/"manifest.json"),"INPUT_DRIFT")
    mass.init_worker(str(a.corpus),str(a.archive))
    specs=plan["specs"];swarm=Runtime()
    for s in specs:swarm.register_agent(s["agent_id"],"HISTORICAL_NEURAL_RESEARCH",lineage_id="JANUS:"+s["agent_id"],local_state={"parent_sha":s["parent_sha"],"biography_sha256":s["biography_sha256"]})
    rows=[];events=[];peaks=[];start=time.monotonic();cpu=time.process_time()
    if mode=="always_active":
        for s in specs:mass.parent_model(s)
    peaks.append(mass.rss());previous=0;cache_max=len(mass.C["cache"])
    for n in plan["tiers"]:
        for i in range(previous,n):
            s=specs[i];aid=s["agent_id"];sender=next(t["agent_id"] for t in specs if t["agent_id"]!=aid)
            lease=swarm.blackboard.claim_lease(aid,"native-pack:"+aid,now_turn=i,ttl_turns=1)
            ev=swarm.handoff(sender,[aid],{"pack_sha256":s["pack_sha"],"source_sha":s["source_sha"],"parent_sha":s["parent_sha"]},parent_event_ids=[lease.event_id])
            require(any(x["event_id"]==ev.event_id for x in swarm.blackboard.inbox(aid)),"HANDOFF")
            r=mass.work(s);cache_max=max(cache_max,len(mass.C["cache"]))
            require(r["agent_id"]==aid and r["parent_sha"]==s["parent_sha"] and r["pack_sha"]==s["pack_sha"],"ROUTE")
            row=mass.core(r);rows.append(row)
            swarm.commit_turn(aid,{"adapter_sha256":r["adapter_sha256"],"parent_sha":r["parent_sha"],"gs":None},trigger_event_ids=[ev.event_id],promoted=False,outcome="RESEARCH_CANDIDATE_HELD")
            if mode=="adaptive" and not any(t["parent_sha"]==s["parent_sha"] for t in specs[i+1:]):
                mass.C["cache"].pop(s["parent_sha"],None)
                swarm.blackboard.sync_local_state(aid,{"residency":"BACKGROUND","adapter_sha256":r["adapter_sha256"]})
            peaks.append(mass.rss())
            require(time.monotonic()-start<900,"WALL_GUARD")
        events.append({"tier":n,"tasks_completed":len(rows),"resident_parent_cache":len(mass.C["cache"]),"rss_kib":mass.rss()});previous=n
    swarm.validate();swarm.save(a.out/(mode+"-swarm.json"))
    require(set(swarm.blackboard.agents)=={s["agent_id"] for s in specs},"IDENTITY")
    report=seal({"mode":mode,"plan_sha256":plan["sha256"],"rows":rows,"tiers":events,"cached_parent_peak":cache_max,
       "sampled_peak_rss_kib":max(peaks),"process_peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
       "seconds":time.monotonic()-start,"cpu_seconds":time.process_time()-cpu,"identity_count":len(swarm.blackboard.agents),"events":len(swarm.blackboard.events),
       "parent_checkpoint_unchanged":preflight(PROMOTED)==load(a.archive/"manifest.json")["parent_checkpoint_sha256"]})
    save(a.out/(mode+".json"),report);print("KENSHI_R2B_ARM",mode,len(rows),report["seconds"],report["cpu_seconds"],report["cached_parent_peak"],flush=True)
def compare(a):
    p=load(a.out/"plan.json");x=load(a.out/"always_active.json");y=load(a.out/"adaptive.json")
    require(all(verified(z) for z in (p,x,y)) and x["plan_sha256"]==y["plan_sha256"]==p["sha256"],"PAIR")
    require(x["rows"]==y["rows"] and x["identity_count"]==y["identity_count"]==17 and x["parent_checkpoint_unchanged"] and y["parent_checkpoint_unchanged"],"TASK_OR_WEIGHT_PARITY")
    def metrics(z):return {k:z[k] for k in ("seconds","cpu_seconds","cached_parent_peak","sampled_peak_rss_kib","process_peak_rss_kib","identity_count","events")}
    r=seal({"status":"MATCHED_NATIVE_TASK_PARITY_OBSERVED__INDEPENDENT_EXAM_HOLD","plan_sha256":p["sha256"],"arm_sha256":[x["sha256"],y["sha256"]],"matched_agents":17,"matched_gradient_steps":17*p["steps"],"native_gate_pass":sum(t["native_gate"]["promote"] for t in x["rows"]),
        "always_active":metrics(x),"adaptive":metrics(y),"cpu_saving_fraction":1-y["cpu_seconds"]/x["cpu_seconds"],"peak_rss_saving_fraction":1-y["process_peak_rss_kib"]/x["process_peak_rss_kib"],
        "scope":"Single order, single runner, equal tasks; residency not continuous full-world simulation. No live production dispatch, no new births, no independent exam. CPU and memory improvements not presumed.","paid_calls":0,"gs_delta":0,"production_promoted":False})
    save(a.out/"result.json",r);print("KENSHI_R2B_RESULT",json.dumps(r),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("command",choices=["prepare","always_active","adaptive","compare"])
    for k in ("corpus","archive","spawnch","swarm","conductor","out"):p.add_argument("--"+k,type=pathlib.Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.command=="prepare":prepare(a)
    elif a.command=="compare":compare(a)
    else:arm(a,a.command)
if __name__=="__main__":main()
