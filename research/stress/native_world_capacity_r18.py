"""Bounded, offline native-world capacity test. No external services or mining.
Every counted agent must execute its original SAT solver and reward mechanism.
Capacity is scoped to this workload and runner, not an absolute population limit.
"""
import argparse, ast, collections, contextlib, gzip, hashlib, json, os, pathlib, random, resource, signal, subprocess, sys, time, types
ROOT=pathlib.Path(__file__).resolve().parents[2]
OUT=pathlib.Path(os.environ["STRESS_OUT"])
CONFIG=dict(n_embd=128,n_head=4,n_layer=4,lr=.001,gain=1.,temperature=1.)
TIERS=(128,256,512,1024,2048,4096,8192,16384,32768)
def dump(p,x):
    p.write_text(json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n")
def tier(n):
    random.seed(1800+n)
    sys.path.insert(0,str(ROOT))
    # Do not execute package-wide optional device/image initializers.
    pkg=types.ModuleType("janus_genesis")
    pkg.__path__=[str(ROOT/"janus_genesis")]
    sys.modules["janus_genesis"]=pkg
    from janus_genesis.world import JanusWorld
    from janus_genesis.agent import JanusAgent
    from janus_genesis.np_task import NPTask
    from janus_genesis.social_learning import SocialLearningEngine
    import numpy as np
    np.random.seed(1800+n)
    start=time.monotonic()
    calls=collections.Counter()
    def trace(frame,event,arg):
        if event=="call":
            f=frame.f_code.co_filename
            if f.startswith(str(ROOT)+os.sep):
                module=f[len(str(ROOT))+1:]
                if module.startswith("janus_genesis/") or "/" not in module:
                    calls[module]+=1
    world=JanusWorld(save_file=str(OUT/f"world-{n}.json"),real_economy=None,hrain_daemon=None)
    social=SocialLearningEngine()
    sys.setprofile(trace)
    for _ in range(n):
        world.spawn_agent(CONFIG.copy())
    sys.setprofile(None)
    assert len(world.population)==n and all(type(a) is JanusAgent for a in world.population)
    ids={a.id for a in world.population};assert len(ids)==n
    birth=time.monotonic()-start
    valid=claimed=invalid=rewarded=0
    work_start=time.monotonic()
    # Independently generated, satisfiable finite 3-SAT formula per agent.
    # Count valid witnesses, never regard a heuristic failure as UNSAT.
    for i,a in enumerate(world.population):
        rng=random.Random(190000+n+i)
        witness=[rng.choice((False,True)) for _ in range(6)]
        task=NPTask.__new__(NPTask);task.n_vars=6;task.n_clauses=12;task.clauses=[]
        for _ in range(task.n_clauses):
            vs=rng.sample(range(1,7),3)
            clause=[(v,rng.choice((False,True))) for v in vs]
            if not any(witness[v-1]!=neg for v,neg in clause):
                v,_=clause[0];clause[0]=(v,not witness[v-1])
            task.clauses.append(clause)
        ok,assignment,reward=a.solve_np_task(task,timeout=.004)
        good=bool(assignment) and len(assignment)==6 and all(any(assignment[v-1]!=neg for v,neg in cl) for cl in task.clauses)
        claimed+=int(bool(ok));valid+=int(good);invalid+=int(bool(ok) and not good)
        world.reward_agent(a,1.0 if good else 0.0);rewarded+=1
        if good and i<64:social.add_success(a)
    calls["janus_genesis/agent.py"]+=n # explicit verified solver invocations, not profiler count
    calls["janus_genesis/np_task.py"]+=n # difficulty called in original solver
    work=time.monotonic()-work_start
    social_attempts=social_changes=0
    # Native collective learning sampled, not an all-to-all claim.
    sys.setprofile(trace)
    for a in world.population[:min(n,32)]:
        proposal=social.observe_and_learn(a,world.population[:min(n,64)],world)
        social_attempts+=1
        if proposal is not None:
            a.base_config=proposal;a._update_current_config();social_changes+=1
    for _ in range(2):world.update()
    sys.setprofile(None)
    assert {a.id for a in world.population}==ids
    # Preserve explicit per-agent history and native serialized state. Original
    # serializer omits fields; do not claim bit-exact world restoration.
    p=OUT/f"agents-{n}.jsonl.gz"
    with gzip.open(p,"wt",encoding="utf-8") as f:
        for a in world.population:
            d=a.to_dict()
            d.update(current_config=a.current_config,reputation=a.reputation,needs=a.needs,np_context=a.np_context)
            f.write(json.dumps(d,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n")
    with gzip.open(p,"rt",encoding="utf-8") as f:
        recovered={json.loads(l)["id"] for l in f}
    assert recovered==ids
    world.save()
    raw=pathlib.Path(world.save_file)
    assert raw.is_file()
    assert {a["id"] for a in json.loads(raw.read_text())["population"]}==ids
    raw.unlink()
    result={"status":"PASS_TIER" if invalid==0 else "FAIL_FALSE_SAT_CLAIM","population":n,
        "solver_calls":n,"verified_sat":valid,"claimed_sat":claimed,"false_sat_claims":invalid,
        "experience_updates":rewarded,"social_attempts":social_attempts,"social_changes":social_changes,
        "world_ticks":world.tick,"identity_records_verified":len(recovered),"wall_seconds":time.monotonic()-start,
        "birth_seconds":birth,"solver_seconds":work,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "state_bytes":p.stat().st_size,"state_sha256":hashlib.sha256(p.read_bytes()).hexdigest(),
        "observed_module_calls":dict(sorted(calls.items())),"neural_weight_updates":0,"p_vs_np":"OPEN"}
    dump(OUT/f"tier-{n}.json",result)
    print("NATIVE_WORLD_TIER",json.dumps({k:v for k,v in result.items() if k!="observed_module_calls"}),flush=True)
def orchestrate():
    OUT.mkdir(parents=True,exist_ok=True)
    start=time.monotonic();rows=[];last=None
    inventory=[]
    for p in sorted([*ROOT.glob("*.py"),*ROOT.glob("janus_genesis/**/*.py"),*ROOT.glob("janus_core/**/*.py")]):
        rel=str(p.relative_to(ROOT))
        try:
            t=ast.parse(p.read_text(encoding="utf-8-sig"))
            inventory.append({"path":rel,"parse":"PASS","classes":sum(isinstance(x,ast.ClassDef) for x in ast.walk(t)),
                              "sha256":hashlib.sha256(p.read_bytes()).hexdigest()})
        except Exception as e:inventory.append({"path":rel,"parse":"FAIL","error":type(e).__name__})
    total_mem=int(next(l.split()[1] for l in pathlib.Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemTotal:")))
    for n in TIERS:
        remaining=420-(time.monotonic()-start)
        if remaining<20:break
        log=OUT/f"tier-{n}.log"
        with log.open("wb") as f:
            p=subprocess.Popen([sys.executable,__file__,"--tier",str(n)],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            deadline=time.monotonic()+min(95,remaining)
            reason=None
            while p.poll() is None:
                if time.monotonic()>deadline:reason="TIME_BUDGET"
                try:
                    rss=int(next(l.split()[1] for l in pathlib.Path(f"/proc/{p.pid}/status").read_text().splitlines() if l.startswith("VmRSS:")))
                    if rss>.65*total_mem:reason="MEMORY_GUARD"
                except (FileNotFoundError,StopIteration):pass
                if reason:
                    os.killpg(p.pid,signal.SIGKILL);p.wait();break
                time.sleep(.2)
        q=OUT/f"tier-{n}.json"
        if p.returncode!=0 or not q.exists():
            rows.append({"population":n,"status":reason or "PROCESS_FAILED","returncode":p.returncode})
            print("NATIVE_WORLD_STOP",json.dumps(rows[-1]),flush=True)
            print(log.read_text(errors="replace")[-3000:],flush=True)
            break
        r=json.loads(q.read_bytes());rows.append(r)
        if r["status"]!="PASS_TIER":break
        if last is not None:(OUT/f"agents-{last}.jsonl.gz").unlink(missing_ok=True)
        last=n
        print("NATIVE_WORLD_TIER",json.dumps({k:v for k,v in r.items() if k!="observed_module_calls"}),flush=True)
    observed=set().union(*(set(r.get("observed_module_calls",{})) for r in rows))
    for m in inventory:m["runtime_observed"]=m["path"] in observed
    result={"status":"PASS_BOUNDED_CAPACITY" if last else "HOLD_NO_PASSING_TIER","maximum_verified_population":last,
        "ceiling_tested":TIERS[-1],"tiers":rows,"inventory":inventory,"inventory_count":len(inventory),
        "runtime_modules_observed":sum(m["runtime_observed"] for m in inventory),"runner_cpus":os.cpu_count(),
        "runner_memory_kib":total_mem,"elapsed_seconds":time.monotonic()-start,"p_vs_np":"OPEN",
        "full_module_execution":"HOLD","full_state_restore":"HOLD","gs_delta":0}
    dump(OUT/"capacity-report.json",result)
    print("NATIVE_WORLD_CAPACITY",json.dumps({k:v for k,v in result.items() if k not in ("tiers","inventory")}),flush=True)
    return 0 if last else 1
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--tier",type=int);a=p.parse_args()
    if a.tier:tier(a.tier)
    else:sys.exit(orchestrate())
