"""R1.8 native world activity audit. All actions have scope and provenance.
No device access, real economy, external dispatch, or paid providers.
Coverage means observed function call, not proof of all module capabilities."""
import ast, collections, gzip, hashlib, json, os, pathlib, random, resource, sys, time, types
ROOT=pathlib.Path(__file__).resolve().parents[2]
OUT=pathlib.Path(os.environ["STRESS_OUT"])
CONFIG=dict(n_embd=128,n_head=4,n_layer=4,lr=.001,gain=1.,temperature=1.)
N=4096
TICKS=10
def canon(d):return json.dumps(d,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
def sha(d):return hashlib.sha256(canon(d)).hexdigest()
def state(a):
    return {"id":a.id,"level":a.level,"xp":a.exp,"score":a.score,"gold":a.gold,"faction":a.faction,
        "race":a.race,"class":a.agent_class,"profession":a.profession,"clan":a.clan,
        "belief":a.belief,"config":dict(a.current_config),"base_config":dict(a.base_config),
        "config_memory":len(a.config_memory),"hypotheses":len(a.hypotheses),"sat_memory":len(a.sat_memory),
        "needs":dict(a.needs),"disease":a.disease,"items":len(a.inventory.items)}
def main():
    OUT.mkdir(parents=True,exist_ok=True);start=time.monotonic();random.seed(1818)
    sys.path.insert(0,str(ROOT))
    pkg=types.ModuleType("janus_genesis");pkg.__path__=[str(ROOT/"janus_genesis")];sys.modules["janus_genesis"]=pkg
    from janus_genesis.world import JanusWorld
    from janus_genesis.agent import JanusAgent
    from janus_genesis.np_task import NPTask
    from janus_genesis.social_learning import SocialLearningEngine
    from janus_genesis.inventory import Item
    import numpy as np
    np.random.seed(1818)
    calls=collections.Counter();phase="INIT";seq=0;head="0"*64;tests=[];per_agent={};teachers={}
    def profiler(frame,event,arg):
        if event=="call":
            f=frame.f_code.co_filename
            if f.startswith(str(ROOT)+os.sep):
                rel=f[len(str(ROOT))+1:]
                if rel.startswith("janus_genesis/") or "/" not in rel:
                    calls[(phase,rel,frame.f_code.co_name)]+=1
    def guard():
        if time.monotonic()-start>110 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss>1024*1024:raise RuntimeError("bounded guard")
    def record(f,agent,operation,purpose,module,details):
        nonlocal seq,head
        seq+=1
        event={"seq":seq,"parent_sha256":head,"agent_id":agent,"phase":phase,"operation":operation,"purpose":purpose,
          "module":module,"elapsed_seconds":time.monotonic()-start,"details":details}
        head=sha(event);f.write(canon(dict(event,sha256=head)).decode()+"\n")
    sys.setprofile(profiler)
    world=JanusWorld(save_file=str(OUT/"world.json"),real_economy=None,hrain_daemon=None)
    social=SocialLearningEngine()
    sys.setprofile(None)
    # Explicitly disable chance-based raid/market in world ticks; exercise both separately.
    world.raid_chance_override=0.;world.market_chance_override=0.
    with gzip.open(OUT/"agent-events.jsonl.gz","wt",encoding="utf-8") as f:
        phase="BIRTH";sys.setprofile(profiler)
        for i in range(N):
            guard();a=world.spawn_agent(CONFIG.copy());per_agent[a.id]={"index":i,"before":state(a),"attempts":0,"solved":0,"reward_updates":0,"social_attempts":0,"social_changes":0}
            record(f,a.id,"BIRTH","initialize original world resident","janus_genesis/world.py",state(a))
        sys.setprofile(None)
        assert len(per_agent)==N and all(type(a) is JanusAgent for a in world.population)
        for round_id in range(2):
            phase=f"SAT_{round_id+1}"
            # Trace actual solver functions on first 32 only; count all verified invocations separately.
            for i,a in enumerate(world.population):
                guard();seed=18180000+round_id*N+i;rng=random.Random(seed)
                witness=[rng.choice((False,True)) for _ in range(6)]
                task=NPTask.__new__(NPTask);task.n_vars=6;task.n_clauses=12;task.clauses=[]
                for _ in range(12):
                    vs=rng.sample(range(1,7),3);cl=[(v,rng.choice((False,True))) for v in vs]
                    if not any(witness[v-1]!=neg for v,neg in cl):
                        v,_=cl[0];cl[0]=(v,not witness[v-1])
                    task.clauses.append(cl)
                before=state(a);t=time.monotonic()
                if i<32:sys.setprofile(profiler)
                ok,ans,_=a.solve_np_task(task,timeout=.004)
                elapsed=time.monotonic()-t;good=bool(ans) and len(ans)==6 and all(any(ans[v-1]!=neg for v,neg in cl) for cl in task.clauses)
                world.reward_agent(a,float(good));sys.setprofile(None)
                d=per_agent[a.id];d["attempts"]+=1;d["solved"]+=int(good);d["reward_updates"]+=1
                record(f,a.id,"SAT_AND_REWARD","verify finite planted SAT witness and acquire native configuration experience","janus_genesis/agent.py",{"seed":seed,"clauses":task.clauses,"assignment":ans,"claimed_sat":bool(ok),"verified_sat":good,"false_sat":bool(ok) and not good,"solver_seconds":elapsed,"before":before,"after":state(a)})
                if ok and not good:raise ValueError("false SAT")
                if good and i<64:social.add_success(a)
            phase=f"SOCIAL_{round_id+1}"
            old=social.select_with_trust
            def selected(a,others):
                target=old(a,others);teachers[a.id]=target.id if target is not None else None;return target
            social.select_with_trust=selected
            sys.setprofile(profiler)
            try:
                for a in world.population[:64]:
                    teachers.pop(a.id,None);before=state(a);p=social.observe_and_learn(a,world.population[:128],world)
                    d=per_agent[a.id];d["social_attempts"]+=1
                    if p is not None:a.base_config=p;a._update_current_config();d["social_changes"]+=1
                    record(f,a.id,"SOCIAL_LEARNING","test original peer selection and configuration transfer","janus_genesis/social_learning.py",{"teacher_id":teachers.get(a.id),"proposal_applied":p is not None,"before":before,"after":state(a),"tachyon_connected":False})
            finally:social.select_with_trust=old;sys.setprofile(None)
        phase="WORLD_TICKS"
        for _ in range(TICKS):
            guard();before={a.id:sha(state(a)) for a in world.population}
            sys.setprofile(profiler);world.update();sys.setprofile(None)
            assert set(before)=={a.id for a in world.population}
            for a in world.population:
                after=state(a);h=sha(after)
                if h!=before[a.id]:
                    record(f,a.id,"WORLD_STATE_CHANGE","observe native world tick effects; exact causal attribution not inferred","janus_genesis/world.py",{"tick":world.tick,"before_sha256":before[a.id],"after":after,"after_sha256":h})
            record(f,None,"WORLD_TICK","observe population, economy and cultural subsystems","janus_genesis/world.py",{"tick":world.tick,"population":len(world.population),"simulated_economy":world.economy.resources})
        phase="DIRECT_PROBES"
        # Direct, explicit simulated fixtures, not autonomous discoveries.
        def probe(name,module,fn):
            guard();sys.setprofile(profiler)
            try:detail=fn();status="OBSERVED"
            except Exception as e:detail={"error":type(e).__name__,"message":str(e)[:200]};status="ERROR"
            finally:sys.setprofile(None)
            tests.append({"name":name,"module":module,"status":status,"detail":detail})
            record(f,None,name,"exercise original compatible module on bounded synthetic fixture",module,tests[-1])
        def craft():
            a=world.population[0]
            for _ in range(2):a.add_item(Item("Entropy Stone",{"temperature":.01}))
            ok,msg,item=world.craft(a,["Entropy Stone","Entropy Stone"])
            return {"agent_id":a.id,"fixture_items_added":2,"success":bool(ok),"message":msg,"created":item.name if item else None}
        def raid():
            party=world.population[:16];boss=world.raids.random_boss()
            win,loot=world.raids.fight(party,boss)
            return {"participant_ids":[a.id for a in party],"boss":boss.name,"won":bool(win),"loot":loot,"scope":"direct raid result; no world reward mutation"}
        def economy():
            before=dict(world.economy.resources);reward=world.economy.reward();world.economy.apply_reward(reward)
            return {"before":before,"simulated_reward":reward,"after":dict(world.economy.resources)}
        probe("CRAFT_FIXTURE","janus_genesis/crafting.py",craft)
        probe("RAID_FIXTURE","janus_genesis/raids.py",raid)
        probe("ECONOMY_FIXTURE","janus_genesis/economy.py",economy)
        probe("MARKET_FIXTURE","janus_genesis/world.py",lambda: (world.market_event() or {"listings":len(world.market.listings),"transaction_history":len(world.market.transaction_history)}))
        phase="SAVE"
        sys.setprofile(profiler);world.save();sys.setprofile(None)
        raw=json.loads((OUT/"world.json").read_bytes());assert {a["id"] for a in raw["population"]}==set(per_agent)
        for a in world.population:
            d=per_agent[a.id];d["after"]=state(a);d["gs"]=None;d["task_success_rate"]=d["solved"]/d["attempts"]
            record(f,a.id,"FINAL_STATE","preserve observable experience and individual task score, not official GS","janus_genesis/agent.py",d)
    (OUT/"world.json").unlink()
    with gzip.open(OUT/"agent-biographies.jsonl.gz","wt",encoding="utf-8") as f:
        for k,d in per_agent.items():f.write(canon({"agent_id":k,**d}).decode()+"\n")
    inventory=[]
    for p in sorted([*ROOT.glob("*.py"),*ROOT.glob("janus_genesis/**/*.py"),*ROOT.glob("janus_core/**/*.py")]):
        rel=str(p.relative_to(ROOT));names=sorted({method for _,m,method in calls if m==rel})
        try:ast.parse(p.read_text(encoding="utf-8-sig"));syntax="PASS"
        except Exception:syntax="FAIL"
        inventory.append({"path":rel,"status":"CALL_OBSERVED" if names else "HOLD_UNEXERCISED","syntax":syntax,"methods":names,"observed_calls":sum(v for (_,m,_),v in calls.items() if m==rel)})
    report={"status":"PASS_NATIVE_ACTIVITY_REFERENCE","run_id":os.environ.get("GITHUB_RUN_ID"),"population":N,
      "attempts":sum(d["attempts"] for d in per_agent.values()),"verified_sat":sum(d["solved"] for d in per_agent.values()),
      "social_attempts":sum(d["social_attempts"] for d in per_agent.values()),"social_changes":sum(d["social_changes"] for d in per_agent.values()),
      "world_ticks":world.tick,"journal_events":seq,"journal_head":head,"module_inventory":len(inventory),
      "observed_modules":sum(m["status"]=="CALL_OBSERVED" for m in inventory),"direct_probes":tests,
      "elapsed_seconds":time.monotonic()-start,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
      "neural_weight_updates":0,"individual_gs":"UNKNOWN","production_admission":"HOLD","p_vs_np":"OPEN","gs_delta":0,
      "scope":"new isolated population; original world; detailed state-change journal; no live remote organ execution"}
    report["receipt_sha256"]=sha(report)
    (OUT/"report.json").write_bytes(canon(report))
    (OUT/"module-coverage.json").write_bytes(canon({"inventory":inventory,"calls":[{"phase":p,"module":m,"method":f,"count":v} for (p,m,f),v in sorted(calls.items())]}))
    print("SPAWNCH_R18_RESULT",json.dumps(report),flush=True)
    print("SPAWNCH_R18_MODULES",json.dumps([m for m in inventory if m["status"]=="CALL_OBSERVED"]),flush=True)
    # Public sample only; entire population available as artifact.
    print("SPAWNCH_R18_AGENT_SAMPLE",json.dumps(list(per_agent.values())[:3]),flush=True)
if __name__=="__main__":main()
