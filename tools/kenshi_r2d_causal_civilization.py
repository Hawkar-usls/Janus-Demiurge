"""KENSHI R2D: causal world research extension, real R2B evidence -> native peer tasks.
No live production world mutation, no new identities, no self-granted scientific authority.
The original WorldMemory and EventBus are used; the resident world is a research projection.
"""
import argparse, json, os, pathlib, sys, time, types, resource
from tools import mass_entity_r12_neural_swarm as mass
from janus_model.extensions.temporal_address import seal, verified
from janus_model.extensions.native_continuity import atomic
from janus_model.checkpoint_admission import PROMOTED, preflight
R2B="5872f3ee4dd77a4531daee0ea225f931dd4455b444a0df680bf5f8e4480e5e33"
PLAN="8323dc0c0bea9b0a52ed00beaff2936cc034caa73c59cafb758fa2406edb4c23"
ARCHIVE="1bf4ef9975ad038966ee7719188e73cb6d259f815b91b2fcb2fdc85fa2750054"
SOURCE="996222e10ac7817e5580c8365d334de9722cc6ef"
REPO="Hawkar-usls/Janus-Demiurge"
def req(ok,msg):
    if not ok:raise RuntimeError(msg)
def load(p):return json.loads(p.read_bytes())
def sha(x):return mass.sha(mass.canonical(x))
def write(p,x):atomic(p,mass.canonical(x)+b"\n")
def h(p):return mass.sha(p.read_bytes())
def bind(a):
    sys.path.insert(0,str(a.swarm.resolve()/"tools"))
    from kenshi_swarm_runtime import KenshiSpiralSwarmRuntime
    sys.path.insert(0,str(a.genesis.resolve()))
    pkg=types.ModuleType("janus_genesis");pkg.__path__=[str(a.genesis.resolve()/"janus_genesis")];sys.modules["janus_genesis"]=pkg
    from janus_genesis.event_bus import EventBus
    from world_memory import WorldMemory
    return KenshiSpiralSwarmRuntime,EventBus,WorldMemory
def inputs(a):
    req(os.getenv("GITHUB_ACTIONS")=="true" and os.getenv("GITHUB_REPOSITORY")==REPO,"RUNNER")
    from daddy_keymaster import broker
    key=broker.check_policy(broker.load(pathlib.Path("daddy_keymaster/POLICY.json")))
    req(key["paid_resources"] is False and key["providers"]["github_actions"]["free_only"] is True,"KEY")
    p=load(a.evidence/"plan.json");r=load(a.evidence/"result.json")
    x=load(a.evidence/"always_active.json");y=load(a.evidence/"adaptive.json")
    req(all(verified(z) for z in (p,r,x,y)) and r["sha256"]==R2B and p["sha256"]==PLAN,"SEALED_SOURCE")
    req(p["run_id"]=="48513131540" and p["attempt"]=="1" and p["head"]=="70d6e326ecce83c2af12002cc6efba9dece9f815","RUN_PIN")
    req(r["arm_sha256"]==[x["sha256"],y["sha256"]] and x["rows"]==y["rows"] and len(x["rows"])==17 and r["native_gate_pass"]==0,"SOURCE_PARITY")
    req(x["plan_sha256"]==y["plan_sha256"]==r["plan_sha256"]==PLAN,"SOURCE_PLAN")
    m=load(a.archive/"manifest.json")
    req(m["manifest_sha256"]==sha({k:v for k,v in m.items() if k!="manifest_sha256"})==ARCHIVE and preflight(PROMOTED)==m["parent_checkpoint_sha256"],"ARCHIVE")
    mass.init_worker(str(a.corpus),str(a.archive))
    req(mass.C["manifest"]["source_digest"]==p["source_digest"] and h(a.corpus/"holdout.txt")==p["holdout_sha256"],"CORPUS")
    specs={s["agent_id"]:s for s in p["specs"]};rows={s["agent_id"]:s for s in x["rows"]}
    req(set(specs)==set(rows)==set(m["entries"]) and len(rows)==17,"IDENTITIES")
    packs={s["id"]:s for s in mass.C["manifest"]["keymaster_contributors"]}
    for aid,s in specs.items():
        e=m["entries"][aid];v=rows[aid]
        req(s["parent_sha"]==v["parent_sha"]==(e["sha256"] if e["native_gate"] else m["parent_checkpoint_sha256"]) and s["biography_sha256"]==e["biography_sha256"],"LINEAGE")
        req(s["pack_sha"]==v["pack_sha"]==packs[s["pack_id"]]["training_pack_sha256"] and s["source_sha"]==packs[s["pack_id"]]["head_sha"],"PACK")
        req(sha(v["adapter"])==v["adapter_sha256"] and not v["native_gate"]["promote"] and v["gs"] is None,"REJECTED_CANDIDATE")
    return p,r,m,specs,rows,packs
def prepare(a):
    p,r,m,specs,rows,packs=inputs(a)
    # All negative outcomes enter the world; one follow-up per distinct source pack.
    # Recipients selected deterministically from historical residents, not new births.
    tasks=[];used=set()
    for pack in sorted({v["pack_id"] for v in specs.values()}):
        src=next(k for k in sorted(rows) if specs[k]["pack_id"]==pack)
        peer=next(k for k in sorted(rows) if k!=src and k not in used)
        used.add(peer)
        tasks.append({"task_id":sha({"parent":R2B,"source":src,"peer":peer,"pack":pack}),"source_agent":src,"peer":peer,"pack":pack,"pack_sha":packs[pack]["training_pack_sha256"],
            "source_adapter_sha":rows[src]["adapter_sha256"],"peer_parent_sha":specs[peer]["parent_sha"],"source_sha":packs[pack]["head_sha"]})
    req(1<=len(tasks)<=8 and len(tasks)==len({v["pack_id"] for v in specs.values()}),"TASK_COVERAGE")
    plan=seal({"schema":"janus.kenshi.r2d.plan.v1","run":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"head":os.environ["GITHUB_SHA"],
        "source_result_sha256":R2B,"source_plan_sha256":PLAN,"archive_manifest_sha256":ARCHIVE,"corpus_source_digest":p["source_digest"],
        "source_rows_sha256":sha(rows),"tasks":tasks,"residents":sorted(rows),"gradient_steps_per_task":mass.STEPS,
        "scope":"bounded native peer training on real source packs, derived from prior rejected candidates; no claim of peer choice or comparison of causal scheduling benefit",
        "paid_calls":0,"authority_delta":0})
    write(a.out/"plan.json",plan);print("KENSHI_R2D_PLAN",plan["sha256"],flush=True)
class World:
    def __init__(self,EventBus,WorldMemory,residents,mode):
        self.bus=EventBus();self.memory=WorldMemory();self.mode=mode
        self.state={"residents":residents,"sectors":{},"tasks":{},"seen":[],"version":0}
        self.journal=[];self.audit=[]
        self.bus.subscribe("research_outcome",self.on_outcome)
        self.bus.subscribe("peer_result",self.on_peer)
    def event(self,kind,payload,fn):
        before=sha(self.state);eid=sha({"kind":kind,"payload":payload})
        if eid in self.state["seen"]:return False
        fn();self.state["seen"].append(eid);self.state["version"]+=1
        after=sha(self.state)
        e={"kind":kind,"event_id":eid,"payload":payload,"before":before,"after":after,"parent":self.journal[-1]["sha256"] if self.journal else "0"*64}
        e["sha256"]=sha(e);self.journal.append(e);self.memory.record(kind,e);return True
    def on_outcome(self,source,pack,adapter_sha,gate,source_result,task):
        req(source in self.state["residents"] and source_result==R2B,"SOURCE")
        if gate is not False:
            self.audit.append({"status":"HOLD_UNKNOWN_OR_UNSUPPORTED","source":source});return
        def change():
            sector=self.state["sectors"].setdefault(pack,{"failed_candidates":[],"review_results":[],"status":"REVIEW_REQUIRED"})
            sector["failed_candidates"].append({"agent":source,"adapter_sha":adapter_sha})
            if task and self.mode=="reactive":
                req(task["source_agent"]==source and task["pack"]==pack and task["source_adapter_sha"]==adapter_sha,"TASK_BIND")
                k=task["task_id"];req(k not in self.state["tasks"],"DUPLICATE_TASK")
                self.state["tasks"][k]={"spec":task,"status":"READY","trigger_sha256":source_result}
        self.event("research_outcome",{"source":source,"pack":pack,"adapter_sha":adapter_sha,"gate":gate,"source_result":source_result,"task_id":task["task_id"] if task else None},change)
    def on_peer(self,task_id,receipt):
        task=self.state["tasks"].get(task_id);req(task is not None,"TASK_MISSING")
        spec=task["spec"];req(receipt["agent_id"]==spec["peer"] and receipt["pack_sha"]==spec["pack_sha"] and receipt["parent_sha"]==spec["peer_parent_sha"],"PEER_BIND")
        req(type(receipt["native_gate"]["promote"]) is bool and sha(receipt["adapter"])==receipt["adapter_sha256"],"PEER_RECEIPT")
        def change():
            req(task["status"]=="READY","TASK_STATE")
            task.update(status="COMPLETED_HELD",receipt_sha256=sha(receipt))
            sector=self.state["sectors"][spec["pack"]]
            sector["review_results"].append({"agent":spec["peer"],"receipt_sha256":sha(receipt),"gate":receipt["native_gate"]["promote"]})
            sector["status"]="CANDIDATE_REVIEW_REQUIRED" if receipt["native_gate"]["promote"] else "RESEARCH_NEGATIVE_RETAINED"
        self.event("peer_result",{"task_id":task_id,"receipt_sha256":sha(receipt)},change)
def run(a):
    p,r,m,specs,rows,packs=inputs(a);plan=load(a.out/"plan.json")
    req(verified(plan) and plan["run"]==os.environ["GITHUB_RUN_ID"] and plan["attempt"]==os.environ["GITHUB_RUN_ATTEMPT"] and plan["head"]==os.environ["GITHUB_SHA"] and plan["source_rows_sha256"]==sha(rows),"PRECOMMIT")
    Runtime,Bus,Memory=bind(a)
    residents={k:{"lineage":"JANUS:"+k,"historical_biography_sha256":specs[k]["biography_sha256"],"parent_sha":specs[k]["parent_sha"],"gs":None} for k in sorted(rows)}
    reactive=World(Bus,Memory,residents,"reactive");static=World(Bus,Memory,residents,"static")
    swarm=Runtime()
    for aid in residents:swarm.register_agent(aid,"HISTORICAL_NEURAL_RESIDENT",lineage_id=residents[aid]["lineage"],local_state=residents[aid])
    tasks={t["source_agent"]:t for t in plan["tasks"]};triggers={}
    start=time.monotonic();cpu=time.process_time()
    for aid,v in sorted(rows.items()):
        pack=specs[aid]["pack_id"]
        args=dict(source=aid,pack=pack,adapter_sha=v["adapter_sha256"],gate=v["native_gate"]["promote"],source_result=R2B,task=tasks.get(aid))
        reactive.bus.emit("research_outcome",**args);static.bus.emit("research_outcome",**args)
        ev=swarm.emit(aid,"OBSERVATION",{"source_result_sha256":R2B,"adapter_sha256":v["adapter_sha256"],"native_gate":False,"not_empirical_truth":True},source_bound=True)
        triggers[aid]=ev.event_id
        # Replayed source events must not mutate the world or enqueue twice.
        before=sha(reactive.state);reactive.bus.emit("research_outcome",**args);req(sha(reactive.state)==before,"REPLAY")
    n=len(plan["tasks"]);req(len(reactive.state["tasks"])==n and not static.state["tasks"] and len(reactive.state["sectors"])==n,"CAUSAL_TASK_OPEN")
    # UNKNOWN never satisfies a negative outcome rule.
    z=sha(reactive.state);reactive.bus.emit("research_outcome",source=next(iter(rows)),pack=next(iter(packs)),adapter_sha="0"*64,gate=None,source_result=R2B,task=None)
    req(sha(reactive.state)==z and len(reactive.audit)==1,"UNKNOWN")
    followups=[]
    for i,(tid,t) in enumerate(sorted(reactive.state["tasks"].items())):
        s=t["spec"];aid=s["peer"];e=m["entries"][aid]
        pp=a.archive/e["path"] if e["native_gate"] else PROMOTED
        lease=swarm.blackboard.claim_lease(aid,tid,now_turn=i,ttl_turns=1)
        ev=swarm.handoff(s["source_agent"],[aid],{"task_id":tid,"pack_sha256":s["pack_sha"],"source_result_sha256":R2B,"source_adapter_sha256":s["source_adapter_sha"]},parent_event_ids=[triggers[s["source_agent"]],lease.event_id])
        req(any(x["event_id"]==ev.event_id for x in swarm.blackboard.inbox(aid)),"DELIVERY")
        v=mass.core(mass.work({"agent_id":aid,"parent_path":str(pp.resolve()),"parent_sha":s["peer_parent_sha"],"pack_id":s["pack"],"pack_sha":s["pack_sha"]}))
        reactive.bus.emit("peer_result",task_id=tid,receipt=v)
        prior=sha(reactive.state);reactive.bus.emit("peer_result",task_id=tid,receipt=v);req(sha(reactive.state)==prior,"RESULT_REPLAY")
        swarm.commit_turn(aid,{"task_id":tid,"adapter_sha256":v["adapter_sha256"],"parent_sha":v["parent_sha"],"gs":None},trigger_event_ids=[ev.event_id],promoted=False,outcome="RESEARCH_CANDIDATE_HELD")
        write(a.out/"followups"/(tid+".json"),v);followups.append({"task_id":tid,"agent":aid,"receipt_sha256":sha(v),"gate":v["native_gate"]["promote"],"steps":v["train_steps"]})
        mass.C["cache"].clear()
        req(time.monotonic()-start<600,"TIME_GUARD")
    swarm.validate();swarm.save(a.out/"swarm.json")
    req(reactive.state["residents"]==static.state["residents"]==residents and set(swarm.blackboard.agents)==set(residents),"IDENTITY")
    req(all(x["status"]=="COMPLETED_HELD" for x in reactive.state["tasks"].values()),"COMPLETION")
    req(len(reactive.memory.events)==len(reactive.journal)==17+n and len(static.memory.events)==17,"WORLD_MEMORY")
    for w in (reactive,static):
        prev="0"*64
        for i,e in enumerate(w.journal):
            req(e["parent"]==prev and sha({k:v for k,v in e.items() if k!="sha256"})==e["sha256"],"CHAIN")
            if i:req(e["before"]==w.journal[i-1]["after"],"STATE_CHAIN")
            prev=e["sha256"]
        req(w.journal[-1]["after"]==sha(w.state),"WORLD_TAIL")
        write(a.out/(w.mode+"-world.json"),{"state":w.state,"journal":w.journal,"native_world_memory":w.memory.events,"audit":w.audit})
    req(preflight(PROMOTED)==m["parent_checkpoint_sha256"],"PARENT_UNCHANGED")
    result=seal({"status":"CAUSAL_RESEARCH_WORLD_TASK_LOOP_OBSERVED__INDEPENDENT_EXAM_HOLD","plan_sha256":plan["sha256"],"historical_residents":17,"source_negative_results":17,
        "static_new_tasks":0,"reactive_new_tasks":n,"actual_completed_peer_tasks":len(followups),"gradient_steps":sum(v["steps"] for v in followups),"native_gate_pass":sum(v["gate"] for v in followups),
        "followups":followups,"reactive_world_sha256":sha(reactive.state),"static_world_sha256":sha(static.state),"reactive_world_events":17+n,"static_world_events":17,"identity_parity":True,"replay_rejected":17+n,"unknown_held":1,
        "cpu_seconds":time.process_time()-cpu,"wall_seconds":time.monotonic()-start,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "scope":"Original Genesis EventBus and WorldMemory with new research-world state projection, original Kenshi runtime and actual historical neural workers. Static control is scheduling-only, not equal compute; not full JanusWorld population or live browser world; no promotion or independent witness.",
        "paid_calls":0,"gs_delta":0,"production_promoted":False})
    write(a.out/"result.json",result);print("KENSHI_R2D_RESULT",json.dumps(result),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("command",choices=["prepare","run"])
    for k in ("evidence","archive","corpus","swarm","genesis","out"):p.add_argument("--"+k,type=pathlib.Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.command=="prepare":prepare(a)
    else:run(a)
if __name__=="__main__":main()
