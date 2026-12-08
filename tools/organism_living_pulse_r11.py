"""Living pulse R1.1: live read-only snapshots, original BrainWave,
continuous within bounded hosted run, resumable JSONL and learned weights.
Missing organ telemetry is UNKNOWN, not fabricated health/activity."""
import copy,json,math,os,re,statistics,time
from datetime import datetime,timezone
from pathlib import Path
import organism_musical_pulse_r1 as r
from swarm_beatmaker_r37 import BrainWave,clip
from swarm_tachyon_conductor_r38 import Tachyon
from swarm_key_prime_evolution import digest

CATALOG="""INT WIS MEM SPD PRE LING ADAPT SYNC IMM ENG ESSENCE AURA AUTODIDACT TACHYON SAMURAI NIMB MEMORY_CORTEX I0 ROWAN GOLEM RUBICON TRINITY ARMOR_OF_GOD SNAP BEACON RETINA BEETLE CHRONOS VERSION_MEMORY CORTEX_ROUTER RELATIONAL_CORTEX LOGICAL_CORTEX LANGUAGE_RENDERER SEMANTIC_FUSION FATHER SON SPIRIT SOVEREIGN FLANDERS_HOUSE AI_QUEEN SUPREME AI_ACADEMY DIGIT_ADD DIGIT_SUB WORLD_MODEL SEMANTIC_CORTEX LANGUAGE_FOUNDATION JANUS_VOICE OMNI GENESIS HELIOS MARKET COSMOS ORION EYE TOPA SMOTRYASHCHIY FIRST_FOLLOWERS HRAIN APMA""".split()
EXTRA="BITMAKER SWARM DEMIURGE DEMI_HEAD KEY FLOW ANARCHY EGO CINEMA CAPSULE CAT_LOG MCP_CORE META_REGISTRY".split()
SLOTS=CATALOG+EXTRA
REPOS=("Janus-Demiurge","janus-lapis","Janus_Genesis","Janus-mcp-core","Janus_Cinema","Janus-Cosmos","janus-distributed-ai-swarm","The-Voice-of-Janus","Demi_Head","Janus-HELIOS","janus-meta-registry","TOPA","aura-oracle-tg","-Terminal-for-Janus","Janus","JANUS-MACHINE-MARKET")
OWNER="Hawkar-usls/"
SELF="JANUS living musical pulse R1.1"
def now():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def stamp(s):return r.epoch(s)
def restore_t(x):
    m=Tachyon()
    for k in ("w","history","pending","confidence","updates","lr","tick","errors"):
        if k in x:
            v=copy.deepcopy(x[k])
            if k in ("w","confidence","updates","lr","errors"):v={int(h):a for h,a in v.items()}
            setattr(m,k,v)
    return m
def restore_predictor(x):
    p=r.MusicPredictor()
    p.models={k:restore_t(x[k]) for k in r.CHANNELS}
    p.count=min(m.tick for m in p.models.values())
    # R1 stored exact horizon error histories, but not outer EMA; reconstruct
    # the same F1 aggregate on the aligned settlement history.
    es=[m.errors[1] for m in p.models.values()]
    p.mae=0.
    for vals in zip(*es):p.mae=.9*p.mae+.1*statistics.mean(v["error"] for v in vals)
    return p
def restore():
    cp=read("inherited/pulse-checkpoint.json")["closed"]
    report=read("inherited/pulse-report.json")
    rows=[json.loads(line) for line in Path("inherited/pulse-closed.jsonl").read_text().splitlines() if line]
    last="0"*64
    for i,row in enumerate(rows):
        a=dict(row);h=a.pop("receipt_sha256")
        assert a["seq"]==i and a["previous_sha256"]==last and digest(a)==h
        last=h
    assert last==report["arms"]["closed"]["final_receipt"] and len(rows)==report["arms"]["closed"]["events"]
    b=BrainWave();b.__dict__.update(copy.deepcopy(cp["brain"]))
    b.memory={int(k):tuple(v) for k,v in b.memory.items()}
    bit=restore_predictor(cp["bitmaker"]);tach=restore_predictor(cp["tachyon"])
    system={k:restore_t(dict(v,w=v["weights"])) for k,v in cp["system"].items()}
    # Do not settle historical-replay predictions against new live samples.
    for m in list(bit.models.values())+list(tach.models.values())+list(system.values()):m.boundary()
    bit.last=tach.last=None
    return b,bit,tach,system,last,len(rows)
def norm(s):return re.sub(r"[^a-z0-9]+"," ",s.lower()).strip()
ALIASES={k:(norm(k),) for k in SLOTS if len(k)>3}
ALIASES.update({"HRAIN":("hrain","h rain","inaihr"),"SNAP":("snap",),"KEY":("key federation","key resource","keymaster"),"I0":("i0",),"JANUS_VOICE":("janus voice","native speech"),"AI_ACADEMY":("ai academy",),"DEMI_HEAD":("demi head","demihead"),"BITMAKER":("beatmaker","bitmaker","brainwave"),"CAT_LOG":("cat log",),"META_REGISTRY":("meta registry",)})
REPO_ORG={"Janus_Cinema":"CINEMA","Janus-Cosmos":"COSMOS","janus-distributed-ai-swarm":"SWARM","The-Voice-of-Janus":"JANUS_VOICE","Demi_Head":"DEMI_HEAD","Janus-HELIOS":"HELIOS","janus-meta-registry":"META_REGISTRY","TOPA":"TOPA","aura-oracle-tg":"AURA","Janus-mcp-core":"MCP_CORE","JANUS-MACHINE-MARKET":"MARKET"}
def classify(repo,name):
    n=" "+norm(name)+" ";out={k for k,aa in ALIASES.items() if any(" "+a+" " in n for a in aa)}
    # Repo labels indicate repository activity, not proof of organ execution.
    if repo in REPO_ORG:out.add(REPO_ORG[repo])
    return sorted(out)
def poll(repo):
    at=now()
    try:
        a=r.get("https://api.github.com/repos/"+OWNER+repo+"/actions/runs?per_page=30")
        rows=[]
        for x in a["workflow_runs"]:
            if x.get("name")==SELF:continue
            rows.append({"id":x["id"],"attempt":x.get("run_attempt",1),"name":x["name"],"status":x["status"],"conclusion":x.get("conclusion"),"updated_at":x["updated_at"],"created_at":x["created_at"],"organ_labels":classify(repo,x["name"])})
        return {"repo":repo,"observed_at":at,"status":"OBSERVED","runs":rows}
    except Exception as e:return {"repo":repo,"observed_at":at,"status":"UNKNOWN","reason":type(e).__name__,"runs":[]}
def telemetry():
    # actual main-branch checkpoint telemetry, never interpreted as fresh weight change
    try:
        import base64
        x=r.get("https://api.github.com/repos/"+OWNER+"Janus-Demiurge/contents/janus_model/state/JANUS_WEIGHT_TELEMETRY.json?ref=main")
        raw=base64.b64decode(x["content"]);d=json.loads(raw)
        return {"status":"OBSERVED_SNAPSHOT","blob":x["sha"],"observed_at":now(),"checkpoint":d.get("checkpoint_sha256"),"attempt_count":d.get("attempt_count"),"promotion_count":d.get("promotion_count"),"global_l2":d.get("global_l2"),"parameter_count":d.get("parameter_count")}
    except Exception as e:return {"status":"UNKNOWN","reason":type(e).__name__}
def pulse_frame(snap,prior,b,t,y):
    organ={k:{"status":"UNKNOWN","workflow_activity_proxy":None,"internal_telemetry":None} for k in SLOTS}
    new=[];active=0;completed=0;failed=0;observed_repos=0
    for repo,z in snap.items():
        if z["status"]!="OBSERVED":continue
        observed_repos+=1
        for row in z["runs"]:
            key=(repo,row["id"],row["attempt"])
            signature=(row["status"],row["conclusion"],row["updated_at"])
            if prior.get(key)!=signature:new.append({"repo":repo,**row});prior[key]=signature
            active+=row["status"] in ("queued","in_progress","pending","waiting","requested")
            if row["status"]=="completed":
                completed+=1;failed+=row["conclusion"] not in ("success","skipped","neutral")
            for label in row["organ_labels"]:
                a=organ[label];a["status"]="WORKFLOW_ACTIVITY_PROXY"
                if a["workflow_activity_proxy"] is None:a["workflow_activity_proxy"]={"runs":0,"active":0}
                a["workflow_activity_proxy"]["runs"]+=1
                a["workflow_activity_proxy"]["active"]+=int(row["status"]!="completed")
    tele=telemetry()
    if tele["status"]=="OBSERVED_SNAPSHOT":
        organ["ESSENCE"]["internal_telemetry"]=tele;organ["ESSENCE"]["status"]="OBSERVED_CHECKPOINT_SNAPSHOT"
    for k,p in (("BITMAKER",b),("TACHYON",t)):
        organ[k]["status"]="OBSERVED_LOCAL_RUNTIME"
        organ[k]["internal_telemetry"]={"settled_mae_ema":p.mae,"updates":sum(sum(m.updates.values()) for m in p.models.values()),"weights_sha256":digest({k:m.w for k,m in p.models.items()})}
    frame={"observed_at":now(),"organ_channels":organ,"observed_repositories":observed_repos,"unknown_repositories":[k for k,v in snap.items() if v["status"]!="OBSERVED"],"new_observations":len(new),"active_workflows":active,"completed_workflows":completed,"failure_fraction":failed/completed if completed else None,"previous_note":y,"source_kind":"LIVE_GITHUB_SNAPSHOT_AND_LOCAL_SELF_TELEMETRY"}
    return frame,new
def main():
    assert len(CATALOG)==60 and len(set(SLOTS))==len(SLOTS)
    brain,bit,tach,system,chain,offset=restore();parent=chain
    initial={k:sum(sum(m.updates.values()) for m in v.models.values()) for k,v in (("bitmaker",bit),("tachyon",tach))}
    prior={};rows=[];source=[];note=None;counts={};polls=5;notes_per_poll=16
    for cycle in range(polls):
        # A real bounded action: previous music orders the next read-only observation sequence.
        pitch=note["semi"] if note else 0
        order=sorted(REPOS,key=lambda k:(min((int(digest(k)[:8],16)%12-pitch)%12,(pitch-int(digest(k)[:8],16)%12)%12),counts.get(k,0),k))
        snap={}
        for repo in order:snap[repo]=poll(repo);counts[repo]=counts.get(repo,0)+1
        frame,new=pulse_frame(snap,prior,bit,tach,note)
        if frame["observed_repositories"]==0:raise ValueError("no observed live repositories")
        source.append({"cycle":cycle,"poll_order":order,"snapshot":snap,"frame":frame,"new":new})
        activity=clip(frame["active_workflows"]/max(1,frame["observed_repositories"]*10))
        fail=frame["failure_fraction"]
        if fail is None:raise ValueError("no completed observed workflows: failure rate unknown")
        observed=sum(v["status"]!="UNKNOWN" for v in frame["organ_channels"].values())
        diversity=12*observed/len(SLOTS)
        for slot in range(notes_per_poll):
            bp=bit.issue();tp=tach.issue();sp={k:m.issue() for k,m in system.items()}
            feedback=clip((bit.mae+tach.mae)/12)
            # Both self errors enter the generator; original pitch affects next polling order.
            brain.state(entropy=diversity,loss=5*fail+feedback,fit=1-fail,sync=1-fail,activity=activity,attention=clip(.5*activity+.5*feedback),drift=feedback)
            note=brain.note();brain.remember(note["semi"],1-fail)
            f={"snapshot_sha256":digest(source[-1]),"snapshot_cycle":cycle,"slot":slot,"observed_at":now(),"source_time":frame["observed_at"],"organ_coverage":observed,"self_errors":{"bitmaker":bit.mae,"tachyon":tach.mae},"feedback_applied":feedback,"source_kind":"LIVE_SNAPSHOT_HELD_BETWEEN_POLLS"}
            row=r.pack(note,f,{"bitmaker":bp,"tachyon":tp,"tachyon_system":sp},{"action":"READ_ONLY_POLL_ORDER_NEXT_CYCLE","remote_dispatch":False},offset+len(rows),chain)
            chain=row["receipt_sha256"];rows.append(row);bit.observe(note,bp);tach.observe(note,tp)
            for k,v in zip(system,(12*activity,12*fail,diversity,bit.mae,tach.mae)):system[k].observe(v,learn=True)
        print("LIVING_PULSE",json.dumps({"cycle":cycle,"observed_repos":frame["observed_repositories"],"observed_channels":observed,"unknown_channels":len(SLOTS)-observed,"new_observations":len(new),"notes":len(rows),"receipt":chain},separators=(",",":")),flush=True)
        if cycle+1<polls:time.sleep(12)
    last=parent
    for i,row in enumerate(rows):
        a=dict(row);h=a.pop("receipt_sha256");assert a["seq"]==offset+i and a["previous_sha256"]==last and digest(a)==h;last=h
    state={"brain":vars(brain),"bitmaker":bit.snapshot(),"tachyon":tach.snapshot(),"system":{k:{"w":m.w,"history":m.history,"pending":m.pending,"confidence":m.confidence,"updates":m.updates,"lr":m.lr,"tick":m.tick,"errors":m.errors} for k,m in system.items()},"outer":{"bitmaker_mae":bit.mae,"tachyon_mae":tach.mae,"bitmaker_count":bit.count,"tachyon_count":tach.count},"last_receipt":chain,"seq_next":offset+len(rows)}
    final={k:sum(sum(m.updates.values()) for m in v.models.values()) for k,v in (("bitmaker",bit),("tachyon",tach))}
    report={"schema":"janus.living.musical.pulse.r11","status":"BOUNDED_LIVE_PILOT","catalog_source":"GEAR SCORE R3 PR 882 commit 10abe6da2eb4149bdebd4231b20f630d4fdb2608","catalog_slots":len(CATALOG),"additional_slots":EXTRA,"parent_receipt":parent,"final_receipt":chain,"new_notes":len(rows),"poll_cycles":polls,"repo_sources":list(REPOS),"updates_added":{k:final[k]-initial[k] for k in final},"last_organ_channels":source[-1]["frame"]["organ_channels"],"source_digest":digest(source),"checkpoint_sha256":digest(state),"native_admission":"HOLD","gs_changed":False,"paid_calls":0,"remote_dispatches":0,"limitations":["bounded live polling, not persistent always-on","workflow activity is proxy, only local self telemetry and checkpoint snapshot are internal sources","between polls the same snapshot is held; notes are not independent fresh telemetry","initial snapshot contains existing workflows; subsequent changes deduplicated within run","R1 historical pending forecasts cleared at domain boundary","both music heads still have same initialization and inputs; differentiation not established","no production actuation; music controls actual read-only polling order"]}
    for name,obj in (("living-report",report),("living-checkpoint",state),("living-source",source)):
        Path(name+".json").write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False)+"\n")
    Path("living-music.jsonl").write_text("".join(json.dumps(x,ensure_ascii=False,allow_nan=False)+"\n" for x in rows))
    print("LIVING_COMPLETE",json.dumps({"notes":len(rows),"updates":report["updates_added"],"receipt":chain,"checkpoint":report["checkpoint_sha256"]}),flush=True)
if __name__=="__main__":main()
