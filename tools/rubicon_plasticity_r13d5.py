"""Bounded patch selection experiment on original EventBus, not free code synthesis."""
import copy, importlib.util, json, random, subprocess, sys, tempfile
from pathlib import Path
from tools.rubicon_teacher_distillation_r13d2 import read, save, initial, forward
from tools.rubicon_cumulative_r13d4 import step
from tools.beacon_external_receiver import sha
from janus_model.extensions import temporal_address as nimb
ROOT=Path("original-monkey")
STORE=Path("research/rubicon/r13d4")
MONKEY="376d8a26334a7cb93922c294a573a7a30319d5d5"
RUBICON="c95d346145d5b29ca061d2d3374c56391d6f765c"
STEPS=360
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,ROOT/path)
    obj=importlib.util.module_from_spec(spec);sys.modules[name]=obj;spec.loader.exec_module(obj)
    return obj
def pin(root,want):
    assert subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()==want
def custody():
    f=read(STORE/"frozen.json");r=read(STORE/"receipt.json")
    j=json.loads((STORE/"journal.json").read_bytes())
    assert r["sha256"]=="35694babd95002ebb9d0bbde4e50781282e32e2710dad0540575c67d7aa7cfd2"
    assert f["sha256"]=="3eac1978caad7e9105ec87e2d6427f23bfe03e1f9f006ced4e54d8aa59fc3138"
    assert r["selection"]=="KEEP_PARENT" and r["selected_weight_sha"]==sha(f["weights"])
    assert nimb.verified(j) and nimb.Ledger(j["events"]).document()==j and r["nimb_journal_sha"]==j["sha256"]
    for k in ("cold","inherited"):read(STORE/(k+".json"))
    return f
def measure(seed):
    pin(ROOT,MONKEY)
    bus=load("janus_reviewed_event_bus","janus_genesis/event_bus.py")
    integ=load("janus_reviewed_integrator","janus_genesis/module_integrator.py")
    mp=load("janus_reviewed_monkey","janus_genesis/monkey_patcher.py")
    source=(ROOT/"janus_genesis/event_bus.py").read_bytes()
    assert mp.git_blob(source)==mp.EVENT_BUS_BLOB
    rng=random.Random(seed);rows=[]
    with tempfile.TemporaryDirectory() as temp:
        i=integ.ModuleIntegrator(root_dir=temp)
        b=bus.EventBus();other=bus.EventBus()
        i.modules["EventBus"]=b;i.module_classes["EventBus"]=bus.EventBus
        m=mp.MonkeyPatcher(i);original=bus.EventBus.emit
        def run(n,p,late):
            b._subscribers.clear();seen=[]
            def extra(**kw):seen.append(("late",kw["v"]))
            def first(**kw):
                seen.append((0,kw["v"]))
                if late:b.subscribe("tick",extra)
            b.subscribe("tick",first)
            for j in range(1,n):
                b.subscribe("tick",lambda j=j,**kw:seen.append((j,kw["v"])))
            b.emit("tick",v=p)
            return seen==[(j,p) for j in range(n)],seen
        for k in range(32):
            n=rng.randint(2,7);p=rng.randrange(1,100000);late=bool(k%2)
            before,raw=run(n,p,late)
            for ix,patch in enumerate(sorted(mp.PROBATION_CANDIDATES)):
                with m.reviewed_event_patch(b,source_bytes=source,patch_id=patch):
                    assert other.emit.__func__ is original
                    after,_=run(n,p,late)
                rolled=run(n,p,late)==(before,raw) and b.emit.__func__ is original
                assert rolled
                x=[int(late),int(ix==0),int(ix==1),int(ix==2),n%2,p%2]
                rows.append({"case":k,"patch":patch,"x":x,"before":before,"after":after,
                    "y":int(after and not before),"regression":before and not after,"rollback":rolled})
    return rows
def queue(rowlist):
    pin("original-rubicon",RUBICON)
    # Data-only original review queue; execution remains inside the isolated experiment.
    js="const {nextRubiconCycle}=require('./tools/rubicon_builder_r1.cjs');const fs=require('fs');console.log(JSON.stringify(nextRubiconCycle(JSON.parse(fs.readFileSync(0,'utf8')),[],1)))"
    candidates=[{"key":sha(r),"mechanism_id":r["patch"],"organ":"MonkeyPatcher","template":r["patch"],"state":"PROPOSAL_ONLY"} for r in rowlist]
    q=json.loads(subprocess.check_output(["node","-e",js],cwd="original-rubicon",input=json.dumps({"status":"COMPILED_PROPOSALS","candidates":candidates}),text=True))
    assert q["status"]=="REVIEW_QUEUE_ONLY" and q["native_admission"] is False and q["queue"][0]["template"]==rowlist[0]["patch"]
    return q["queue"][0]["template"]
def train():
    f=custody();rows=measure(13501)
    pos=[r for r in rows if r["y"]];neg=[r for r in rows if not r["y"]]
    rng=random.Random(13502);batch=[rng.choice(pos if k%2==0 else neg) for k in range(STEPS)]
    for name,parent in [("warm",f["weights"]),("cold",initial())]:
        m=copy.deepcopy(parent)
        for r in batch:step(m,r["x"],r["y"])
        assert sha(m)!=sha(parent)
        save("plasticity/"+name+".json",{"schema":"janus.rubicon.r13d5.repair_head.v1","arm":name,"weights":m,"parent_weights_sha":sha(parent),"steps":STEPS,"training_sha":sha(rows),"batch_sha":sha(batch),"native_admission":False})
    save("plasticity/train.json",{"rows":rows,"seed":13501,"scope":"AUTHORED_PROBES_REAL_EVENTBUS"})
def evaluate():
    f=custody();train=read("plasticity/train.json");rows=measure(13503)
    arms={k:read("plasticity/"+k+".json") for k in ("warm","cold")}
    assert all(x["training_sha"]==sha(train["rows"]) and x["steps"]==STEPS for x in arms.values())
    assert arms["warm"]["parent_weights_sha"]==sha(f["weights"])
    score={k:{"correct":0,"regressions":0,"repairs":0,"queue_calls":0} for k in ("warm","cold","frozen","rule")}
    outcomes=[]
    for i in range(32):
        group=[r for r in rows if r["case"]==i]
        before=group[0]["before"]
        for name,w in [("warm",arms["warm"]["weights"]),("cold",arms["cold"]["weights"]),("frozen",f["weights"]),("rule",None)]:
            if before:choice=None
            elif w is None:choice=queue(sorted(group,key=lambda r:(r["patch"]!="event_bus_dispatch_snapshot_r2",r["patch"])))
            else:choice=queue(sorted(group,key=lambda r:(-forward(w,r["x"])[1],r["patch"])))
            picked=next((r for r in group if r["patch"]==choice),None)
            after=before if picked is None else picked["after"]
            score[name]["correct"]+=int(after);score[name]["regressions"]+=int(before and not after);score[name]["repairs"]+=int(not before and after);score[name]["queue_calls"]+=int(choice is not None)
            outcomes.append({"case":i,"arm":name,"selected":choice,"before":before,"after":after})
    # The source diagnosis head is untouched; a separate research repair head is not a replacement.
    ledger=nimb.Ledger()
    root=ledger.append("GENESIS","r13d4-selected",{"parents":[],"checkpoint_sha256":sha(f["weights"]),"evidence_sha256":f["sha256"],"outcome":"OBSERVED"})
    for k in ("warm","cold"):
        branch=ledger.append("FORK","r13d5-"+k,{"parents":[root["id"]],"checkpoint_sha256":sha(f["weights"]),"evidence_sha256":f["sha256"],"outcome":"OBSERVED"}) if k=="warm" else None
        if branch:ledger.append("ADVANCE","r13d5-warm-learned",{"parents":[branch["id"]],"checkpoint_sha256":sha(arms[k]["weights"]),"evidence_sha256":sha(outcomes),"outcome":"OBSERVED"})
    assert nimb.Ledger(ledger.events).document()==ledger.document()
    save("plasticity/result.json",{"schema":"janus.rubicon.r13d5.exam.v1","scores":score,"n":32,"measured_candidate_pairs":len(rows),"outcomes":outcomes,"rollback_exact":all(r["rollback"] for r in rows),"nimb":ledger.document(),"scope":"SAME_COMPONENT_AUTHORED_CASES_NEW_SEED","original_rubicon_queue":True,"original_monkeypatcher":True,"free_design":False,"native_autodidact":False,"independent_snap":False,"production_authority":False,"teacher_calls":0,"gs_delta":0})
    print("PLASTICITY",json.dumps(score,sort_keys=True))
if __name__=="__main__":{"train":train,"evaluate":evaluate}[sys.argv[1]]()
