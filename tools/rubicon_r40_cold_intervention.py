"""Cold, teacher-free research replay with actual selected interventions.
Not a blind independent exam, not novel defect-family transfer, not free repair design.
"""
import json, os, random, socket, sys
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import nullcontext
from tools.rubicon_plasticity_r13d5 import custody, load, pin, queue, ROOT, MONKEY, RUBICON
from tools.rubicon_teacher_distillation_r13d2 import read, save, forward
from tools.beacon_external_receiver import sha

ARTIFACT_RUN=48633741080
ARTIFACT_ID=16449013849
ARTIFACT_DIGEST="090af78718d81a71f8c61d37bf17f5e5e2f6c68bad89a9161ac91276c8208514"
SEEDS=(40101,40102,40103)

def isolated():
    assert {name for _,name in socket.if_nameindex()} == {"lo"}
    assert not any(k.startswith(("GITHUB_TOKEN","GH_TOKEN","OPENAI","ANTHROPIC","COPILOT","GEMINI")) for k in os.environ)
    try:
        with socket.create_connection(("192.0.2.1",443),timeout=1): pass
    except OSError as e:
        return {"interfaces":["lo"],"network_probe_blocked":True,"errno":e.errno}
    raise AssertionError("NETWORK_NOT_ISOLATED")

def main():
    isolation=isolated()
    pin(ROOT,MONKEY);pin("original-rubicon",RUBICON)
    f=custody()
    weights={k:read("cold-input/"+k+".json") for k in ("warm","cold")}
    assert all(v["steps"]==360 and v["native_admission"] is False for v in weights.values())
    assert weights["warm"]["parent_weights_sha"]==sha(f["weights"])
    assert weights["warm"]["training_sha"]==weights["cold"]["training_sha"]
    assert weights["warm"]["batch_sha"]==weights["cold"]["batch_sha"]
    arms={"warm":weights["warm"]["weights"],"cold":weights["cold"]["weights"],"frozen":f["weights"],"rule":None}
    bus=load("janus_reviewed_event_bus","janus_genesis/event_bus.py")
    integ=load("janus_reviewed_integrator","janus_genesis/module_integrator.py")
    mp=load("janus_reviewed_monkey","janus_genesis/monkey_patcher.py")
    source=(ROOT/"janus_genesis/event_bus.py").read_bytes()
    assert mp.git_blob(source)==mp.EVENT_BUS_BLOB
    patches=sorted(mp.PROBATION_CANDIDATES)
    original=bus.EventBus.emit
    outcomes=[]; scores={k:{"correct":0,"repairs":0,"regressions":0,"total":0} for k in arms}

    def execute(case,choice):
        n,p,at,adds,mode=case
        with TemporaryDirectory() as temp:
            i=integ.ModuleIntegrator(root_dir=temp);b=bus.EventBus();other=bus.EventBus()
            i.modules["EventBus"]=b;i.module_classes["EventBus"]=bus.EventBus
            patcher=mp.MonkeyPatcher(i);seen=[];added=False
            def handler(j):
                def callback(**kw):
                    nonlocal added
                    seen.append((j,kw["v"]))
                    if j==at and not added:
                        added=True
                        if mode!="none":
                            for h in range(adds):
                                b.subscribe("tick" if mode=="same" else "foreign",lambda h=h,**kw:seen.append((n+h,kw["v"])))
                return callback
            for j in range(n):b.subscribe("tick",handler(j))
            ctx=patcher.reviewed_event_patch(b,source_bytes=source,patch_id=choice) if choice else nullcontext()
            with ctx:
                assert other.emit.__func__ is original
                b.emit("tick",v=p);b.emit("tick",v=p+1)
            assert b.emit.__func__ is original and other.emit.__func__ is original
            expected=[(j,p) for j in range(n)]+[(j,p+1) for j in range(n+(adds if mode=="same" else 0))]
            return seen==expected,seen,expected

    for seed in SEEDS:
        rng=random.Random(seed)
        for index in range(24):
            n=rng.randint(2,10);p=rng.randrange(100001,2000000)
            mode=("none","foreign","same")[index%3]
            case=(n,p,rng.randrange(n),rng.randint(1,3),mode)
            # Selection precedes oracle execution; known trigger is explicit symbolic input.
            picks={}
            for arm,w in arms.items():
                if mode!="same":picks[arm]=None;continue
                rows=[{"patch":patch,"x":[1,int(ix==0),int(ix==1),int(ix==2),n%2,p%2]} for ix,patch in enumerate(patches)]
                ranked=sorted(rows,key=(lambda r:(r["patch"]!="event_bus_dispatch_snapshot_r2",r["patch"])) if w is None else (lambda r:(-forward(w,r["x"])[1],r["patch"])))
                picks[arm]=queue(ranked)
            before,_,_=execute(case,None)
            for arm,choice in picks.items():
                after,seen,expected=execute(case,choice)
                scores[arm]["correct"]+=int(after);scores[arm]["total"]+=1
                scores[arm]["repairs"]+=int(after and not before)
                scores[arm]["regressions"]+=int(before and not after)
                outcomes.append({"seed":seed,"case":index,"input":case,"arm":arm,"selected":choice,"before":before,"after":after,"actual":seen,"expected":expected})
    report={"schema":"janus.gs.r40.rubicon.cold.v1","source_run":ARTIFACT_RUN,"artifact_id":ARTIFACT_ID,"source_artifact_digest":ARTIFACT_DIGEST,"weights_sha":{k:sha(v) for k,v in arms.items() if v is not None},"network":isolation,"scores":scores,"rows":outcomes,"seeds":SEEDS,"scope":"SAME_DEFECT_FAMILY_NEW_TWO_DISPATCH_WORKLOADS","known_trigger_supplied":True,"actual_selected_intervention":True,"rollback_binding_verified":True,"teacher_training":False,"native_essence_changed":False,"independent_snap":False,"gs_delta":0,"production_authority":False}
    save("cold-result/report.json",report)
    print("R40_COLD",json.dumps({k:v for k,v in report.items() if k!="rows"},sort_keys=True),flush=True)

if __name__=="__main__":main()
