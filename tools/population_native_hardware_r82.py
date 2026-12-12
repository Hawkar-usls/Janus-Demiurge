"""R8.2: real matched neural work, hardware-only observer cost and cold-state memory.
Historical monitor concepts, not execution of legacy Windows sensor modules.
"""
import concurrent.futures as cf,hashlib,json,multiprocessing as mp,os,subprocess,sys,time
from pathlib import Path
from tools import population_hardware_guardian_r80 as g
from janus_model.extensions.temporal_address import seal
s=g.s
DEMI="62ec46ba0b95e5e076ba4bf5a6943b64eddeaee8"
OUT=Path("runtime/r82")
def need(x,m):s.need(x,m)
def main():
    need(os.environ["GITHUB_REPOSITORY"]=="Hawkar-usls/Janus-Demiurge" and os.environ["GITHUB_REF"]=="refs/heads/main" and os.environ["GITHUB_RUN_ATTEMPT"]=="1","R82_SCOPE")
    need(subprocess.check_output(["git","-C","demihead-r82","rev-parse","HEAD"],text=True).strip()==DEMI,"R82_DEMI")
    need(subprocess.check_output(["git","hash-object",str(g.HELIOS)],text=True).strip()=="345d0b6125034cf0c0432d17cafbc571b02cc688","R82_HELIOS")
    for path,blob in [("system_monitor.py","7deec130091d3fe8c62375e32472326887159f42"),("janus_core/thermal_tachyon_controller.py","6680c8d7e8a6b6a944ef0a3f9e655303bef0818b")]:
        need(subprocess.check_output(["git","hash-object",path],text=True).strip()==blob,"R82_LEGACY_SOURCE")
    sys.path.insert(0,str(Path("demihead-r82/tools").resolve()))
    from native_hardware_observer_r82 import NativeObserver,cpu_seconds
    prior=s.pop.check(s.pop.read(s.j.DEST/"result.json"));plan=s.pop.check(s.pop.read(s.j.DEST/"plan.json"))
    need(prior["sha256"]==s.R78 and prior["plan_sha256"]==plan["sha256"] and s.pop.head()["sha256"]==s.TARGET,"R82_LINEAGE")
    OUT.mkdir(parents=True,exist_ok=False);s.OUT.mkdir(parents=True,exist_ok=False)
    source=[]
    for i,meta in enumerate(plan["eligible_sources"]):
        raw=(Path("registry-r79")/meta["path"]).read_bytes();need(hashlib.sha256(raw).hexdigest()==meta["source_sha256"],"R82_SOURCE")
        parts=s.h.split(raw,meta["source_sha256"]);need(parts is not None,"R82_SPLIT")
        _,_,tt,ht=parts;tp=s.OUT/f"doc-{i}-train.txt";hp=s.OUT/f"doc-{i}-held.txt"
        s.q.tokens(tt,tp);s.q.tokens(ht,hp)
        need(s.pop.c.filehash(tp)==meta["train_sha256"] and s.pop.c.filehash(hp)==meta["held_sha256"],"R82_SPLIT_HASH");source.append(meta["source_sha256"])
    need(len(source)==4,"R82_SOURCE_COUNT")
    arms={};ref=None
    for name,adaptive in (("FIXED",False),("ADAPTIVE",True)):
        monitor=NativeObserver(adaptive);start=time.monotonic();cpu0=cpu_seconds()
        t=monitor.observe();helios=g.helios_decision(t,g.HELIOS);admission=g.decide(t,helios,4)
        records=[];failure=[]
        if admission["workers"]>=2:
            with cf.ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context("spawn")) as pool:
                pending={pool.submit(s.worker,82,k,2,source):k for k in range(2)}
                while pending:
                    done,_=cf.wait(pending,timeout=monitor.interval,return_when=cf.FIRST_COMPLETED)
                    monitor.observe()
                    for f in done:
                        k=pending.pop(f)
                        try:records.append(f.result())
                        except Exception as e:failure.append({"slot":k,"error_class":type(e).__name__})
        monitor.observe();cpu=cpu_seconds()-cpu0;wall=time.monotonic()-start
        rows=[v for w in records for a in w["groups"] for v in a["rows"]]
        labels=[v for w in records for a in w["groups"] for v in a["labels"]]
        complete=len(rows)==40 and len(labels)==32 and not failure
        sig={v["id"]:(v["tensor"],v["offset"],[(z["batch"],z["loss_hex"]) for z in v["trace"]]) for v in rows}
        need(len(sig)==len(rows),"R82_DUP")
        parity=None
        if complete:
            if ref is None:ref=sig;parity=True
            else:parity=sig==ref
        useful=sum(row["updates"] for w in records for a in w["groups"] for row,label in zip(a["rows"][1:],a["labels"]) if label["gain"]>0 and label["gate"] and row["local_gate"])
        arms[name]={"complete":complete,"matched_tensor_trace_parity":parity,"admission":admission,"helios":helios,"candidates":len(rows),"updates":sum(v["updates"] for v in rows),"positive_protected_updates":useful,"charged_cpu_seconds":cpu,"wall_seconds":wall,"positive_updates_per_cpu_second":useful/max(cpu,1e-9),"observer":monitor.summary(),"records":records,"failures":failure}
        archive=OUT/("workers-"+name);archive.mkdir()
        for folder in s.OUT.glob("worker-*"):folder.rename(archive/folder.name)
        print("R82_ARM",name,complete,arms[name]["updates"],monitor.summary()["samples"],round(monitor.cpu,6),parity,flush=True)
    good=all(v["complete"] and v["matched_tensor_trace_parity"] is True for v in arms.values())
    # JanusVault / M2R adaptation: retain measured states; no fabricated thermal
    # purity, no deletions, no automatic change to global control policy.
    vault=[{"configuration":k,"score":v["positive_updates_per_cpu_second"],"observer_cpu_seconds":v["observer"]["observer_cpu_seconds"],"positive_protected_updates":v["positive_protected_updates"]} for k,v in arms.items() if v["complete"] and v["matched_tensor_trace_parity"] is True]
    winner=max(vault,key=lambda v:v["score"])["configuration"] if good else None
    need(s.pop.head()["sha256"]==s.TARGET,"R82_PARENT_CHANGED")
    result=seal({"schema":"janus.native.hardware_intelligence.r82.v1","run":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"],"parent":s.TARGET,"demihead_commit":DEMI,"arms":arms,"gradient_updates":sum(v["updates"] for v in arms.values()),"cold_memory":vault,"exploratory_best":winner,"scope":"single guest fixed vs adaptive observation cadence on matched actual G3 neural workload; original Guardian admission retained; moving-average adapted CPU predictor, measured observer cost, no physical sensors or legacy monitoring execution; no preemption or automatic resource policy, no full candidate archives","physical_temperature":None,"physical_power":None,"authority":False,"production_promotion":False,"gs_delta":0})
    s.pop.write(OUT/"result.json",result);print("R82_RESULT",result["sha256"],result["gradient_updates"],winner,flush=True)
if __name__=="__main__":main()
