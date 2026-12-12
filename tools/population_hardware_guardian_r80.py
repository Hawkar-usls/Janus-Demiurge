"""DEMI HEAD + original HELIOS controlled admission of actual SPAWNCH workers."""
import concurrent.futures as cf,hashlib,json,multiprocessing as mp,os,sys,time,subprocess
from pathlib import Path
from tools import population_spawnch_r79 as s
from janus_model.extensions.temporal_address import seal
sys.path.insert(0,str(Path("demihead-r80/tools").resolve()))
from github_runner_guardian_r1 import sample,decide,helios_decision
HELIOS=Path("helios-r80/src/helios-hardware-guardian.js")
R79="fe3ff55290a2c17bb1418a1632ba6d4e9e6de3335195e84998a996fb40ee7291"
SLOTS=2
def main():
    s.need(os.environ["GITHUB_REPOSITORY"]=="Hawkar-usls/Janus-Demiurge" and os.environ["GITHUB_REF"]=="refs/heads/main" and os.environ["GITHUB_RUN_ATTEMPT"]=="1","R80_SCOPE")
    old=s.pop.check(s.pop.read(Path("janus_model/state/population-r79/49018908116/result.json")))
    s.need(old["sha256"]==R79 and old["gradient_updates"]==10240,"R80_R79")
    s.need(subprocess.check_output(["git","hash-object",str(HELIOS)],text=True).strip()=="345d0b6125034cf0c0432d17cafbc571b02cc688","R80_HELIOS")
    s.need(subprocess.check_output(["git","-C","demihead-r80","rev-parse","HEAD"],text=True).strip()=="62db7959dd7cb2854cec9249d5bdb76668491915","R80_DEMIHEAD")
    prior=s.pop.check(s.pop.read(s.j.DEST/"result.json"));plan=s.pop.check(s.pop.read(s.j.DEST/"plan.json"))
    s.need(prior["sha256"]==s.R78 and prior["plan_sha256"]==plan["sha256"] and s.pop.head()["sha256"]==s.TARGET,"R80_LINEAGE")
    s.OUT.mkdir(parents=True,exist_ok=False);source=[]
    for i,meta in enumerate(plan["eligible_sources"]):
        raw=(Path("registry-r79")/meta["path"]).read_bytes();s.need(hashlib.sha256(raw).hexdigest()==meta["source_sha256"],"R80_SOURCE")
        parts=s.h.split(raw,meta["source_sha256"]);s.need(parts is not None,"R80_SPLIT")
        _,_,tt,ht=parts;tp=s.OUT/f"doc-{i}-train.txt";hp=s.OUT/f"doc-{i}-held.txt"
        s.q.tokens(tt,tp);s.q.tokens(ht,hp)
        s.need(s.pop.c.filehash(tp)==meta["train_sha256"] and s.pop.c.filehash(hp)==meta["held_sha256"],"R80_SPLIT_HASH");source.append(meta["source_sha256"])
    s.need(len(source)==4,"R80_SOURCE_COUNT")
    observations=[];decisions=[];records=[];failures=[];next_slot=0
    start=time.monotonic()
    while next_slot<SLOTS:
        t=sample();h=helios_decision(t,HELIOS);d=decide(t,h,4)
        observations.append(t);count=min(SLOTS-next_slot,d["workers"],2)
        decisions.append({"phase":"OPEN" if count else "HOLD","sample":len(observations)-1,"helios":h,"guardian":d,"admitted":count})
        if not count or time.monotonic()-start>600:break
        print("R80_ADMISSION",json.dumps(decisions[-1],sort_keys=True),flush=True)
        with cf.ProcessPoolExecutor(max_workers=count,mp_context=mp.get_context("spawn")) as pool:
            pending={pool.submit(s.worker,80,slot,count,source):slot for slot in range(next_slot,next_slot+count)}
            next_slot+=count
            while pending:
                done,_=cf.wait(pending,timeout=5,return_when=cf.FIRST_COMPLETED)
                observations.append(sample())
                for f in done:
                    slot=pending.pop(f)
                    try:records.append(f.result())
                    except Exception as e:failures.append({"slot":slot,"error_class":type(e).__name__})
        decisions.append({"phase":"DRAIN","completed_workers":len(records),"failed_workers":len(failures)})
        if failures:break
    observations.append(sample())
    rows=[v for w in records for g in w["groups"] for v in g["rows"]]
    s.need(len({v["id"] for v in rows})==len({v["tensor"] for v in rows})==len(rows),"R80_ACCOUNTING")
    result=seal({"schema":"janus.demihead.helios.runner_guarded_spawnch.r80","run":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"],"parent":s.TARGET,"r79":R79,"helios_blob":"345d0b6125034cf0c0432d17cafbc571b02cc688","demihead_commit":"62db7959dd7cb2854cec9249d5bdb76668491915","planned_workers":SLOTS,"admitted_workers":next_slot,"completed_workers":len(records),"deferred_workers":SLOTS-next_slot,"failures":failures,"candidates":len(rows),"gradient_updates":sum(v["updates"] for v in rows),"local_gate_pass":sum(v["local_gate"] for v in rows),"train_cpu_seconds":sum(v["train_cpu_seconds"] for v in rows),"wall_seconds":time.monotonic()-start,"observations":observations,"decisions":decisions,"records":records,"physical_temperature":None,"physical_power":None,"account_quota":None,"scope":"original HELIOS evaluator with limited unknown-thermal scale, local admission before worker waves, sampling during work; existing worker hard guard remains; no mid-wave preemption, no savings claim, no production promotion","authority":False,"gs_delta":0})
    out=Path("runtime/r80");out.mkdir(parents=True,exist_ok=False);s.pop.write(out/"result.json",result)
    print("R80_RESULT",json.dumps({k:v for k,v in result.items() if k not in ("observations","decisions","records")},sort_keys=True),flush=True)
if __name__=="__main__":main()
