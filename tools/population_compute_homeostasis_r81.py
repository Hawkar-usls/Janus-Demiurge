"""R8.1: matched same-runner resource efficiency, real R79 cohorts.
No bypass of HELIOS, no fabricated thermal readings, no policy promotion.
"""
import concurrent.futures as cf,hashlib,json,multiprocessing as mp,os,resource,statistics,subprocess,time
from pathlib import Path
from tools import population_hardware_guardian_r80 as g
from janus_model.extensions.temporal_address import seal
s=g.s
EXPECTED="e0b320061166eb540cf4a48d7ada8a3abc078ecfd71ff4ba35d95f49db9ac4d1"
OUT=Path("runtime/r81")
WIDTHS=(1,3,2)
SLOTS=3
def need(x,m):s.need(x,m)
def total_cpu():
    c=resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time()+c.ru_utime+c.ru_stime
def flatten(records):
    return [v for w in records for a in w["groups"] for v in a["rows"]]
def main():
    need(os.environ["GITHUB_REPOSITORY"]=="Hawkar-usls/Janus-Demiurge" and os.environ["GITHUB_REF"]=="refs/heads/main" and os.environ["GITHUB_RUN_ATTEMPT"]=="1","R81_SCOPE")
    previous=s.pop.check(s.pop.read(Path("janus_model/state/population-r80/49019546317/result.json")))
    need(previous["sha256"]==EXPECTED and previous["gradient_updates"]==320 and previous["local_gate_pass"]==40,"R81_PREDECESSOR")
    need(subprocess.check_output(["git","hash-object",str(g.HELIOS)],text=True).strip()=="345d0b6125034cf0c0432d17cafbc571b02cc688","R81_HELIOS")
    need(subprocess.check_output(["git","-C","demihead-r80","rev-parse","HEAD"],text=True).strip()=="62db7959dd7cb2854cec9249d5bdb76668491915","R81_DEMIHEAD")
    prior=s.pop.check(s.pop.read(s.j.DEST/"result.json"));plan=s.pop.check(s.pop.read(s.j.DEST/"plan.json"))
    need(prior["sha256"]==s.R78 and prior["plan_sha256"]==plan["sha256"] and s.pop.head()["sha256"]==s.TARGET,"R81_LINEAGE")
    OUT.mkdir(parents=True,exist_ok=False);s.OUT.mkdir(parents=True,exist_ok=False)
    source=[];prep0=total_cpu()
    for i,meta in enumerate(plan["eligible_sources"]):
        raw=(Path("registry-r79")/meta["path"]).read_bytes();need(hashlib.sha256(raw).hexdigest()==meta["source_sha256"],"R81_SOURCE")
        parts=s.h.split(raw,meta["source_sha256"]);need(parts is not None,"R81_SPLIT")
        _,_,tt,ht=parts;tp=s.OUT/f"doc-{i}-train.txt";hp=s.OUT/f"doc-{i}-held.txt"
        s.q.tokens(tt,tp);s.q.tokens(ht,hp)
        need(s.pop.c.filehash(tp)==meta["train_sha256"] and s.pop.c.filehash(hp)==meta["held_sha256"],"R81_SPLIT_HASH");source.append(meta["source_sha256"])
    need(len(source)==4,"R81_SOURCE_COUNT")
    shared_prepare_cpu=total_cpu()-prep0
    arms={};ref=None
    for width in WIDTHS:
        start=time.monotonic();cpu0=total_cpu();observations=[];decisions=[];records=[];failures=[];slot=0
        before=g.sample();observations.append(before)
        while slot<SLOTS:
            t=g.sample();helios=g.helios_decision(t,g.HELIOS);guardian=g.decide(t,helios,4)
            observations.append(t);count=min(width,SLOTS-slot)
            decisions.append({"slot":slot,"requested":count,"guardian":guardian,"helios":helios})
            # Never reinterpret reduced capacity as the intended matched arm.
            if guardian["workers"]<count or time.monotonic()-start>540:break
            with cf.ProcessPoolExecutor(max_workers=count,mp_context=mp.get_context("spawn")) as pool:
                pending={pool.submit(s.worker,81,k,count,source):k for k in range(slot,slot+count)}
                slot+=count
                while pending:
                    done,_=cf.wait(pending,timeout=5,return_when=cf.FIRST_COMPLETED)
                    observations.append(g.sample())
                    for f in done:
                        k=pending.pop(f)
                        try:records.append(f.result())
                        except Exception as e:failures.append({"slot":k,"error_class":type(e).__name__})
            if failures:break
        after=g.sample();observations.append(after)
        cpu=total_cpu()-cpu0;wall=time.monotonic()-start
        rows=flatten(records);labels=[v for w in records for a in w["groups"] for v in a["labels"]]
        full=slot==SLOTS and len(records)==SLOTS and len(rows)==60 and len(labels)==48 and not failures
        # R79 identities intentionally recur across matched arms; compare by ID,
        # all batch digests, optimizer offsets, loss trace and final tensor.
        sig={v["id"]:(v["tensor"],v["offset"],[(z["batch"],z["loss_hex"]) for z in v["trace"]]) for v in rows}
        need(len(sig)==len(rows),"R81_DUPLICATE")
        parity=None
        if full:
            if ref is None:ref=sig;parity=True
            else:parity=sig==ref
        updates=sum(v["updates"] for v in rows)
        passed=sum(v["updates"] for v in rows if v["local_gate"])
        useful=sum(row["updates"] for w in records for a in w["groups"] for row,label in zip(a["rows"][1:],a["labels"]) if label["gain"]>0 and label["gate"] and row["local_gate"])
        # Workload denominator charges worker setup, training, evaluation,
        # observer and controller CPU; shared source preparation reported separately.
        def delta(k):
            a,b=before.get(k),after.get(k)
            return b-a if isinstance(a,int) and isinstance(b,int) and b>=a else None
        arms[str(width)]={"requested_parallel_workers":width,"completed_workers":len(records),"complete":full,"matched_tensor_trace_parity":parity,"candidates":len(rows),"updates":updates,"protected_updates":passed,"positive_protected_intervention_updates":useful,"positive_labels":sum(v["gain"]>0 for v in labels),"labels":len(labels),"train_cpu_seconds":sum(v["train_cpu_seconds"] for v in rows),"charged_cpu_seconds":cpu,"wall_seconds":wall,"protected_updates_per_charged_cpu_second":passed/max(cpu,1e-9),"positive_intervention_updates_per_charged_cpu_second":useful/max(cpu,1e-9),"cgroup_usage_usec_delta":delta("cgroup_cpu_usage_usec"),"cgroup_throttled_usec_delta":delta("cgroup_cpu_throttled_usec"),"max_cpu_psi":max((t["cpu_pressure_avg10"] for t in observations if t["cpu_pressure_avg10"] is not None),default=None),"min_available_bytes":min((t["visible_memory_available_bytes"] for t in observations if t["visible_memory_available_bytes"] is not None),default=None),"observations":observations,"decisions":decisions,"failures":failures,"records":records}
        archive=OUT/f"worker-state-{width}";archive.mkdir()
        for folder in s.OUT.glob("worker-*"):
            folder.rename(archive/folder.name)
        print("R81_ARM",width,full,updates,round(cpu,3),round(wall,3),parity,flush=True)
    eligible=[(k,v) for k,v in arms.items() if v["complete"] and v["matched_tensor_trace_parity"] is True]
    winner=max(eligible,key=lambda kv:kv[1]["positive_intervention_updates_per_charged_cpu_second"])[0] if len(eligible)==3 else None
    need(s.pop.head()["sha256"]==s.TARGET,"R81_PARENT_CHANGED")
    result=seal({"schema":"janus.demihead.helios.compute_homeostasis.r81.v1","run":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"],"parent":s.TARGET,"r80":EXPECTED,"order":list(WIDTHS),"shared_source_prepare_cpu_seconds":shared_prepare_cpu,"arms":arms,"gradient_updates":sum(v["updates"] for v in arms.values()),"exploratory_efficiency_winner":winner,"physical_temperature":None,"physical_power":None,"scope":"single hosted guest matched repeat of identical G3 descendants across 1/3/2 worker admission widths; no independent skill measure, no true energy measurement, no calibrated savings or automatic policy authority; candidate weights not archived","authority":False,"production_promotion":False,"gs_delta":0})
    s.pop.write(OUT/"result.json",result);print("R81_RESULT",result["sha256"],result["gradient_updates"],winner,flush=True)
if __name__=="__main__":main()
