"""R8.4B.2A: paired causal cost of optional ARGUS observer on original G3 workload.
HELIOS, DEMI HEAD, KEY and per-step MAAT are identical in both arms.
"""
import concurrent.futures as cf,hashlib,json,multiprocessing as mp,os,resource,subprocess,sys,time
from pathlib import Path
from tools import population_hardware_guardian_r80 as g
from restored import argus_pressure_observer as argus
from janus_model.extensions.temporal_address import seal
s=g.s
OUT=Path("runtime/r84b2")
def cpu():
    c=resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time()+c.ru_utime+c.ru_stime
def signature(rows):
    return {v["id"]:(v["tensor"],v["parent"],v["offset"],v["after"],v["local_gate"],[(z["batch"],z["loss_hex"]) for z in v["trace"]]) for v in rows}
def main(rep):
    s.need(os.environ["GITHUB_REPOSITORY"]=="Hawkar-usls/Janus-Demiurge" and os.environ["GITHUB_REF"]=="refs/heads/main" and os.environ["GITHUB_RUN_ATTEMPT"]=="1" and rep in (0,1),"R84B2_SCOPE")
    prior=s.pop.check(s.pop.read(Path("janus_model/state/population-r84/49022244314/result.json")))
    s.need(prior["sha256"]=="79254301a081c373c04334c6284732f20cc4f2cbc5911381cdf066c4d7804eee" and prior["gradient_updates"]==7680,"R84B2_PREVIOUS")
    s.need(subprocess.check_output(["git","hash-object",str(g.HELIOS)],text=True).strip()=="345d0b6125034cf0c0432d17cafbc571b02cc688","R84B2_HELIOS")
    s.need(subprocess.check_output(["git","-C","demihead-r80","rev-parse","HEAD"],text=True).strip()=="62db7959dd7cb2854cec9249d5bdb76668491915","R84B2_DEMIHEAD")
    plan=s.pop.check(s.pop.read(s.j.DEST/"plan.json"));r78=s.pop.check(s.pop.read(s.j.DEST/"result.json"))
    s.need(r78["sha256"]==s.R78 and r78["plan_sha256"]==plan["sha256"] and s.pop.head()["sha256"]==s.TARGET,"R84B2_LINEAGE")
    OUT.mkdir(parents=True,exist_ok=False);s.OUT.mkdir(parents=True,exist_ok=False)
    sources=[]
    for i,m in enumerate(plan["eligible_sources"]):
        raw=(Path("registry-r79")/m["path"]).read_bytes();s.need(hashlib.sha256(raw).hexdigest()==m["source_sha256"],"R84B2_SOURCE")
        parts=s.h.split(raw,m["source_sha256"]);s.need(parts is not None,"R84B2_SPLIT")
        _,_,tt,ht=parts;tp=s.OUT/f"doc-{i}-train.txt";hp=s.OUT/f"doc-{i}-held.txt"
        s.q.tokens(tt,tp);s.q.tokens(ht,hp);s.need(s.pop.c.filehash(tp)==m["train_sha256"] and s.pop.c.filehash(hp)==m["held_sha256"],"R84B2_SPLIT_HASH")
        sources.append(m["source_sha256"])
    s.need(len(sources)==4,"R84B2_SOURCES")
    order=("OFF","ON") if rep==0 else ("ON","OFF");arms={};signatures={}
    for mode in order:
        start=time.monotonic();c0=cpu()
        t=g.sample();h=g.helios_decision(t,g.HELIOS);d=g.decide(t,h,4)
        records=[];errors=[];observations=[];argus_cost=0.
        if d["workers"]>=2:
            with cf.ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context("spawn")) as pool:
                pending={pool.submit(s.worker,120+rep,k,2,sources):k for k in range(2)}
                while pending:
                    done,_=cf.wait(pending,timeout=2,return_when=cf.FIRST_COMPLETED)
                    x=g.sample();row={"guardian_sample":x}
                    if mode=="ON":
                        t0=time.process_time();row["argus"]=argus.observe_proc(cpu_warn=max(1.,x["effective_cpu_quota"]));argus_cost+=time.process_time()-t0
                    observations.append(row)
                    for f in done:
                        k=pending.pop(f)
                        try:records.append(f.result())
                        except Exception as e:errors.append({"slot":k,"error":type(e).__name__})
        charged=cpu()-c0;wall=time.monotonic()-start
        rows=[v for w in records for a in w["groups"] for v in a["rows"]]
        labels=[v for w in records for a in w["groups"] for v in a["labels"]]
        complete=len(rows)==40 and len(labels)==32 and not errors
        sig=signature(rows);s.need(len(sig)==len(rows),"R84B2_DUP")
        signatures[mode]=sig
        useful=sum(row["updates"] for w in records for a in w["groups"] for row,label in zip(a["rows"][1:],a["labels"]) if label["gain"]>0 and label["gate"] and row["local_gate"])
        arms[mode]={"complete":complete,"admission":d,"helios":h,"candidates":len(rows),"updates":sum(v["updates"] for v in rows),"local_gate_pass":sum(v["local_gate"] for v in rows),"positive_labels":sum(z["gain"]>0 for z in labels),"positive_protected_updates":useful,"charged_cpu_seconds":charged,"wall_seconds":wall,"argus_cpu_seconds":argus_cost,"argus_calls":sum("argus" in x for x in observations),"observations":observations,"records":records,"errors":errors}
        archive=OUT/("workers-"+mode);archive.mkdir()
        for folder in s.OUT.glob("worker-*"):folder.rename(archive/folder.name)
        print("R84B2_ARM",rep,mode,complete,arms[mode]["updates"],charged,argus_cost,flush=True)
    comparable=all(v["complete"] for v in arms.values());parity=signatures["ON"]==signatures["OFF"] if comparable else None
    on,off=arms["ON"],arms["OFF"]
    s.need(s.pop.head()["sha256"]==s.TARGET,"R84B2_PARENT_CHANGED")
    result=seal({"schema":"janus.module.utility.r84b2a.v1","run":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"],"replicate":rep,"order":list(order),"module":"ARGUS_OPTIONAL_DIAGNOSTIC","module_source_sha256":s.pop.c.filehash(Path("restored/argus_pressure_observer.py")),"arms":arms,"exact_tensor_trace_metric_parity":parity,"gradient_updates":sum(v["updates"] for v in arms.values()),"delta_positive_protected_updates":on["positive_protected_updates"]-off["positive_protected_updates"] if comparable else None,"delta_cpu_seconds":on["charged_cpu_seconds"]-off["charged_cpu_seconds"] if comparable else None,"scope":"observer-only ablation; ARGUS output not consumed by policy; no claim about predictive safety value or independent skill; no change to hard gates; CPU delta includes noise; no candidate custody","authority":False,"production_promotion":False,"gs_delta":0})
    s.pop.write(OUT/"result.json",result)
    print("R84B2_RESULT",rep,result["sha256"],result["gradient_updates"],parity,flush=True)
if __name__=="__main__":main(int(sys.argv[1]))
