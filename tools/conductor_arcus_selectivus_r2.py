"""ARCUS R2: bounded read-only research on next ten native SCOUT receipts.
Frozen estimator: META REGISTRY INTERIOR SELECTIVUS R1 protocol and independent replay.
No training, providers, new runner, scheduling or promotion authority.
"""
import json
import math
import os
import re
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path
from janus_model.extensions.temporal_address import seal, verified
from tools.conductor_resource_scouts_r85a import features

ROOT = Path("demiurge/conductor/state")
HEAD = ROOT / "R85_RESOURCE_SCOUTS/head.json"
SENSE = ROOT / "R83_RESOURCE_SENSE"
OUT = ROOT / "ARCUS_SELECTIVUS_R2"
CUTOFF = ("49098313925", "6f68f6ada1ef4979e6495ac0d34d7e89fc73b188adaa1724af40892943e0bedc")
PROTOCOL = "https://github.com/Hawkar-usls/janus-meta-registry/blob/2369523603a922d194ea4bdc2fb5203b0261c75c/data/JANUS-ARCUS-INTERIOR-SELECTIVUS-R1-INDEPENDENT-REPLAY-2026-12-13.json"
ARMS = ("PERSISTENCE", "NATIVE_RESIDUAL", "STATE", "SELECTIVUS")
CANDIDATES = ("PERSISTENCE", "MEAN_DELTA", "STATE", "PRESSURE", "FULL")
CHANNELS = ("CPU", "RAM")
MAX_BYTES = 5_000_000
MAX_SAMPLES = 512
MAX_CHAIN = 64

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def read(path):
    require(not path.is_symlink() and path.is_file(), "MISSING_RECEIPT")
    require(0 < path.stat().st_size <= MAX_BYTES, "RECEIPT_SIZE")
    obj = json.loads(path.read_bytes())
    require(verified(obj), "RECEIPT_SEAL")
    return obj

def unit(x):
    return type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1

def same(a, b):
    return unit(a) and unit(b) and abs(a-b) <= 1e-12

def events(receipt):
    samples = receipt["samples"]
    require(len(samples) == receipt["sample_count"] <= MAX_SAMPLES, "SAMPLE_BOUND")
    stamps = [s["monotonic_ns"] for s in samples]
    require(all(type(s) is int for s in stamps) and all(a < b for a,b in zip(stamps,stamps[1:])), "MONOTONIC")
    index = {s:i for i,s in enumerate(stamps)}
    rows, excluded = [], {}
    def skip(reason):
        excluded[reason] = excluded.get(reason,0)+1
    for i,row in enumerate(samples):
        e = (row.get("resource_scouts_r85a") or {}).get("realized")
        if not e:
            skip("NO_REALIZED_FORECAST")
            continue
        try:
            j = index[e["forecast_stamp_ns"]]
            require(0 < j < i and e["realized_stamp_ns"] == stamps[i], "STAMP_BIND")
            src = samples[j]["resource_scouts_r85a"]
            require(src["forecast_stamp_ns"] == stamps[j] and src["authority"] is False, "FORECAST_BIND")
            h = src["horizon_seconds"]
            require(type(h) in (int,float) and math.isfinite(h) and h>0, "HORIZON")
            v = features(samples[j-1],samples[j])
            require(v is not None and len(v)==6 and all(unit(x) for x in v), "FEATURES")
            targets = {}
            for k,c in enumerate(CHANNELS):
                f=e["forecasts"][c]
                require(same(v[k],f["persistence"]) and same(src["prediction"][c],f["predicted"]) and same(src["residual_prediction"][c],f["residual"]["predicted"]) and unit(f["actual"]), "NATIVE_BIND")
                targets[c]={"base":f["persistence"],"actual":f["actual"],"native":f["residual"]["predicted"]}
            rows.append({"forecast":stamps[j],"realized":stamps[i],"horizon":h,"features":v,"targets":targets})
        except (KeyError, TypeError, ValueError, IndexError, ZeroDivisionError) as exc:
            skip("INVALID_PAIR_"+type(exc).__name__)
    require(len({r["forecast"] for r in rows})==len(rows), "REPLAY_DUPLICATE")
    return rows,excluded

def chain():
    head=read(HEAD)
    require(head["authority"] is False and head["schema"]=="janus.resource.scouts.r85a.v1.head", "HEAD_AUTHORITY")
    run,expected=head["run"],head["receipt_sha256"]
    newest=run
    receipts=[]
    seen=set()
    for _ in range(MAX_CHAIN+1):
        if (run,expected)==CUTOFF:
            return newest,list(reversed(receipts))
        require(re.fullmatch(r"[0-9]+",run) and run not in seen and run!=CUTOFF[0], "CHAIN_ID")
        seen.add(run)
        r=read(SENSE/(run+"-1.json"))
        require(r["run"]==run and r["attempt"]=="1" and r["sha256"]==expected and r["authority_delta"]==0 and r["gs_delta"]==0, "CHAIN_BIND")
        scout=r["resource_scouts_r85a"]
        require(scout["authority"] is False, "SCOUT_AUTHORITY")
        receipts.append(r)
        p=scout["parent"]
        require(isinstance(p,dict), "MISSING_PARENT")
        run,expected=p["run"],p["receipt_sha256"]
    raise ValueError("CHAIN_LIMIT")

def clip(x):
    return max(0.,min(1.,x))

def evaluate(blocks, arm):
    start=time.process_time_ns()
    results=[]
    for block in blocks:
        history=[]
        for q in block["rows"]:
            pool=[r for r in history if r["horizon"]==q["horizon"] and r["realized"]<=q["forecast"]]
            def nearest(indices):
                return sorted(pool,key=lambda r:(sum((r["features"][i]-q["features"][i])**2 for i in indices),-r["realized"],-r["forecast"]))[:3]
            neighbors={}
            if len(pool)>=3:
                if arm in ("STATE","SELECTIVUS"):
                    neighbors["STATE"]=nearest((0,1))
                if arm=="SELECTIVUS":
                    neighbors["PRESSURE"]=nearest((2,3,4,5))
                    neighbors["FULL"]=nearest(range(6))
                    neighbors["MEAN_DELTA"]=pool
            record={"run":block["run"],"forecast":q["forecast"],"realized":q["realized"],"horizon":q["horizon"],"targets":{}}
            hist={**q,"errors":{}}
            for c in CHANNELS:
                t=q["targets"][c]
                base,actual=t["base"],t["actual"]
                preds={"PERSISTENCE":base}
                if arm=="NATIVE_RESIDUAL":
                    preds[arm]=t["native"]
                if arm in ("STATE","SELECTIVUS"):
                    for k in (("STATE",) if arm=="STATE" else CANDIDATES[1:]):
                        ns=neighbors.get(k,[])
                        preds[k]=clip(base+statistics.median(r["targets"][c]["actual"]-r["targets"][c]["base"] for r in ns)) if ns else base
                selected=arm
                if arm=="SELECTIVUS":
                    selected=min(CANDIDATES,key=lambda k:(sum(r["errors"][c][k] for r in pool)/len(pool),CANDIDATES.index(k))) if len(pool)>=3 else "PERSISTENCE"
                prediction=preds[selected]
                record["targets"][c]={"actual":actual,"prediction":prediction,"selected":selected}
                hist["errors"][c]={k:abs(v-actual) for k,v in preds.items()}
            history.append(hist)
            results.append(record)
    cpu=time.process_time_ns()-start
    return {"arm":arm,"process_cpu_ns":cpu,"peak_process_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"trace":results,"cost_scope":"prediction and history maintenance including trace allocation; excludes input parsing; RSS includes Python interpreter and input; native residual is recorded forecast lookup only"}

def worker(arm):
    require(arm in ARMS,"ARM")
    resource.setrlimit(resource.RLIMIT_CPU,(10,10))
    resource.setrlimit(resource.RLIMIT_AS,(256*1024*1024,256*1024*1024))
    blocks=json.load(sys.stdin)
    print(json.dumps(evaluate(blocks,arm),allow_nan=False,separators=(",",":")))

def metrics(bench):
    out={}
    for c in CHANNELS:
        out[c]={}
        for arm,b in bench.items():
            by={}
            for r in b["trace"]:
                x=r["targets"][c]
                by.setdefault(r["run"],[]).append(abs(x["prediction"]-x["actual"]))
            if not by:
                continue
            mae={k:statistics.mean(v) for k,v in by.items()}
            all_errors=[x for v in by.values() for x in v]
            base={k:statistics.mean([abs(r["targets"][c]["prediction"]-r["targets"][c]["actual"]) for r in bench["PERSISTENCE"]["trace"] if r["run"]==k]) for k in by}
            native={k:statistics.mean([abs(r["targets"][c]["prediction"]-r["targets"][c]["actual"]) for r in bench["NATIVE_RESIDUAL"]["trace"] if r["run"]==k]) for k in by}
            out[c][arm]={"n":len(all_errors),"mae":statistics.mean(all_errors),"rmse":math.sqrt(statistics.mean(x*x for x in all_errors)),"macro_run_mae":statistics.mean(mae.values()),"by_run_mae":mae,"paired_gain_vs_persistence":{k:base[k]-v for k,v in mae.items()},"paired_gain_vs_native":{k:native[k]-v for k,v in mae.items()}}
    return out

def main():
    terminal=OUT/"complete.json"
    if terminal.exists():
        prior=read(terminal)
        require(prior["protocol"]==PROTOCOL and prior["cutoff"]=={"run":CUTOFF[0],"receipt":CUTOFF[1]} and prior["valid_runs"]==10 and prior["authority"] is False,"TERMINAL_BIND")
        print("ARCUS_R2 frozen cohort already completed",prior["head"])
        return
    newest,receipts=chain()
    if not receipts:
        print("ARCUS_R2 HOLD 0/10; cutoff unchanged")
        return
    target=OUT/(newest+".json")
    if target.exists():
        require(read(target)["head"]==newest,"EXISTING_RESULT")
        print("ARCUS_R2 existing receipt",newest)
        return
    blocks=[]
    excluded=[]
    sources=[]
    for r in receipts:
        if len(blocks)==10:
            break
        run=r["run"]
        rows,skipped=events(r)
        source={"run":run,"receipt_sha256":r["sha256"],"paired":len(rows),"excluded":skipped,"status":r["status"]}
        sources.append(source)
        if r["status"]!="OBSERVED" or not rows:
            excluded.append({"run":run,"reason":"NOT_OBSERVED_OR_NO_VALID_PAIRS"})
            continue
        blocks.append({"run":run,"rows":rows})
    n=sum(len(b["rows"]) for b in blocks)
    report={"schema":"janus.arcus.interior.selectivus.r2.v1","protocol":PROTOCOL,"head":newest,"cutoff":{"run":CUTOFF[0],"receipt":CUTOFF[1]},"sources":sources,"excluded_receipts":excluded,"valid_runs":len(blocks),"paired_observations":n,"authority":False,"gradient_updates_new":0,"gs_delta":0}
    if len(blocks)<10:
        report.update(status="HOLD_INCOMPLETE_FROZEN_COHORT",metrics=None)
    else:
        target=terminal
        # Never change cohort or tune based on result. No benchmark on partial cohorts.
        data=json.dumps(blocks,allow_nan=False,separators=(",",":"))
        require(len(data.encode())<=8_000_000,"BENCH_INPUT_BOUND")
        bench={}
        for arm in ARMS:
            out=subprocess.run([sys.executable,"-m","tools.conductor_arcus_selectivus_r2","--arm",arm],input=data,text=True,capture_output=True,timeout=20,check=True)
            bench[arm]=json.loads(out.stdout)
        report.update(status="COMPLETE_REPLAY__ADMISSION_HOLD" if n>=100 else "HOLD_BELOW_100_PAIRS",metrics=metrics(bench),benchmarks=bench,limitations=["Native residual cost is replay lookup, not actual MLP inference/training cost; equal compute not established.","Independent examiner and useful exchange labels absent.","Only guest infrastructure coordinates. No authority or production changes."])
    OUT.mkdir(parents=True,exist_ok=True)
    with target.open("x",encoding="utf-8") as f:
        json.dump(seal(report),f,sort_keys=True,allow_nan=False)
        f.write("\n")
    print("ARCUS_R2",report["status"],len(blocks),n)

if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--arm":
        worker(sys.argv[2])
    else:
        main()
