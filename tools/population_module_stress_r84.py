"""R8.4 bounded multi-module live stress using original R79 G3 workers.
Only explicit reviewed read-only/diagnostic APIs execute; all others remain HOLD.
"""
import concurrent.futures as cf,hashlib,json,multiprocessing as mp,os,sys,time,subprocess
from pathlib import Path
from tools import population_hardware_guardian_r80 as g
from restored import argus_pressure_observer as argus,technoviking_event_loop_observer as techno,metric_trend_forecaster as trend,maxwell_compactor as maxwell,hephaestus_storage_analyzer as heph,synapse_graph_integrity as synapse,module_identity,ghost_rider_adversarial_challenger as ghost
from janus_model.extensions.temporal_address import seal
s=g.s
def main(shard):
    s.need(os.environ["GITHUB_REPOSITORY"]=="Hawkar-usls/Janus-Demiurge" and os.environ["GITHUB_REF"]=="refs/heads/main" and os.environ["GITHUB_RUN_ATTEMPT"]=="1","R84_SCOPE")
    s.need(0<=shard<16,"R84_SHARD")
    s.need(subprocess.check_output(["git","hash-object",str(g.HELIOS)],text=True).strip()=="345d0b6125034cf0c0432d17cafbc571b02cc688","R84_HELIOS")
    s.need(subprocess.check_output(["git","-C","demihead-r80","rev-parse","HEAD"],text=True).strip()=="62db7959dd7cb2854cec9249d5bdb76668491915","R84_DEMIHEAD")
    prior=s.pop.check(s.pop.read(s.j.DEST/"result.json"));plan=s.pop.check(s.pop.read(s.j.DEST/"plan.json"))
    s.need(prior["sha256"]==s.R78 and prior["plan_sha256"]==plan["sha256"] and s.pop.head()["sha256"]==s.TARGET,"R84_PARENT")
    s.need(s.exact.search_mode(0.,0)=="COLD_JUXTAPOSE_FULL","R84_MODE")
    s.OUT.mkdir(parents=True,exist_ok=False);sources=[]
    for i,meta in enumerate(plan["eligible_sources"]):
        raw=(Path("registry-r79")/meta["path"]).read_bytes();s.need(hashlib.sha256(raw).hexdigest()==meta["source_sha256"],"R84_SOURCE")
        parts=s.h.split(raw,meta["source_sha256"]);s.need(parts is not None,"R84_SPLIT")
        _,_,tt,ht=parts;tp=s.OUT/f"doc-{i}-train.txt";hp=s.OUT/f"doc-{i}-held.txt"
        s.q.tokens(tt,tp);s.q.tokens(ht,hp);s.need(s.pop.c.filehash(tp)==meta["train_sha256"] and s.pop.c.filehash(hp)==meta["held_sha256"],"R84_SPLIT_HASH");sources.append(meta["source_sha256"])
    s.need(len(sources)==4,"R84_SOURCES")
    t=g.sample();helios=g.helios_decision(t,g.HELIOS);decision=g.decide(t,helios,4)
    workers=min(3,decision["workers"]);observations=[];lag=[];records=[];errors=[]
    forecast=trend.MetricTrendForecaster()
    prev_prediction=None;prediction_errors=[]
    def observe():
        nonlocal prev_prediction
        cpu=time.process_time();x=g.sample();a=argus.observe_proc(cpu_warn=max(1.,x["effective_cpu_quota"]))
        load=a["load"]["load_1m"];mem=a["memory"]["mem_percent"]
        if prev_prediction is not None:prediction_errors.append({"predicted":prev_prediction,"actual":load,"abs_error":abs(prev_prediction-load)})
        f=forecast.step(load,mem);prev_prediction=f["predicted_score"]
        observations.append({"guest":x,"argus":a,"tachyon":f,"observer_cpu_seconds":time.process_time()-cpu})
    observe()
    if workers:
        with cf.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn")) as pool:
            pending={pool.submit(s.worker,90+shard,slot,workers,sources):slot for slot in range(workers)}
            while pending:
                before=time.monotonic();done,_=cf.wait(pending,timeout=5,return_when=cf.FIRST_COMPLETED)
                if not done:lag.append(max(0.,(time.monotonic()-before-5.)*1000.))
                observe()
                for f in done:
                    slot=pending.pop(f)
                    try:records.append(f.result())
                    except Exception as e:errors.append({"slot":slot,"error_class":type(e).__name__})
    rows=[v for w in records for cohort in w["groups"] for v in cohort["rows"]]
    labels=[v for w in records for cohort in w["groups"] for v in cohort["labels"]]
    s.need(len({v["id"] for v in rows})==len({v["tensor"] for v in rows})==len(rows),"R84_UNIQUE")
    # Actual provenance graph from this run, not fabricated task data.
    graph={"nodes":[{"id":"CORE","type":"root"}]+[{"id":v["id"],"type":"artifact"} for v in rows],"links":[{"source":"CORE","target":v["id"]} for v in rows]}
    module_receipts={"ARGUS":{"samples":len(observations)},"TACHYON_TREND":{"forecasts":len(observations),"errors":prediction_errors},"TECHNOVIKING":techno.observe_lag(lag),"MAXWELL":maxwell.compact_records(rows,source="R84_actual_candidates"),"HEPHAESTUS":heph.scan_metadata(s.OUT,max_files=4096),"SYNAPSE":synapse.analyze(graph),"MODULE_IDENTITY":module_identity.identity_receipt("restored/argus_pressure_observer.py"),"GHOST_RIDER":ghost.prepare_challenge("R84 locally protected candidates imply independent skill gain",source_ref=os.environ["GITHUB_RUN_ID"]),"HELIOS":helios,"DEMI_HEAD":decision}
    # Do not count challenge preparation as an independent critical exam.
    result=seal({"schema":"janus.demiurge.module_stress.r84.shard.v1","run":os.environ["GITHUB_RUN_ID"],"attempt":1,"shard":shard,"machine_id_sha256":hashlib.sha256(Path("/etc/machine-id").read_bytes()).hexdigest(),"source_commit":os.environ["GITHUB_SHA"],"parent":s.TARGET,"sources":sources,"workers":workers,"records":records,"errors":errors,"candidates":len(rows),"updates":sum(v["updates"] for v in rows),"full_model_parameters":446208,"mode":"COLD_JUXTAPOSE_FULL","observations":observations,"module_receipts":module_receipts,"authority":False,"production_promotion":False,"gs_delta":0})
    s.pop.write(s.OUT/"shard.json",result);print("R84_SHARD",shard,workers,len(rows),result["updates"],result["sha256"],flush=True)
if __name__=="__main__":main(int(sys.argv[1]))
