"""GRAF R1.1: prewarm real Unified Memory index; exact-source replay only."""
import argparse,hashlib,importlib.util,json,os,pathlib,re,subprocess,time
from datetime import datetime,timezone
from tools.conductor_organism_observation import gh_read
from janus_model.extensions.temporal_address import seal,verified
from janus_model.memory_admission import choose_topic
SOURCE="8090981f5eaf955ce8b7f372edf75c765a5a1ca2"
REPO="Hawkar-usls/janus-meta-registry"
ROOT="Hawkar-usls/Janus-Demiurge"
HISTORY=((48434781005,148770596356),(48435633162,148773610623),(48436679537,148777270906),(48492033524,148965016632))
LIMIT=1024**3
def req(x,why):
    if not x:raise ValueError(why)
def hashfile(p):
    req(p.is_file() and not p.is_symlink() and 0<p.stat().st_size<=LIMIT,"FILE_BOUND")
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def engine(root):
    path=root/"experiments/unified-memory-v2/janus_unified_memory.py"
    req(subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()==SOURCE,"SOURCE_COMMIT")
    req(not subprocess.check_output(["git","-C",str(root),"status","--porcelain"],text=True).strip(),"SOURCE_DIRTY")
    spec=importlib.util.spec_from_file_location("original_memory",path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m,hashfile(path)
def measured(fn,*args):
    t=time.perf_counter_ns();v=fn(*args);return v,time.perf_counter_ns()-t
def history():
    rows=[]
    for rid,jid in HISTORY:
        run=gh_read(f"repos/{ROOT}/actions/runs/{rid}")
        req(isinstance(run,dict) and run["conclusion"]=="success" and run["path"]==".github/workflows/janus-native-model.yml" and run["head_branch"]=="main","RUN_BINDING")
        job=gh_read(f"repos/{ROOT}/actions/jobs/{jid}")
        req(isinstance(job,dict) and job["run_id"]==rid and job["conclusion"]=="success" and job["name"]=="native","JOB_BINDING")
        log=subprocess.check_output(["gh","run","view",str(rid),"--repo",ROOT,"--job",str(jid),"--log"],text=True,timeout=60)
        matches=re.findall(r"JANUS_MEMORY_V2=(ADMITTED_TRAIN_SOURCE_CANDIDATES|EMPTY_SEARCH) admitted=(\d+)",log)
        req(len(set(matches))==1,"MEMORY_REQUEST_EVIDENCE")
        status,n=matches[0];rows.append({"run_id":rid,"job_id":jid,"outcome":status,"admitted_count":int(n),"topic":choose_topic(str(rid),run["event"])})
    return rows
def logical(m,db):
    c=m.view(db)
    try:
        digest=hashlib.sha256()
        for table,order in (("metadata","k"),("documents","id"),("edges","source_id,target_id,kind,pointer")):
            for row in c.execute("SELECT * FROM "+table+" ORDER BY "+order):
                digest.update(json.dumps(row,ensure_ascii=False,separators=(",",":")).encode()+b"\n")
        return digest.hexdigest()
    finally:c.close()
def queries(m,db,rows):
    return [{"run_id":r["run_id"],"topic":r["topic"],"results":m.search(db,r["topic"],8)} for r in rows]
def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,sort_keys=True,indent=2)+"\n")
def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["seed","compare"]);p.add_argument("--source",type=pathlib.Path,required=True);p.add_argument("--cache",type=pathlib.Path,required=True);p.add_argument("--out",type=pathlib.Path,required=True);a=p.parse_args()
    m,code=engine(a.source.resolve());db=a.cache/"index.sqlite";receipt=a.cache/"seed.json"
    if a.mode=="seed":
        rows=history();head=gh_read(f"repos/{REPO}/commits/main")
        req(isinstance(head,dict) and re.fullmatch("[0-9a-f]{40}",head["sha"]),"LIVE_SOURCE_UNKNOWN")
        forecast=seal({"schema":"janus.graf.r11.demand_forecast.v1","issued_at":datetime.now(timezone.utc).isoformat(),"issued_run_id":os.environ["GITHUB_RUN_ID"],"target":"first future main Native Model workflow created after forecast artifact publication","expected_request":"Unified Memory index","expected_source":head["sha"],"history":rows,"method":"HISTORICAL_REQUEST_PERSISTENCE_BASELINE","domain_trained_tachyon":False,"confidence":None,"production_prefetch":False,"authority_delta":0})
        write(a.out/"forecast.json",forecast)
        a.cache.mkdir(parents=True,exist_ok=True)
        _,build_ns=measured(m.build,a.source,db);verification,verify_ns=measured(m.verify,a.source,db)
        report=seal({"schema":"janus.graf.r11.seed.v1","source":SOURCE,"engine_sha256":code,"index_sha256":hashfile(db),"index_bytes":db.stat().st_size,"logical_sha256":logical(m,db),"verification":verification,"historical_queries":rows,"queries":queries(m,db,rows),"build_ns":build_ns,"verify_ns":verify_ns,"forecast_sha256":forecast["sha256"],"authority_delta":0})
        write(receipt,report);write(a.out/"seed.json",report)
        print("GRAF_R11_SEED",json.dumps({k:report[k] for k in ("index_bytes","build_ns","verify_ns","sha256","forecast_sha256")}))
        with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write("seed_sha="+report["sha256"]+"\n")
    else:
        report=json.loads(receipt.read_bytes())
        req(verified(report) and report["sha256"]==os.environ["EXPECTED_SEED_SHA"] and report["source"]==SOURCE and report["engine_sha256"]==code and hashfile(db)==report["index_sha256"],"CACHE_BINDING")
        v,verify_ns=measured(m.verify,a.source,db);req(v==report["verification"],"CACHE_SOURCE_PARITY")
        cold=a.out/"cold.sqlite";a.out.mkdir(parents=True,exist_ok=True)
        _,build_ns=measured(m.build,a.source,cold);fresh,cold_verify_ns=measured(m.verify,a.source,cold)
        req(v==fresh and logical(m,db)==logical(m,cold)==report["logical_sha256"],"LOGICAL_PARITY")
        q=queries(m,db,report["historical_queries"])
        req(q==queries(m,cold,report["historical_queries"])==report["queries"],"QUERY_PARITY")
        cold.unlink()
        result=seal({"schema":"janus.graf.r11.index_cache_exam.v1","status":"PASS_INDEX_AND_REAL_QUERY_PARITY","source":SOURCE,"seed_sha256":report["sha256"],"index_bytes":report["index_bytes"],"historical_queries":len(q),"indexed_json":v["indexed_json"],"cold_build_ns":build_ns,"cold_verify_ns":cold_verify_ns,"cached_verify_ns":verify_ns,"restore_ns":int(os.environ["RESTORE_NS"]),"source_checkout_cost_excluded":True,"future_demand_resolved":False,"production_admitted":False,"paid_calls":0,"authority_delta":0,"gs_delta":0})
        write(a.out/"exam.json",result);print("GRAF_R11_EXAM",json.dumps(result,sort_keys=True))
if __name__=="__main__":main()
