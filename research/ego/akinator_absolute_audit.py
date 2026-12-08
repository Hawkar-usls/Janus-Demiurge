"""Read-only evidence audit. Original EGO remains shadow, no independent signature."""
import argparse,collections,hashlib,io,json,os,subprocess,sys,zipfile
from pathlib import Path

def sha(b):return hashlib.sha256(b).hexdigest()
def blob(b):return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
def gh(path):
    return subprocess.check_output(["gh","api",path],stderr=subprocess.PIPE,timeout=120)
def audit_one(a):
    result={**a,"integrity":"HOLD","reports":[]}
    try:
        meta=json.loads(gh("repos/"+a["repo"]+"/actions/artifacts/"+str(a["id"])))
        assert meta["workflow_run"]["id"]==a["run"] and meta["workflow_run"]["head_sha"]==a["head"]
        assert meta["digest"]=="sha256:"+a["digest"] and not meta["expired"]
        raw=gh("repos/"+a["repo"]+"/actions/artifacts/"+str(a["id"])+"/zip")
        assert sha(raw)==a["digest"]
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            assert len(z.infolist())<=10000 and sum(x.file_size for x in z.infolist())<=200*1024*1024
            assert z.testzip() is None
            result["members"]=[{"path":x.filename,"bytes":x.file_size} for x in z.infolist()]
            for x in z.infolist():
                if x.is_dir() or x.file_size>16*1024*1024 or not x.filename.endswith(".json"):continue
                base=Path(x.filename).name
                if base not in ("report.json","result.json","summary.json","exam.json","audit.json","receipt.json") and not base.endswith(("_result.json","-result.json","_report.json","-report.json")):continue
                b=z.read(x);d=json.loads(b)
                if isinstance(d,dict):result["reports"].append({"path":x.filename,"sha256":sha(b),"data":d})
        result["integrity"]="VERIFIED_ZIP_AND_RUN_BINDING"
        result["report_status"]="AVAILABLE" if result["reports"] else "HOLD_REPORT_NOT_IDENTIFIED"
    except (subprocess.CalledProcessError,subprocess.TimeoutExpired,KeyError,AssertionError,ValueError,OSError,zipfile.BadZipFile) as e:
        result["error_type"]=type(e).__name__
    return result
def registry(path,snapshot):
    assert subprocess.check_output(["git","-C",str(path),"rev-parse","HEAD"],text=True).strip()==snapshot
    files=[x.decode() for x in subprocess.check_output(["git","-C",str(path),"ls-files","-z"]).split(b"\0") if x.endswith(b".json")]
    issues=[];n=0
    for name in files:
        b=(path/name).read_bytes();dups=[]
        def pairs(p):
            d={}
            for k,v in p:
                if k in d:dups.append(k)
                d[k]=v
            return d
        try:
            json.loads(b.decode("utf-8-sig"),object_pairs_hook=pairs)
            if dups:issues.append({"path":name,"kind":"DUPLICATE_KEYS","keys":sorted(set(dups))[:32],"sha256":sha(b),"git_blob":blob(b)})
            else:n+=1
        except (ValueError,UnicodeError) as e:
            issues.append({"path":name,"kind":"INVALID_JSON_OR_ENCODING","exception":type(e).__name__,"line":getattr(e,"lineno",None),"column":getattr(e,"colno",None),"sha256":sha(b),"git_blob":blob(b)})
    return {"snapshot":snapshot,"seen":len(files),"valid_unique_keys":n,"issues":issues,"repair_policy":"No automated rewrite. Inspect raw duplicate values and historical provenance; conflicting values remain HOLD."}
def pick(lanes,lane,keys):
    for r in lanes[lane]["reports"]:
        d=r["data"]
        if all(k in d for k in keys):return d
    return None
def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(Path(a.manifest).read_text());ep=Path(a.ego)/"research/ego"
    for name,k in (("critic.py","critic_blob"),("incorruptible.py","incorruptible_blob")):
        assert blob((ep/name).read_bytes())==manifest["original_ego"][k]
    sys.path.insert(0,str(ep));import critic,incorruptible
    lanes={}
    for item in manifest["artifacts"]:
        r=audit_one(item);lanes[item["lane"]]=r
        print("EGO_LANE "+json.dumps({"lane":item["lane"],"integrity":r["integrity"],"reports":[x["path"] for x in r["reports"]],"error":r.get("error_type")}),flush=True)
    reg=registry(Path(a.registry),manifest["registry_snapshot"]);write(out/"registry-issues.json",reg)
    print("EGO_REGISTRY "+json.dumps(reg,ensure_ascii=True),flush=True)
    r13=pick(lanes,"NEURALESE_R13",["summary","checks","retention"])
    r14=pick(lanes,"CAUSAL_R14B",["branch_summary","resolution","forecast","checks"])
    r15=pick(lanes,"CURIOSITY_R15B",["forecast_test","summary","checks"])
    findings=[]
    def finding(name,passed,detail,source):
        findings.append({"criterion":name,"verdict":"UNKNOWN" if passed is None else "PASS_BOUNDED" if passed else "FAIL","detail":detail,"source":source})
    if r13:
        s=r13["summary"];finding("bounded_language_bridge",all(r13["checks"].values()),{"learned":s["learned_jla"],"heuristic":s["heuristic_jla"],"retention":r13["retention"]},"NEURALESE_R13")
        finding("question_efficiency_vs_heuristic",s["learned_jla"]["model_cpu_ns"]<=s["heuristic_jla"]["model_cpu_ns"],{"learned_cpu_ns":s["learned_jla"]["model_cpu_ns"],"heuristic_cpu_ns":s["heuristic_jla"]["model_cpu_ns"]},"NEURALESE_R13")
    else:finding("bounded_language_bridge",None,"report unavailable","NEURALESE_R13")
    if r14:
        s=r14["branch_summary"];f=r14["forecast"]
        finding("causal_generalization",r14["checks"]["paired_branch_90pct"] and r14["checks"]["causal_ablation"],s,"CAUSAL_R14B")
        finding("causal_resolution_gain",r14["resolution"]["learned"]["verified_solutions"]>r14["resolution"]["frozen"]["verified_solutions"],r14["resolution"],"CAUSAL_R14B")
        finding("conditional_forecast_superiority",f["brier"]<f["partition_brier"],f,"CAUSAL_R14B")
        finding("historical_tachyon_superiority",f["historical_coverage"]>0 and f["historical_correct"]>f["historical_matched_partition_correct"],f,"CAUSAL_R14B")
        finding("protected_retention",r14["checks"]["old_question_retention"] and r14["checks"]["language_retention"],r14["retention"],"CAUSAL_R14B")
    else:finding("causal_generalization",None,"report unavailable","CAUSAL_R14B")
    if r15:
        finding("curiosity_acquisition_efficiency",r15["checks"]["acquisition_efficiency"],r15["summary"],"CURIOSITY_R15B")
        finding("curiosity_retention",r15["checks"]["retention"],r15["summary"],"CURIOSITY_R15B")
        finding("curiosity_forecast_superiority",r15["checks"]["forecast_nonregression"] and r15["checks"]["nontrivial_forecast_gain"],r15["forecast_test"],"CURIOSITY_R15B")
    else:finding("curiosity_acquisition_efficiency",None,"report unavailable","CURIOSITY_R15B")
    finding("registry_structural_integrity",not reg["issues"],{"seen":reg["seen"],"issues":len(reg["issues"])},"PINNED_REGISTRY")
    finding("native_open_world_speech",None,"not tested by bounded grammar","SCOPE")
    finding("independent_custody",None,"no enrolled independent trust root or signed exam receipt","EGO_ORIGINAL")
    # Original EGO treats every reported observation as unverified, not a signed exam.
    target=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    observations={}
    for exam,criterion in (("NATIVE_LANGUAGE","bounded_language_bridge"),("SEMANTIC_UNDERSTANDING","causal_generalization"),("CONTINUAL_LEARNING","protected_retention"),("RESOURCE_INDEPENDENCE","question_efficiency_vs_heuristic")):
        matches=[x for x in findings if x["criterion"]==criterion]
        if matches and matches[0]["verdict"]!="UNKNOWN":
            v=matches[0];observations[exam]={"verdict":"PASS" if v["verdict"]=="PASS_BOUNDED" else "FAIL","receipt_sha256":critic.seal(v),"change_sha":target}
    review=critic.review(target,observations)
    # No reported result is promoted into verified input of R1.2.
    plan=incorruptible.shadow_plan({},budget=0)
    report={"status":"EGO_EVIDENCE_AUDIT__HOME_HOLD","target":target,"scope":manifest["scope"],"artifact_total":len(lanes),"verified_artifacts":sum(r["integrity"]=="VERIFIED_ZIP_AND_RUN_BINDING" for r in lanes.values()),"reports_identified":sum(bool(r["reports"]) for r in lanes.values()),"findings":findings,"registry":reg,"original_ego":review,"original_shadow_plan":plan,"new_score":None,"independent_exam":False,"gs_delta":0,"home":"HOLD","paid_calls":0,"pc_used":False}
    write(out/"evidence.json",lanes);write(out/"report.json",report)
    print("EGO_AUDIT "+json.dumps({"status":report["status"],"verified_artifacts":report["verified_artifacts"],"artifact_total":report["artifact_total"],"reports_identified":report["reports_identified"],"findings":[{"criterion":x["criterion"],"verdict":x["verdict"]} for x in findings],"original_verdicts":{k:v["verdict"] for k,v in review["results"].items()},"ego_tears":review["ego_tears"],"new_score":None,"gs_delta":0,"home":"HOLD"},ensure_ascii=True),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("manifest","ego","registry","out"):p.add_argument("--"+k,required=True)
    main(p.parse_args())
