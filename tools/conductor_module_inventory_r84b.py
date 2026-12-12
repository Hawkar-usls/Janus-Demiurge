"""R8.4B: one bounded static audit of actual CORE files in existing CONDUCTOR.
No imported legacy modules, no permission changes, no duplicate training.
"""
import hashlib,json,os,re,subprocess,time
from collections import Counter
from pathlib import Path
from janus_model.extensions.temporal_address import seal,verified
from restored.module_auditor import inspect_inventory_source,audit_source
from restored.module_integration_planner import plan
PREVIOUS=Path("janus_model/state/population-r84/49022244314/inventory.json")
RESULT=Path("janus_model/state/population-r84/49022244314/result.json")
OLD_SEAL="41eea587602dcb14c2d11ccc4021e49f7a8ec358381ad907f9fd6be8268181dc"
RESULT_SEAL="79254301a081c373c04334c6284732f20cc4f2cbc5911381cdf066c4d7804eee"
OUT=Path("demiurge/conductor/state/R84B_CORE_INVENTORY")
def need(v,m):
    if not v:raise ValueError(m)
def git(*a):return subprocess.check_output(["git",*a],timeout=60)
def blob(raw):return hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
def main():
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main","R84B_SCOPE")
    # One receipt for this version, not a recurring full-repository scan.
    if (OUT/"result.json").is_file():
        old=json.loads((OUT/"result.json").read_bytes())
        need(verified(old) and old["previous_inventory"]==OLD_SEAL and old["authority"] is False,"R84B_EXISTING")
        print("R84B_REUSE_VERIFIED",old["sha256"],flush=True);return
    t=time.process_time();wall=time.monotonic()
    prior=json.loads(PREVIOUS.read_bytes());result=json.loads(RESULT.read_bytes())
    need(verified(prior) and prior["sha256"]==OLD_SEAL and verified(result) and result["sha256"]==RESULT_SEAL and result["gradient_updates"]==7680,"R84B_PREDECESSOR")
    source=git("rev-parse","HEAD").decode().strip()
    need(source==os.environ["CYCLE_SOURCE_SHA"] and re.fullmatch("[0-9a-f]{40}",source),"R84B_CYCLE_SOURCE")
    rows=[];old_rows={v["path"]:v for v in prior["rows"]}
    for rawline in git("ls-tree","-r","-z",source).split(b"\0"):
        if not rawline:continue
        meta,name=rawline.split(b"\t",1);mode,kind,expected=meta.decode().split();path=name.decode()
        if kind!="blob" or not path.endswith(".py"):continue
        p=Path(path);entry={"path":path,"blob":expected,"identity":"Hawkar-usls/Janus-Demiurge:"+path,"previous_blob":old_rows.get(path,{}).get("blob")}
        if mode not in ("100644","100755") or p.is_symlink() or not p.is_file() or p.stat().st_size>2097152:
            rows.append({**entry,"role":"UNKNOWN","compatibility":"HOLD_FILE_BOUND"});continue
        raw=p.read_bytes();need(blob(raw)==expected,"R84B_SOURCE_DRIFT:"+path)
        entry["raw_sha256"]=hashlib.sha256(raw).hexdigest()
        try:
            audit=inspect_inventory_source(raw.decode("utf-8-sig"),path)
            rows.append({**entry,**audit})
        except UnicodeError:
            rows.append({**entry,"role":"UNPARSEABLE","compatibility":"HOLD_ENCODING","execution_authority":False})
    need(len(rows)>=prior["python_files"] and len({v["identity"] for v in rows})==len(rows),"R84B_CENSUS")
    by={v["path"]:v for v in rows}
    # Real source contract controls, not simulated training data.
    logger=by["janus_logger.py"];need(logger["compatibility"]!="HOLD_PARSE" and logger["role"]=="LIBRARY_OR_UNCLASSIFIED","R84B_LOGGER")
    strict=by["archaeology/nas_early_cores_20261031/mod_model_selector.py"]
    need(strict["role"]=="HISTORICAL_ARCHIVE" and strict["strict_audit_status"]=="PASS_STATIC" and strict["execution_authority"] is False,"R84B_HISTORICAL_CONTROL")
    need(by["restored/argus_pressure_observer.py"]["role"]=="LIBRARY_OR_UNCLASSIFIED" and by["restored/argus_pressure_observer.py"]["strict_audit_status"]=="REJECT","R84B_LIBRARY_CONTROL")
    # An explicit dependency plan for the audit itself only, not inferred imports
    # or authority for a historical module to run.
    manifest=[{"id":mid,"source_sha256":by[p]["raw_sha256"],"dependencies":deps} for mid,p,deps in
      [("AUDITOR","restored/module_auditor.py",[]),("MODULE_INTEGRATOR","restored/module_integration_planner.py",[]),("R84B_INVENTORY","tools/conductor_module_inventory_r84b.py",["AUDITOR","MODULE_INTEGRATOR"])]]
    integration=plan(manifest);need(integration["status"]=="PLAN_ONLY" and integration["authority"]["executes_code"] is False,"R84B_PLAN")
    r=seal({"schema":"janus.demiurge.core_organogenesis.r84b.inventory.v1","run":os.environ["GITHUB_RUN_ID"],"revision":source,"previous_inventory":OLD_SEAL,"previous_stress":RESULT_SEAL,"python_files":len(rows),"roles":dict(Counter(v["role"] for v in rows)),"compatibilities":dict(Counter(v["compatibility"] for v in rows)),"strict_audit_statuses":dict(Counter(v.get("strict_audit_status","NOT_AUDITED") for v in rows)),"removed_paths":sorted(set(old_rows)-set(by)),"logger_repair":{"original_blob":old_rows["janus_logger.py"]["blob"],"current_blob":logger["blob"],"parse_pass":True},"plan":integration,"rows":rows,"cpu_seconds":time.process_time()-t,"wall_seconds":time.monotonic()-wall,"scope":"tracked current sources; static path and AST role hints, original admission unchanged, no arbitrary import or execution, no full history or dependency closure, no candidate activation, no training","authority":False,"gradient_updates":0,"gs_delta":0})
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"result.json").open("x",encoding="utf-8") as f:json.dump(r,f,sort_keys=True,ensure_ascii=True,allow_nan=False,separators=(",",":"));f.write("\n")
    print("R84B_INVENTORY",json.dumps({k:r[k] for k in ("python_files","roles","compatibilities","cpu_seconds","sha256")},sort_keys=True),flush=True)
if __name__=="__main__":main()
