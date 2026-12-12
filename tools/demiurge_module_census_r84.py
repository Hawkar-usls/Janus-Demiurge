"""Static census of tracked code, old CORE imports and historical module lineages.
No unreviewed module imported or executed by this census.
"""
import ast,hashlib,json,re,subprocess,os
from pathlib import Path
from collections import Counter
from restored.module_auditor import audit_source
from restored.module_identity import collision_groups
from janus_model.extensions.temporal_address import seal
def git(*a):return subprocess.check_output(["git",*a])
def main():
    rows=[];core_imports=[];history=[]
    for line in git("ls-tree","-r","-z","HEAD").split(b"\0"):
        if not line:continue
        meta,p=line.split(b"\t",1);mode,kind,blob=meta.decode().split();p=p.decode()
        if kind!="blob" or not p.endswith(".py"):continue
        raw=Path(p).read_bytes()
        if len(raw)>2097152:rows.append({"path":p,"blob":blob,"status":"HOLD_SIZE"});continue
        sha=hashlib.sha256(raw).hexdigest()
        try:
            src=raw.decode("utf-8-sig");tree=ast.parse(src)
            receipt=audit_source(src)
            defs=[n.name for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))]
            imports=sorted({n.module or "" for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)}|{a.name for n in ast.walk(tree) if isinstance(n,ast.Import) for a in n.names})
            abi=[]
            if any(isinstance(n,ast.AsyncFunctionDef) and n.name=="run" for n in tree.body):abi.append("ASYNC_RUN")
            if any(isinstance(n,ast.ClassDef) and any(isinstance(m,(ast.FunctionDef,ast.AsyncFunctionDef)) and m.name=="update" for m in n.body) for n in tree.body):abi.append("CLASS_UPDATE")
            if p=="core.py":core_imports=imports
            rows.append({"path":p,"blob":blob,"sha256":sha,"namespace":p.split("/")[0] if "/" in p else "root","status":"STATIC_ONLY","audit_status":receipt.get("status"),"audit_findings":len(receipt.get("findings",[])),"definitions":defs,"imports":imports,"abi_candidates":abi})
        except (UnicodeError,SyntaxError,ValueError) as e:rows.append({"path":p,"blob":blob,"sha256":sha,"status":"HOLD_PARSE","error_class":type(e).__name__})
    old=Path("Janus-Module-Registry-Expanded-v3.2.json").read_text(encoding="utf-8")
    normalized=False
    try:registry=json.loads(old)
    except json.JSONDecodeError:
        # Only convert Python-style U escapes; preserve original bytes.
        normalized=True
        registry=json.loads(re.sub(r"\\U([0-9a-fA-F]{8})",lambda m:json.dumps(chr(int(m.group(1),16)),ensure_ascii=True)[1:-1],old))
    audit=json.loads(Path("audits/JANUS_SPIRAL_ARCHAEOLOGY_PASS3_NEXUS_REX_MODULES_PROVENANCE_2026-08-25.json").read_bytes())
    frozen=json.loads(Path("research/essence/module_organogenesis_v13/frozen_historical_catalog.json").read_bytes())
    for name,v in audit["recovered_exact_sources"].items():history.append({"name":name,"evidence":"HISTORICAL_EXACT_BYTES_REPORTED","sha256":v.get("sha256"),"current_runtime":False})
    for name,v in audit["mnemosyne_historical_module_fingerprints"]["examples"].items():history.append({"name":name,"evidence":"HISTORICAL_MD5_ONLY","md5":v,"current_runtime":False})
    for v in frozen["selected_sources"]:history.append({"name":v["filename"],"evidence":"HISTORICAL_METADATA","sha256":v.get("source_sha256"),"current_runtime":False})
    out=seal({"schema":"janus.demiurge.module_census.r84.v1","revision":os.environ["GITHUB_SHA"],"python_files":len(rows),"namespaces":dict(Counter(v.get("namespace","unclassified") for v in rows)),"statuses":dict(Counter(v["status"] for v in rows)),"registry_nodes":[{"id":v.get("id"),"label":v.get("label"),"type":v.get("type"),"status":"DECLARED_NOT_RUNTIME"} for v in registry.get("nodes",[])],"legacy_registry_normalized_in_memory":normalized,"core_imports":core_imports,"module_identity_collisions":collision_groups([v["path"] for v in rows]),"historical":history,"historical_abis":audit["module_ecosystems"],"rows":rows,"authority":False,"scope":"tracked current Python plus historical inventory references; not all git history; no arbitrary execution or admission"})
    Path("runtime/r84-aggregate/inventory.json").write_text(json.dumps(out,ensure_ascii=False,separators=(",",":"))+"\n")
    print("R84_INVENTORY",len(rows),len(out["registry_nodes"]),len(history),out["sha256"],flush=True)
if __name__=="__main__":main()
