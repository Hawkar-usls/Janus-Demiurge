"""NIMB R1.2 population archive: verify exact historical candidate bytes, no deserialization."""
import argparse, hashlib, json, pathlib, re, shutil, zipfile

SOURCE_RUN=48500713221
SOURCE_ARTIFACT=16380108827
ARTIFACT_DIGEST="sha256:2c8acd3be8a1b27883361849b8d7e1cc54680cae7662371da445760db800dce2"
MAX_TOTAL=32*1024*1024
MAX_FILE=4*1024*1024
def req(x,m):
    if not x: raise ValueError(m)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def canon(v): return json.dumps(v,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def verify(root,registry,meta):
    obj=json.loads(registry.read_text()); report=json.loads((root/"report.json").read_text())
    req(obj["evidence"]["run_id"]==SOURCE_RUN and obj["evidence"]["artifact_id"]==SOURCE_ARTIFACT,"REGISTRY_SOURCE")
    req(meta["id"]==SOURCE_ARTIFACT and meta["workflow_run"]["id"]==SOURCE_RUN and meta["digest"]==ARTIFACT_DIGEST and not meta["expired"],"ARTIFACT_ID")
    req(report==obj["report"] and report["run_id"]==str(SOURCE_RUN) and not report["production_promotion"],"REPORT_BINDING")
    agents=report["agents"]; req(len(agents)==17 and len({a["resident_id"] for a in agents})==17,"POPULATION")
    expected={"report.json"}|{"weights/"+a["resident_id"]+".pt" for a in agents}
    actual={p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    req(expected==actual and not any(p.is_symlink() for p in root.rglob("*")),"EXACT_LAYOUT")
    files={}; total=0
    for a in agents:
        aid=a["resident_id"]; req(re.fullmatch(r"SCOUT_[A-Z0-9_]+",aid),"ID")
        p=root/"weights"/(aid+".pt"); size=p.stat().st_size
        req(0<size<=MAX_FILE and sha(p)==a["checkpoint_sha256"],"CHECKPOINT_HASH:"+aid)
        with zipfile.ZipFile(p) as z:
            members=z.infolist()
            req(0<len(members)<=4096 and sum(m.file_size for m in members)<=MAX_FILE*2,"CHECKPOINT_ZIP_BOUND")
            req(any(m.filename.endswith("/data.pkl") for m in members),"CHECKPOINT_LAYOUT")
        total+=size
        files[aid]={"path":"weights/"+aid+".pt","sha256":a["checkpoint_sha256"],
            "tensor_sha256":a["candidate_tensor_sha256"],"biography_sha256":a["prior_biography_sha256"],
            "native_gate":bool(a["native_promotion_gate"]["promote"]),"production_admitted":False,"gs":None}
    req(total<=MAX_TOTAL and sum(v["native_gate"] for v in files.values())==15,"BUDGET_OR_GATE")
    result={"schema":"janus.nimb.neural_population.archive.v1","source_run":SOURCE_RUN,"source_artifact":SOURCE_ARTIFACT,
        "source_artifact_digest":ARTIFACT_DIGEST,"registry_record_sha256":sha(registry),"report_sha256":sha(root/"report.json"),
        "parent_checkpoint_sha256":report["parent_checkpoint_sha256"],"weights_bytes":total,
        "budget_bytes":MAX_TOTAL,"entries":files,"status":"VERIFIED_ARCHIVE_CANDIDATES_ONLY","production_admitted":False,
        "gs_measured":False,"rejected_retained_not_admitted":True}
    result["manifest_sha256"]=hashlib.sha256(canon(result)).hexdigest()
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument("--input",type=pathlib.Path,required=True);p.add_argument("--registry",type=pathlib.Path,required=True)
    p.add_argument("--meta",type=pathlib.Path,required=True);p.add_argument("--dest",type=pathlib.Path,required=True);a=p.parse_args()
    result=verify(a.input,a.registry,json.loads(a.meta.read_text()))
    if a.dest.exists():
        req((a.dest/"manifest.json").is_file() and json.loads((a.dest/"manifest.json").read_text())==result,"IMMUTABLE_ARCHIVE")
        req(sha(a.dest/"report.json")==result["report_sha256"] and all(sha(a.dest/v["path"])==v["sha256"] for v in result["entries"].values()),"EXISTING_HASH")
    else:
        a.dest.parent.mkdir(parents=True,exist_ok=True);shutil.copytree(a.input,a.dest)
        (a.dest/"manifest.json").write_bytes(canon(result)+b"\n")
    print("NIMB_NEURAL_ARCHIVE "+json.dumps(result,sort_keys=True),flush=True)
if __name__=="__main__":main()
