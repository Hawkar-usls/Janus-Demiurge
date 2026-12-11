"""Only trusted same-run artifacts; never loads arbitrary checkpoint pickle."""
import os,json,hashlib,shutil,argparse
from pathlib import Path
import r2_policy as p
def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,sort_keys=True,indent=2)+"\n")
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--incoming",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);ap.add_argument("--lease",type=Path,required=True);a=ap.parse_args()
    run=int(os.environ["GITHUB_RUN_ID"]);attempt=int(os.environ["GITHUB_RUN_ATTEMPT"]);head=os.environ["WORKER_COMMIT"]
    lease=json.loads(a.lease.read_text())
    assert p.valid_event(lease,run,attempt,head,"LEASED"),"INVALID_LEASE"
    results={};errors=[];a.out.mkdir(parents=True,exist_ok=True)
    for task in p.TASKS:
        src=a.incoming/("mcp-r2-"+task+"-"+str(attempt))
        try:
            receipt=src/"receipt.json"
            if receipt.is_symlink() or receipt.stat().st_size>100000:raise ValueError("BOUNDS")
            r=json.loads(receipt.read_text())
            if not p.validate_worker(task,r):raise ValueError("CONTRACT")
            files=list(src.iterdir())
            if len(files)>32:raise ValueError("FILE_LIMIT")
            manifest=[]
            for f in sorted(files):
                if not f.is_file() or f.is_symlink() or f.suffix not in (".json",".pt") or f.stat().st_size>5000000:raise ValueError("FILE_BOUND")
                digest=hashlib.sha256(f.read_bytes()).hexdigest()
                if f.suffix==".pt" and r["checkpoint_hashes"].get(f.name)!=digest:raise ValueError("HASH")
                manifest.append({"name":f.name,"sha256":digest,"bytes":f.stat().st_size})
            if not set(r["checkpoint_hashes"])<=set(x["name"] for x in manifest):raise ValueError("MISSING_WEIGHT")
            dst=a.out/task;dst.mkdir()
            for f in files:shutil.copyfile(f,dst/f.name)
            write(dst/"manifest.json",manifest)
            arm=r["arms"][0]
            results[task]={"correct":arm["fresh_total"]["correct"],"n":arm["fresh_total"]["n"],"retention":arm["retention"],"functional_gate":arm["functional_gate"],"original_gate":arm["original_active_gate"]["promote"],"manifest_sha256":p.sha(manifest)}
        except (OSError,ValueError,KeyError,TypeError,AttributeError) as exc:errors.append(task+":"+type(exc).__name__)
    ok=len(results)==4 and not errors and os.environ.get("WORKER_RESULT")=="success"
    report=p.event(run,attempt,head,"FINALIZED" if ok else "HOLD",{"results":results,"errors":errors,"training_completed":ok,"new_independent_exam":False,"new_training":True,"provider_calls":0,"gs_credit":0,"receipt_authentication":"SAME_RUN_GITHUB_ARTIFACTS_NOT_EXTERNAL_SIGNATURE"})
    write(a.out/"final.json",report);print("MCP_R2_FINAL="+json.dumps(report,sort_keys=True),flush=True)
if __name__=="__main__":main()
