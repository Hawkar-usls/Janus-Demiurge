"""Recover the previous Desert Rose chain from an earlier Actions artifact.
No silent genesis: explicit --genesis is mandatory when no predecessor exists.
"""
import argparse
import hashlib
import io
import json
import os
import zipfile
from pathlib import Path
from urllib.request import Request,urlopen
from tools.desert_rose_witness_chain_r1 import extend

REPO="Hawkar-usls/Janus-Demiurge"
PREFIX="desert-rose-chain-r1-"
def api(url,token,opener=urlopen):
    req=Request(url,headers={"Authorization":"Bearer "+token,"Accept":"application/vnd.github+json",
          "X-GitHub-Api-Version":"2022-11-28"})
    with opener(req,timeout=30) as response:return response.read(10_000_001)
def recover(token,current_run,opener=urlopen):
    matches=[]
    for page in range(1,51):
        url=f"https://api.github.com/repos/{REPO}/actions/artifacts?per_page=100&page={page}"
        listing=json.loads(api(url,token,opener))
        batch=listing.get("artifacts",[])
        if not isinstance(batch,list):raise ValueError("INVALID_ARTIFACT_LIST")
        matches.extend(x for x in batch if x.get("name","").startswith(PREFIX)
            and not x.get("expired") and x.get("workflow_run",{}).get("id")!=current_run)
        if len(batch)<100:break
    else:raise ValueError("ARTIFACT_PAGINATION_LIMIT")
    if not matches:return None
    matches.sort(key=lambda x:(x.get("created_at",""),x["id"]),reverse=True)
    selected=matches[0]
    archive=api(f"https://api.github.com/repos/{REPO}/actions/artifacts/{selected['id']}/zip",token,opener)
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        names=z.namelist()
        if "chain.json" not in names or len(names)!=len(set(names)) or any("/" in n or ".." in n for n in names):
            raise ValueError("ARTIFACT_LAYOUT_INVALID")
        if z.getinfo("chain.json").file_size>100_000:raise ValueError("CHAIN_OVERSIZE")
        b=z.read("chain.json")
    if len(b)>100_000:raise ValueError("CHAIN_OVERSIZE")
    previous=json.loads(b)
    if selected["name"]!=PREFIX+str(previous.get("writer_actions_run_id")):
        raise ValueError("ARTIFACT_CHAIN_IDENTITY")
    return previous,hashlib.sha256(b).hexdigest(),selected["id"]
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",type=int,required=True)
    p.add_argument("--receipt",type=Path,required=True)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--genesis",action="store_true")
    a=p.parse_args()
    token=os.environ.get("GH_TOKEN")
    if not token:raise ValueError("GH_TOKEN_REQUIRED")
    found=recover(token,int(os.environ.get("GITHUB_RUN_ID","0")))
    if found is None and not a.genesis:raise ValueError("MISSING_PARENT_NO_GENESIS")
    previous=found[0] if found else None
    result=extend(previous,json.loads(a.receipt.read_bytes()),a.raw.read_bytes())
    result["writer_actions_run_id"]=int(os.environ.get("GITHUB_RUN_ID","0"))
    from tools.desert_rose_witness_chain_r1 import digest,canonical
    result["chain_sha256"]=digest(canonical({k:v for k,v in result.items() if k!="chain_sha256"}))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf8") as f:
        json.dump(result,f,sort_keys=True,indent=2);f.write("\n")
    print(json.dumps({"chain_sha256":result["chain_sha256"],
         "parent_artifact_id":found[2] if found else None,
         "parent_artifact_bytes_sha256":found[1] if found else None,
         "status":"REVIEW_ONLY"}))
if __name__=="__main__":main()
