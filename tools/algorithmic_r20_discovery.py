"""BEETLE: periodic metadata inventory only; no execution, no external metered API."""
import json,os,re,hashlib
from pathlib import Path
from urllib.request import Request,build_opener
from tools.key_cat_log_daily import NoRedirect,sha,write_once
ROOT=Path(__file__).resolve().parents[1]
def get(url):
    with build_opener(NoRedirect()).open(Request(url,headers={"User-Agent":"JANUS-BEETLE-R20","Accept":"application/vnd.github+json"}),timeout=20) as f:raw=f.read(8000001)
    if len(raw)>8000000:raise ValueError("response bound")
    return json.loads(raw)
def eligible(x):
    p=x["path"];return x["type"]=="blob" and bool(re.search(r"\.(py|cjs|mjs|rs|go|cpp|ts|js)$",p)) and not re.search(r"(^|/)(tests?|node_modules|vendor|dist|build|artifacts?|fixtures)(/|$)|(^|/)test_|\.test\.",p,re.I)
def scan():
    old=json.loads((ROOT/"protocol/ALGORITHMIC_INVENTORY_R19.json").read_text());rows=[];groups={};queue=[]
    for prior in old["repositories"]:
        repo=prior["repo"]
        if not re.fullmatch(r"Hawkar-usls/[A-Za-z0-9_.-]+",repo):raise ValueError("scope")
        try:
            tree=get("https://api.github.com/repos/"+repo+"/git/trees/main?recursive=1")
            if tree.get("truncated") or not re.fullmatch("[a-f0-9]{40}|[a-f0-9]{64}",tree["sha"]):raise ValueError("tree")
            files=[x for x in tree["tree"] if eligible(x)]
            for x in files:
                blob=x["sha"]
                if not re.fullmatch("[a-f0-9]{40}|[a-f0-9]{64}",blob):raise ValueError("blob")
                groups.setdefault(blob,[]).append({"repo":repo,"path":x["path"]})
            rows.append({"repo":repo,"tree":tree["sha"],"count":len(files),"prior_count":prior["count"],"changed":tree["sha"]!=prior["tree"],"status":"OBSERVED"})
            queue.extend({"repo":repo,"tree":tree["sha"],"path":x["path"],"blob":x["sha"],"status":"QUARANTINE"} for x in files if re.search("solver|verifier|classifier|router|forecast|algorithm",x["path"],re.I))
        except (OSError,ValueError,KeyError) as e:rows.append({"repo":repo,"status":"HOLD","reason":type(e).__name__})
    # Git IDs are deduplicated within their hash format; not semantic equivalence.
    unique={};duplicates=sum(len(v)-1 for v in groups.values())
    for x in sorted(queue,key=lambda z:(z["repo"],z["path"])):unique.setdefault(x["blob"],x)
    result={"schema":"janus.beetle.r20.discovery.v1","run_id":os.environ["GITHUB_RUN_ID"],"repositories":rows,"observed":sum(x["status"]=="OBSERVED" for x in rows),"files":sum(x.get("count",0) for x in rows),"duplicate_git_blob_occurrences":duplicates,"unique_git_blob_ids":len(groups),"quarantined_candidates":len(unique),"review_queue":list(unique.values())[:100],"queue_limit":100,"scope":"PATH_AND_GIT_BLOB_METADATA_ONLY","paid_budget":0,"provider_calls":0,"auto_admission":False}
    result["receipt_sha256"]=sha(result);return result
if __name__=="__main__":
    if os.environ.get("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge" or os.environ.get("GITHUB_REF")!="refs/heads/main" or os.environ.get("GITHUB_RUN_ATTEMPT")!="1":raise ValueError("scope")
    d=scan();p=Path("runtime/r20-discovery");p.mkdir(parents=True,exist_ok=True);(p/"DISCOVERY.json").write_text(json.dumps(d,indent=2)+"\n")
    print("DISCOVERY",json.dumps({k:v for k,v in d.items() if k not in ("review_queue","repositories")}));print("RECEIPT_COMMIT",write_once("metabolism","algorithmic-r20-discovery-"+d["run_id"],d,os.environ["KEY_HISTORY_WRITE_TOKEN"]))
