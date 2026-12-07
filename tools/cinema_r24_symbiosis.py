"""Read-only live contract discovery and scoped routing proof. No paid calls, private access, or remote execution."""
import os,json,re,base64,hashlib
from pathlib import Path
from urllib.request import Request,build_opener
from urllib.error import HTTPError
from tools.key_cat_log_daily import NoRedirect,sha,write_once,REPO
from janus_model.algorithmic.cinema_organism_router import route,exam
ROOT="Hawkar-usls/Janus"
REF="86639f53e80ba7ce3c03bcf81e2bd71ce0a93f6f"
PINS={"organism/JANUS_ORGANISM_v1.json":"e743d89a4af84a8cfa6f2bac3f7f55cd75d220b4","organism/JANUS_REPOSITORY_ECOLOGY_v1.4.json":"2edfe722362c89fefc7c2d33dc95da49f5158ef9","organism/JANUS_ORGANISM_DELTA_2026-08-26_SIMPTOMAT_v1.json":"6b18c0978fb5063dd17ed14ede5d29b6441e968d",".janus/NEXUS_LINK.json":"337efcca8a611df098876b9d365b1456d4b4046e"}
def get(repo,path,token):
    if not re.fullmatch(r"Hawkar-usls/[A-Za-z0-9_.-]+",repo) or not path.startswith(("/git/ref/heads/","/contents/")):raise ValueError("scope")
    url="https://api.github.com/repos/"+repo+path
    with build_opener(NoRedirect()).open(Request(url,headers={"Authorization":"Bearer "+token,"Accept":"application/vnd.github+json","User-Agent":"JANUS-CINEMA-R24"}),timeout=12) as response:raw=response.read(2000001)
    if len(raw)>2000000:raise ValueError("response bound")
    return json.loads(raw)
def read(repo,path,ref,token,expected=None):
    if not re.fullmatch(r"(?:[a-f0-9]{40}|[a-f0-9]{64})",ref):raise ValueError("ref")
    x=get(repo,"/contents/"+path+"?ref="+ref,token);raw=base64.b64decode(x["content"])
    b=x["sha"];fn=hashlib.sha1 if len(b)==40 else hashlib.sha256 if len(b)==64 else None
    if not fn or fn(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=b or expected and b!=expected:raise ValueError("blob")
    return json.loads(raw),b
def main():
    if os.environ.get("GITHUB_REPOSITORY")!=REPO or os.environ.get("GITHUB_REF")!="refs/heads/main" or os.environ.get("GITHUB_RUN_ATTEMPT")!="1":raise ValueError("scope")
    token=os.environ["KEY_HISTORY_WRITE_TOKEN"];rid=os.environ["GITHUB_RUN_ID"]
    data={p:read(ROOT,p,REF,token,b)[0] for p,b in PINS.items()}
    topo=data["organism/JANUS_ORGANISM_v1.json"];eco=data["organism/JANUS_REPOSITORY_ECOLOGY_v1.4.json"];delta=data["organism/JANUS_ORGANISM_DELTA_2026-08-26_SIMPTOMAT_v1.json"];nexus=data[".janus/NEXUS_LINK.json"]
    if nexus["live_cross_repository_transport"] is not False or topo["design"]["cross_repo_write_default"]!="DENY":raise ValueError("authority")
    members=dict(topo["members"]);admit=delta["admit_member"];members[admit["organ_key"]]=admit
    # Only published public/default members are probed; additional consent-gated organs are inventory only.
    rows={};verified={}
    for k,m in sorted(members.items()):
        row={"organ":k,"role":m["role"],"authority":m["authority"],"state":"HOLD_GATED_OR_NONDEFAULT","live_execution":False}
        if m.get("repo") and m.get("mcp_default") is True and m["class"]!="PRIVATE_GATED":
            try:
                repo=m["repo"];head=get(repo,"/git/ref/heads/main",token)["object"]["sha"]
                link,b=read(repo,".janus/JANUS_ORGANISM_LINK.json",head,token)
                if link.get("organism_id")!="JANUS_FEDERATED_ORGANISM" or link.get("organ_key")!=k or link.get("member_repository")!=repo:raise ValueError("identity mismatch")
                if link.get("authority_delta")!=0 or link.get("cross_repo_write_default")!="DENY":raise ValueError("authority mismatch")
                if link.get("role")!=m["role"] or not set(m.get("emits",[]))<=set(link.get("emits",[])):raise ValueError("contract mismatch")
                row.update(state="READ_ONLY_CONTRACT_VERIFIED",repository=repo,commit=head,blob=b)
                verified[k]=True
            except HTTPError as e:row.update(state="HOLD_HTTP_"+str(e.code))
            except (ValueError,KeyError,TypeError,OSError) as e:row.update(state="HOLD_CONTRACT_OR_TRANSPORT",detail=type(e).__name__)
        rows[k]=row
    result=exam(members)
    requests={req:route(members,req,verified) for req in ("CONTEXT_COMPARE","NARRATIVE_STRUCTURE","CAUSAL_ORDER","SIMULATION_TRANSFER","HYPOTHESIS_REVIEW","SOURCE_PROVENANCE")}
    rec={"schema":"janus.cinema.r24.symbiosis.v1","run_id":rid,"source_commit":os.environ["GITHUB_SHA"],"canonical_ref":REF,"pinned_sources":PINS,"members":rows,"ecology_inventory":eco["coverage_extension"]["inventory"],"ecology_additions":sorted(eco["coverage_extension"]["public_additions"]),"legacy_and_gs_aliases":"HOLD_UNRECONCILED__NO_SILENT_MERGE","real_read_only_contracts":sum(verified.values()),"nexus_transport":False,"route_plans":requests,"routing_exam":result,"provider_calls":0,"paid_budget":0,"runtime_organ_calls":0,"native_neural_weights_changed":False,"independent_snap":False,"home":False,"gs_delta":None}
    rec["receipt_sha256"]=sha(rec);write_once("metabolism","cinema-r24-symbiosis-"+rid,rec,token)
    print("R24",json.dumps(rec))
if __name__=="__main__":main()
