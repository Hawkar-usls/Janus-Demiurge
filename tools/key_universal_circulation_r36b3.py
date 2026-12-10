"""R3.6B.3: stable shared exam quota across workflow runs, dynamic shadow routing.
Original ROWAN, CONDUCTOR, BEACON and Sentinel transport. No production authority.
"""
import hashlib,json,os,re,sqlite3,subprocess,sys
from pathlib import Path
from tools.beacon_external_receiver import seal,check
from tools.beacon_atomic_cas import git as git_read
from tools.janus_sentinel_mesh_lease import git as git_cas
from tools.conductor_organism_observation import read_manifest,discover_enrollment,gh_read
from tools.key_resource_circulation import compute
sys.path.insert(0,str(Path("_rowan/tools").resolve()))
from scavenger_r21_atlas import QuotaLedger,Hold
REPO="Hawkar-usls/Janus-Demiurge"
REF="refs/heads/janus/key-r36b3-shared-exam-ledger"
ANCHOR="d3f3525497c2ab6407ebd8a137a45eca338f6544"
ROOT=Path("ledger")
DIR=ROOT/"key-r36b3"
DB=DIR/"rowan.sqlite"
CLAIM=DIR/"claim.json"
RESULT=DIR/"result.json"
SLOT="r36b3-shared-cpu-slot-v1"
BUCKET="exam_cpu_global"
def req(b,msg):
    if not b:raise ValueError(msg)
def git(*a):return git_read(ROOT,*a)
def remote():
    a=git("ls-remote","--exit-code","origin",REF).split()
    req(len(a)==2 and a[1]==REF,"REMOTE");return a[0]
def push(c):
    return git_cas(["-C",str(ROOT),"push","origin",c+":"+REF],os.environ.copy())
def write(p,v):
    with p.open("x",encoding="utf-8") as f:json.dump(v,f,sort_keys=True,separators=(",",":"),allow_nan=False);f.write("\n")
def read(p):
    req(p.is_file() and not p.is_symlink() and p.stat().st_size<65536,"FILE")
    r=json.loads(p.read_bytes());check(r);return r
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def commit(parent,files,msg):
    paths=[str(p.relative_to(ROOT)) for p in files]
    git("add","-f","--",*paths)
    req(set(git("diff","--cached","--name-only").splitlines())==set(paths),"PATH_SCOPE")
    git("-c","user.name=janus-key-exam","-c","user.email=41898282+github-actions[bot]@users.noreply.github.com","commit","-m",msg)
    c=git("rev-parse","HEAD")
    req(git("rev-list","--parents","-n","1",c).split()==[c,parent],"PARENT")
    req(push(c) and remote()==c,"CAS_LOST_OR_UNKNOWN")
    return c
def context():
    e=os.environ
    req(e.get("GITHUB_REPOSITORY")==REPO and e.get("GITHUB_EVENT_NAME")=="push" and e.get("GITHUB_REF")=="refs/heads/feature/key-r36b3-universal-circulation" and e.get("GITHUB_RUN_ATTEMPT")=="1","SCOPE")
    rid=e["GITHUB_RUN_ID"];req(re.fullmatch("[1-9][0-9]*",rid),"RUN")
    return rid
def discover():
    manifest,msha,mdigest=read_manifest()
    enrollment=discover_enrollment(manifest,gh_read)
    rows=[]
    for key,value in sorted(manifest["members"].items()):
        repo=value.get("repo")
        seen=next((r for r in enrollment["entries"] if r["organ_key"]==key),None)
        state="HOLD_PRIVATE_OR_UNBOUND" if value.get("class")=="PRIVATE_GATED" or not repo else ("HOLD_NO_VERIFIED_RESOURCE_RECEIVER" if seen else "HOLD_UNKNOWN_PUBLIC_INVENTORY")
        rows.append({"organ":key,"repository":repo if value.get("class")!="PRIVATE_GATED" else None,"state":state,"conductor_observation":seen["state"] if seen else "UNKNOWN","execution_authority":False})
    report=seal({"schema":"janus.key.r36b3.route_inventory.v1","run":context(),"manifest_commit":msha,"manifest_sha256":mdigest,"canonical_count":len(rows),"public_repositories_observed":enrollment["public_repositories_observed"],"inventory_complete":enrollment["inventory_complete"],"routes":rows,"unresolved_public_candidates":[r["repository"] for r in enrollment["entries"] if r["organ_key"] is None],"authorized_routes":0,"provider_calls":0,"paid_budget":0,"production":False})
    write(Path("route-inventory.json"),report)
    print("KEY_R36B3_ROUTES",json.dumps(report,sort_keys=True))
def verify_db(c):
    req(DB.is_file() and not DB.is_symlink() and sha(DB)==c["db_sha256"],"DB")
    with sqlite3.connect(DB.resolve().as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        req(db.execute("SELECT id,remaining,observed,expiry,reset,evidence FROM buckets").fetchall()==[(BUCKET,0,1,100,100,c["seed_sha256"])],"QUOTA")
        req(db.execute("SELECT id,costs FROM reservations").fetchall()==[(SLOT,json.dumps({BUCKET:1},sort_keys=True))],"RESERVATION")
def ledger():
    rid=context();head=git("rev-parse","HEAD");req(head==remote(),"HEAD")
    phase=json.loads(Path("protocol/KEY_R36B3_EXAM_PHASE.json").read_bytes())["phase"]
    if phase=="reserve":
        req(head==ANCHOR and not DIR.exists(),"ALREADY_INITIALIZED_NO_RESET")
        DIR.mkdir()
        seed=seal({"schema":"janus.key.r36b3.seed.v1","slot":SLOT,"capacity":1,"anchor":ANCHOR,"production":False,"paid_budget":0})
        write(DIR/"seed.json",seed)
        q=QuotaLedger(DB);q.observe(BUCKET,1,1,100,100,seed["sha256"],reviewed=True);q.reserve(SLOT,{BUCKET:1},2)
        c=seal({"schema":"janus.key.r36b3.claim.v1","slot":SLOT,"run":rid,"seed_sha256":seed["sha256"],"db_sha256":sha(DB),"paid_budget":0,"production":False})
        write(CLAIM,c);verify_db(c)
        reserved=commit(head,[DIR/"seed.json",DB,CLAIM],"ROWAN stable exam reservation")
        # Only after confirmed remote reservation; no retry after ambiguous failure.
        result=seal({"schema":"janus.key.r36b3.result.v1","slot":SLOT,"claim_sha256":c["sha256"],"reservation_commit":reserved,"producer_run":rid,"payload":compute(),"paid_budget":0,"provider_calls":0,"production":False})
        write(RESULT,result);final=commit(reserved,[RESULT],"KEY stable exam result")
        status="RESERVED_ONCE_RESULT_PUBLISHED"
    else:
        req(phase=="replay","PHASE")
        c=read(CLAIM);s=read(DIR/"seed.json");result=read(RESULT)
        req(c["schema"]=="janus.key.r36b3.claim.v1" and c["slot"]==SLOT and c["seed_sha256"]==s["sha256"] and s["anchor"]==ANCHOR and c["run"]!=rid and c["production"] is False and c["paid_budget"]==0,"CLAIM")
        req(result["schema"]=="janus.key.r36b3.result.v1" and result["slot"]==SLOT and result["producer_run"]==c["run"] and result["claim_sha256"]==c["sha256"] and result["production"] is False and result["paid_budget"]==result["provider_calls"]==0,"RESULT")
        reserved=result["reservation_commit"];req(git("rev-list","--parents","-n","1",head).split()==[head,reserved] and git("rev-list","--parents","-n","1",reserved).split()==[reserved,ANCHOR],"LINEAGE")
        verify_db(c)
        # Test both replay of the same ID and a distinct ID using a copy of the durable DB.
        import tempfile,shutil
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"rowan.sqlite";shutil.copyfile(DB,p);q=QuotaLedger(p)
            for ident in (SLOT,"new-"+rid):
                try:q.reserve(ident,{BUCKET:1},2)
                except Hold:pass
                else:raise ValueError("OVERSPEND")
            req(q.inspect(BUCKET,2)["remaining"]==0,"QUOTA")
        req(remote()==head and git("status","--porcelain")=="" and sha(DB)==c["db_sha256"],"UNEXPECTED_WRITE")
        final=head;status="CROSS_RUN_DUPLICATE_AND_NEW_RESERVATION_DENIED"
    report=seal({"schema":"janus.key.r36b3.shared_exam.v1","run":rid,"producer_run":c["run"],"status":status,"ledger_commit":final,"reservation_commit":reserved,"claim_sha256":c["sha256"],"result_sha256":result["sha256"],"remaining":0,"paid_budget":0,"provider_calls":0,"production":False,"gs_delta":0})
    write(Path("shared-ledger-report.json"),report)
    print("KEY_R36B3_LEDGER",json.dumps(report,sort_keys=True))
if __name__=="__main__":
    {"discover":discover,"ledger":ledger}[sys.argv[1]]()
