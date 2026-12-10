"""R3.6B.1: isolated durable ROWAN exam using original quota + Sentinel Git CAS.
One run-scoped exam slot, no provider, no production authorization.
"""
import hashlib,json,os,re,sqlite3,sys
from pathlib import Path
from tools.beacon_external_receiver import seal,check
from tools.beacon_atomic_cas import git as git_read
from tools.janus_sentinel_mesh_lease import git as git_cas
from tools.key_resource_circulation import compute
sys.path.insert(0,str(Path("_rowan/tools").resolve()))
from scavenger_r21_atlas import QuotaLedger,Hold
ROOT=Path("key-r36b-exam")
DB=ROOT/"rowan.sqlite"
CLAIM=ROOT/"claim.json"
RESULT=ROOT/"result.json"
ACK=ROOT/"ack.json"
INIT=ROOT/"seed.json"
BUCKET="cpu_exam_slot"
def need(ok,msg):
    if not ok:raise ValueError(msg)
def git(*a):return git_read(Path("."),*a)
def push(c,ref):return git_cas(["push","origin",c+":"+ref],os.environ.copy())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,v):
    with p.open("x",encoding="utf-8") as f:json.dump(v,f,sort_keys=True,separators=(",",":"),allow_nan=False);f.write("\n")
def load(p):
    need(p.is_file() and not p.is_symlink() and p.stat().st_size<65536,"FILE")
    v=json.loads(p.read_bytes());check(v);return v
def context():
    env=os.environ
    need(env.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and env.get("GITHUB_EVENT_NAME")=="push" and env.get("GITHUB_REF")=="refs/heads/feature/key-r36b-persistent-circulation" and env.get("GITHUB_RUN_ATTEMPT")=="1","EXAM_SCOPE")
    rid=env["GITHUB_RUN_ID"];base=env["GITHUB_SHA"]
    need(re.fullmatch("[1-9][0-9]*",rid) and re.fullmatch("[a-f0-9]{40}",base),"RUN")
    return rid,base,"refs/heads/janus/key-r36b-exam-"+rid
def commit(paths,parent,msg):
    git("add","-f","--",*(str(p) for p in paths))
    need(set(git("diff","--cached","--name-only").splitlines())==set(map(str,paths)),"PATH_SCOPE")
    git("-c","user.name=janus-key-exam","-c","user.email=41898282+github-actions[bot]@users.noreply.github.com","commit","-m",msg)
    c=git("rev-parse","HEAD")
    need(git("rev-list","--parents","-n","1",c).split()==[c,parent],"PARENT")
    return c
def remote(ref):
    s=git("ls-remote","--exit-code","origin",ref).split()
    need(len(s)==2 and s[1]==ref,"REF")
    return s[0]
def checkout(c):
    need(re.fullmatch("[a-f0-9]{40}",c),"COMMIT")
    git("checkout","--detach",c)
def fetch(ref):
    git("fetch","--no-tags","origin",ref)
    c=git("rev-parse","FETCH_HEAD")
    need(remote(ref)==c,"REMOTE_DRIFT")
    return c
def seed_check(rid,base):
    s=load(INIT)
    need(s==seal({"schema":"janus.key.r36b.seed.v1","run":rid,"base":base,"capacity":1,"paid_budget":0,"provider_calls":0,"production":False}),"SEED")
    return s
def claim_check(rid,base,seed):
    s=seed_check(rid,base);c=load(CLAIM)
    need(c["schema"]=="janus.key.r36b.claim.v1" and c["run"]==rid and c["seed"]==seed and c["seed_sha256"]==s["sha256"] and c["peer"] in ("a","b") and c["db_sha256"]==digest(DB) and c["paid_budget"]==c["provider_calls"]==0 and c["production"] is False,"CLAIM")
    # Immutable read-only DB inspection, no quota reinitialization.
    with sqlite3.connect(DB.resolve().as_uri()+"?mode=ro&immutable=1",uri=True) as conn:
        need(conn.execute("SELECT id,remaining,observed,expiry,reset,evidence FROM buckets").fetchall()==[(BUCKET,0,1,100,100,s["sha256"])],"ROWAN_BUCKET")
        need(conn.execute("SELECT id,costs FROM reservations").fetchall()==[("exam-"+rid,json.dumps({BUCKET:1},sort_keys=True))],"ROWAN_RESERVATION")
    return c
def sieve():
    a=[True]*4097;a[0]=a[1]=False
    for n in range(2,65):
        if a[n]:
            for k in range(n*n,4097,n):a[k]=False
    p=[n for n,v in enumerate(a) if v]
    return {"prime_count":len(p),"prime_sum":sum(p),"prime_sha256":hashlib.sha256(",".join(map(str,p)).encode()).hexdigest()}
def main():
    mode=sys.argv[1];rid,base,ref=context()
    if mode=="seed":
        need(git("rev-parse","HEAD")==base and not ROOT.exists(),"SEED_BASE")
        ROOT.mkdir()
        s=seal({"schema":"janus.key.r36b.seed.v1","run":rid,"base":base,"capacity":1,"paid_budget":0,"provider_calls":0,"production":False})
        put(INIT,s);q=QuotaLedger(DB);q.observe(BUCKET,1,1,100,100,s["sha256"],reviewed=True)
        c=commit([INIT,DB],base,"KEY exam seed "+rid)
        need(push(c,ref) and remote(ref)==c,"SEED_PUBLISH")
        with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write("seed="+c+"\n")
        return
    seed=os.environ["SEED"]
    need(re.fullmatch("[a-f0-9]{40}",seed),"SEED_SHA")
    if mode=="claim":
        peer=sys.argv[2];need(peer in ("a","b"),"PEER")
        git("fetch","--no-tags","origin",ref);checkout(seed)
        s=seed_check(rid,base);need(not CLAIM.exists(),"DUPLICATE")
        q=QuotaLedger(DB);q.reserve("exam-"+rid,{BUCKET:1},2)
        try:q.reserve("exam-"+rid,{BUCKET:1},2)
        except Hold:pass
        else:raise ValueError("REPLAY_ACCEPTED")
        need(q.inspect(BUCKET,2)["remaining"]==0,"QUOTA")
        put(CLAIM,seal({"schema":"janus.key.r36b.claim.v1","run":rid,"seed":seed,"seed_sha256":s["sha256"],"peer":peer,"db_sha256":digest(DB),"paid_budget":0,"provider_calls":0,"production":False}))
        c=commit([CLAIM,DB],seed,"KEY exam claim "+peer)
        won=push(c,ref);winner=fetch(ref)
        need(git("rev-list","--parents","-n","1",winner).split()==[winner,seed] and won==(winner==c),"CAS_OUTCOME")
        checkout(winner);claim_check(rid,base,seed)
        print("KEY_R36B_CLAIM",json.dumps({"peer":peer,"candidate":c,"winner":winner,"won":won,"ref":ref}))
        return
    head=fetch(ref);checkout(head)
    if mode in ("compute","publish"):
        need(git("rev-list","--parents","-n","1",head).split()==[head,seed],"WINNER_PARENT")
        need(set(git("diff","--name-only",seed,head).splitlines())=={str(CLAIM),str(DB)},"CLAIM_PATHS")
        c=claim_check(rid,base,seed)
        if mode=="compute":
            out=seal({"schema":"janus.key.r36b.result.v1","run":rid,"winner":head,"claim_sha256":c["sha256"],"payload":compute(),"paid_budget":0,"provider_calls":0,"production":False})
            put(Path("cpu-result.json"),out);return
        r=load(Path("incoming/cpu-result.json"))
        need(r==seal({"schema":"janus.key.r36b.result.v1","run":rid,"winner":head,"claim_sha256":c["sha256"],"payload":sieve(),"paid_budget":0,"provider_calls":0,"production":False}),"RESULT")
        put(RESULT,r)
        put(ACK,seal({"schema":"janus.key.r36b.ack.v1","run":rid,"winner":head,"result_sha256":r["sha256"],"claim_sha256":c["sha256"],"paid_budget":0,"provider_calls":0,"production":False}))
        final=commit([RESULT,ACK],head,"KEY verified result and ACK "+rid)
        need(push(final,ref) and remote(ref)==final,"RESULT_PUBLISH")
        return
    need(mode=="verify","MODE")
    parents=git("rev-list","--parents","-n","1",head).split()
    need(len(parents)==2,"FINAL_PARENT")
    winner=parents[1]
    need(git("rev-list","--parents","-n","1",winner).split()==[winner,seed] and git("rev-list","--parents","-n","1",seed).split()==[seed,base],"LINEAGE")
    need(set(git("diff","--name-only",winner,head).splitlines())=={str(RESULT),str(ACK)},"FINAL_PATHS")
    c=claim_check(rid,base,seed);r=load(RESULT);a=load(ACK)
    need(r==seal({"schema":"janus.key.r36b.result.v1","run":rid,"winner":winner,"claim_sha256":c["sha256"],"payload":sieve(),"paid_budget":0,"provider_calls":0,"production":False}),"RESULT")
    need(a==seal({"schema":"janus.key.r36b.ack.v1","run":rid,"winner":winner,"result_sha256":r["sha256"],"claim_sha256":c["sha256"],"paid_budget":0,"provider_calls":0,"production":False}),"ACK")
    report=seal({"schema":"janus.key.r36b.exam.v1","status":"PASS_RUN_SCOPED_DURABLE_CIRCULATION","run":rid,"ref":ref,"seed":seed,"winner":winner,"final":head,"claim":c,"result":r,"ack":a,"production":False,"gs_delta":0})
    put(Path("key-r36b-report.json"),report)
    print("KEY_R36B_REPORT",json.dumps(report,sort_keys=True))
if __name__=="__main__":main()
