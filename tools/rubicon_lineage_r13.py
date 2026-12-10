"""R1.3 isolated backlog integrity candidate. Real proposal identities, synthetic corruptions.
No modification of live Meta Registry, external call, or training.
"""
import copy,hashlib,json,os,re,subprocess
from pathlib import Path
from tools.beacon_external_receiver import seal,check,sha
SOURCE="037dba648f2225d71619637d2e70c7b2d401b2d7a13fb81f1c73b0b0c2c7cdd7"
LIVE="37dc0534fd0b18e035fa3ba37c816e45b9234e93b804f77f94d618f147571519"
PINS={"data/RENAISSANCE.json":("inputs/renaissance","59211b8c836a1fbce014a516ca50f080cb9aa383","e31bc587478a79e50819ba0bbb1777236cf77a76"),"data/NIMB_GLOW_RUBICON.json":("inputs/glow","d55e64a13b7f27150e0de1ba3373235a00dde5b8","9c9bcd5463f599ff71eb08c28f7e6e8998c37540")}
FIELDS={"key","source","seq","status","parent","sha256"}
STATES=("PROPOSAL_ONLY","REVIEW_PENDING","HOLD")
def req(ok,msg):
    if not ok:raise ValueError(msg)
def load(p):return json.loads(Path(p).read_bytes())
def git(root,*args):return subprocess.check_output(["git","-C",root,*args],timeout=10,text=True).strip()
def blob(raw):return hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
def inputs():
    raw=Path("inputs/route/r12-rubicon.json").read_bytes()
    req(hashlib.sha256(raw).hexdigest()==SOURCE,"ORIGINAL_SOURCE_RECEIPT")
    r=json.loads(raw);a=load("inputs/advice/r12c-live-receipt.json");check(a)
    req(a["sha256"]==LIVE and a["run_id"]=="48611862532" and a["status"]=="ADVISORY_RECEIVED_NOT_INDEPENDENTLY_VALIDATED" and a["cli_invocations"]==1,"ADVICE_RECEIPT")
    req(set(a["advice"])=={"approach","falsification_test","failure_mode"},"ADVICE_SCHEMA")
    refs={}
    for plan in r["plans"]:
        s=plan["source"];root,commit,pin=PINS[s["path"]]
        req(s["repository"]=="Hawkar-usls/janus-meta-registry" and s["commit"]==commit and s["blob"]==pin,"PIN")
        req(git(root,"rev-parse","HEAD")==commit and git(root,"rev-parse","HEAD:"+s["path"])==pin and blob((Path(root)/s["path"]).read_bytes())==pin,"SOURCE_BYTES")
        for c in plan["candidates"]:
            k=c["key"];req(k not in refs,"SOURCE_DUPLICATE");refs[k]=dict(s)
    req(len(refs)==10,"SOURCE_COUNT")
    return refs,a
def event(k,source,seq,status,parent):
    return seal({"key":k,"source":source,"seq":seq,"status":status,"parent":parent})
def create(refs):
    result=[]
    for k,s in sorted(refs.items()):
        a=event(k,s,0,STATES[0],None);b=event(k,s,1,STATES[1],a["sha256"]);result.extend([a,b])
    return result
def baseline(rows,refs):
    # Explicit weak reference control, not original RUBICON or MonkeyPatcher.
    return all(isinstance(r,dict) and set(r)==FIELDS and r["key"] in refs and type(r["seq"]) is int and r["status"] in STATES and isinstance(r["source"],dict) and re.fullmatch("[a-f0-9]{40}",r["source"].get("blob","")) is not None for r in rows)
def validate(rows,refs):
    if not baseline(rows,refs) or not 0<len(rows)<=len(refs)*3:return False
    previous={};seen=set()
    for r in rows:
        k=r["key"]
        try:check(r)
        except ValueError:return False
        if r["sha256"] in seen or r["source"]!=refs[k]:return False
        seen.add(r["sha256"]);p=previous.get(k)
        if p is None:
            if r["seq"]!=0 or r["parent"] is not None or r["status"]!=STATES[0]:return False
        elif r["seq"]!=p["seq"]+1 or r["parent"]!=p["sha256"] or r["seq"]>=len(STATES) or r["status"]!=STATES[r["seq"]]:return False
        previous[k]=r
    return set(previous)==set(refs) and all(r["seq"]>=1 for r in previous.values())
def reseal(x):return seal({k:v for k,v in x.items() if k!="sha256"})
def cases(refs):
    clean=create(refs)
    for i,k in enumerate(sorted(refs)):
        a=2*i;b=a+1
        good=copy.deepcopy(clean);good.append(event(k,refs[k],2,"HOLD",good[b]["sha256"]))
        yield k,"valid_transition",good,True
        for kind in ("duplicate","orphan","stale_pin","status_reorder","tamper","missing"):
            rows=copy.deepcopy(clean)
            if kind=="duplicate":rows.insert(b+1,copy.deepcopy(rows[b]))
            if kind=="orphan":rows[b]["parent"]="a"*64;rows[b]=reseal(rows[b])
            if kind=="stale_pin":rows[b]["source"]["blob"]="b"*40;rows[b]=reseal(rows[b])
            if kind=="status_reorder":rows[b]["status"]="HOLD";rows[b]=reseal(rows[b])
            if kind=="tamper":rows[b]["sha256"]="c"*64
            if kind=="missing":del rows[a:b+1]
            yield k,kind,rows,False
def main():
    refs,a=inputs();rows=[];clean=create(refs);before=sha(clean)
    req(validate(clean,refs),"BASELINE_RETENTION")
    for k,kind,ledger,want in cases(refs):
        b=baseline(ledger,refs);c=validate(ledger,refs)
        rows.append({"key":k,"family":kind,"expected":want,"baseline":b,"candidate":c,"input_sha256":sha(ledger)})
    req(sha(clean)==before,"NO_MUTATION")
    losses=sum(r["baseline"]==r["expected"] and r["candidate"]!=r["expected"] for r in rows)
    wins=sum(r["baseline"]!=r["expected"] and r["candidate"]==r["expected"] for r in rows)
    report=seal({"schema":"janus.rubicon.lineage.r13.v1","run_id":os.environ["GITHUB_RUN_ID"],"head":os.environ["GITHUB_SHA"],"source_receipt":SOURCE,"advice_receipt":LIVE,"source_count":len(refs),"rows":rows,"baseline_correct":sum(r["baseline"]==r["expected"] for r in rows),"candidate_correct":sum(r["candidate"]==r["expected"] for r in rows),"wins":wins,"losses":losses,"input_unchanged":True,"baseline_kind":"WEAK_SCHEMA_CONTROL_NOT_NATIVE_ORGAN","scope":"SYNTHETIC_CORRUPTION_OF_REAL_PINNED_PROPOSAL_IDENTITIES","provider_calls":0,"production_authority":False,"independent_snap":False,"training":False,"gs_delta":0})
    Path("r13-lineage.json").write_text(json.dumps(report,sort_keys=True)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="rows"},sort_keys=True))
    req(report["candidate_correct"]==len(rows) and wins>0 and losses==0,"CANDIDATE_HOLD")
if __name__=="__main__":main()
