"""Read-only evolution inventory and wake policy. Registry data is never executable.
A separate admission lane must validate the actual candidate and publish a receipt.
"""
import argparse,collections,hashlib,json,math,os,re,subprocess,time
from pathlib import Path
MIN=900
MAX=14400
MAX_BYTES=4_000_000
MAX_FILES=6000
HEALTH_MAX=21600
SCHEMA="janus.evolution.homeostasis.v1"
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def digest(x):return hashlib.sha256(canonical(x)).hexdigest()
def seal(x):return {**x,"sha256":digest(x)}
def verify(x):return isinstance(x,dict) and x.get("sha256")==digest({k:v for k,v in x.items() if k!="sha256"})
def git(root,*args):
    return subprocess.check_output(["git","-C",str(root),*args])
def summarize(record):
    if not isinstance(record,dict):return None
    # Only explicit top-level verdict fields; no matching arbitrary prose.
    words=[]
    for k in ("status","verdict","result","decision","conclusion"):
        v=record.get(k)
        if isinstance(v,str) and len(v)<=300:words.append(v.upper())
    receipt=record.get("receipt")
    receipt_status=receipt.get("status") if isinstance(receipt,dict) else None
    if isinstance(receipt_status,str):words.append(receipt_status.upper()[:100])
    status=" | ".join(words)[:1200]
    tags=set(re.findall(r"[A-Z0-9]+",status))
    positive=bool(tags&{"PASS","PASSED","SUCCESS","ADMITTED","MERGED","VERIFIED"})
    negative=bool(tags&{"HOLD","FAIL","FAILED","REJECTED","PENDING","BLOCKED","SKIPPED","NO","NOT"})
    if not positive and not negative:return None
    rid=record.get("id")
    rid=rid[:200] if isinstance(rid,str) else None
    src=record.get("source");src=src if isinstance(src,dict) else {}
    run=src.get("run")
    if not isinstance(run,str) or not re.fullmatch(r"https://github\.com/Hawkar-usls/[A-Za-z0-9_.-]+/actions/runs/[0-9]+",run):run=None
    archive=record.get("archive");archive=archive if isinstance(archive,dict) else {}
    pin=archive.get("commit")
    if not isinstance(pin,str) or not re.fullmatch(r"[a-f0-9]{40}",pin):pin=None
    # Classification is intentionally conservative: mixed verdicts stay mixed.
    if positive and negative:lane="MIXED_REVIEW"
    elif positive:lane="REPORTED_SUCCESS_REVIEW"
    else:lane="HOLD_OR_FAILURE"
    if rid=="JANUS_MCP_CORE_R23C_EXAM_08":
        lane="MODEL_NATIVE_GATE_REQUIRED"
    elif rid in ("JANUS_EVOLUTION_ADMISSION_R1_EXAM_01","JANUS_EVOLUTION_ADMISSION_R11_EXAM_02"):
        lane="NATIVE_AUDIT_REVIEW"
    elif rid in ("JANUS_MCP_CORE_R21_EXAM_03","JANUS_MCP_CORE_R23B_EXAM_07"):
        lane="ENGINEERING_INTEGRATION_REVIEW"
    return {"id":rid,"status":status,"lane":lane,"run":run,"archive_commit":pin,"reported_positive":positive,"reported_negative":negative,"activation_authority":False,"blocker":"REQUIRES_TYPED_CURRENT_RUNTIME_EVIDENCE"}
def scan(root):
    head=git(root,"rev-parse","HEAD").decode().strip()
    if not re.fullmatch("[a-f0-9]{40}",head):raise ValueError("HEAD")
    # Read immutable Git blobs; do not read untracked files, symlinks or arbitrary URLs.
    entries=git(root,"ls-tree","-z",head,"data/").split(b"\0")
    files={}
    for item in entries:
        if not item:continue
        meta,name=item.split(b"\t",1);mode,kind,blob=meta.decode().split()
        path=name.decode()
        if kind=="blob" and mode=="100644" and path.endswith(".json") and path.count("/")==1:files[path]=blob
    if len(files)>MAX_FILES:raise ValueError("FILE_CAP")
    # One batched read of exact blobs: bounded bytes, no spawning per record.
    raw=git(root,"ls-tree","-l","-z",head,"data/")
    sizes={}
    for item in raw.split(b"\0"):
        if not item:continue
        meta,name=item.split(b"\t",1);bits=meta.decode().split()
        if len(bits)==4 and bits[3].isdigit():sizes[name.decode()]=int(bits[3])
    rows={};errors=[];total=0
    for path,blob in sorted(files.items()):
        n=sizes.get(path,0)
        if n<=0 or n>MAX_BYTES or total+n>80_000_000:
            errors.append({"path":path,"blob":blob,"reason":"SIZE_BOUND"});continue
        p=root/path
        if p.is_symlink() or not p.is_file():
            errors.append({"path":path,"blob":blob,"reason":"MISSING_CHECKOUT"});continue
        data=p.read_bytes();total+=len(data)
        if len(data)!=n or hashlib.sha1(("blob "+str(len(data))+"\0").encode()+data).hexdigest()!=blob:
            errors.append({"path":path,"blob":blob,"reason":"BLOB_MISMATCH"});continue
        try:
            r=json.loads(data);summary=summarize(r)
            if summary:rows[path]={"blob":blob,**summary}
        except (ValueError,TypeError,UnicodeError,RecursionError):
            errors.append({"path":path,"blob":blob,"reason":"PARSE_HOLD"})
    return {"registry_head":head,"files":files,"rows":rows,"errors":errors,"bytes_read":total}
def advance(old,obs,now,active=None):
    if old is not None and (not verify(old) or old.get("schema")!=SCHEMA):raise ValueError("STATE_CORRUPT")
    if old and now<old["at"]:raise ValueError("CLOCK_REGRESSION")
    old=old or {}
    seen=old.get("seen",{});ledger=dict(old.get("ledger",{}))
    changes={p:b for p,b in obs["files"].items() if seen.get(p)!=b}
    bootstrap=not bool(old)
    # Historical backlog is not a burst of new arrivals.
    arrivals=len(changes) if not bootstrap else 0
    last=old.get("last_arrival");forecast=old.get("forecast");ema=old.get("ema",3600.)
    errors=list(old.get("forecast_errors",[]))
    if arrivals:
        if last is not None:
            delta=max(MIN,min(MAX,now-last));ema=.7*ema+.3*delta
        if forecast is not None:errors=(errors+[abs(now-forecast)])[-128:]
        last=now;forecast=now+int(ema)
    elif forecast is None:forecast=now+int(ema)
    for path,row in obs["rows"].items():
        ident=path+"@"+row["blob"]
        if ident not in ledger:ledger[ident]={**row,"path":path,"first_seen":now}
    if len(ledger)>12000:raise ValueError("LEDGER_CAP_REQUIRES_ARCHIVE")
    current=[v for v in ledger.values() if obs["files"].get(v["path"])==v["blob"]]
    historical=len(ledger)-len(current)
    backlog=[v for v in current if v["reported_positive"]]
    def priority(v):
        base={"MODEL_NATIVE_GATE_REQUIRED":80,"NATIVE_AUDIT_REVIEW":75,"ENGINEERING_INTEGRATION_REVIEW":65,"MIXED_REVIEW":45,"REPORTED_SUCCESS_REVIEW":35}.get(v["lane"],0)
        return base+min(20,max(0,now-v["first_seen"])//3600)+int(bool(v["run"] and v["archive_commit"]))*5
    top=sorted(backlog,key=lambda v:(-priority(v),v["first_seen"],v["path"]))[:25]
    idle=0 if arrivals else min(8,old.get("idle",0)+1)
    interval=max(MIN,min(MAX,int(ema*.5*(1+min(idle,4)))))
    if arrivals>=3:interval=MIN
    if forecast>now:interval=min(interval,max(MIN,forecast-now))
    interval=int(math.ceil(interval/MIN)*MIN)
    # Health observation is a request for the trusted admission lane, not an
    # executable command or a fabricated PASS.
    health={"status":"NO_ACTIVE_RECEIPT_OBSERVED","request":False}
    health_at=old.get("health_requested_at",0)
    if active is not None:
        if not verify(active) or active.get("schema")!="janus.evolution.selective.active.v1" or not re.fullmatch("[a-f0-9]{64}",active.get("receipt","")):
            health={"status":"ACTIVE_POINTER_INVALID_HOLD","request":False}
        else:
            changed=active["sha256"]!=old.get("active_pointer")
            due=changed or now-health_at>=HEALTH_MAX
            health={"status":"REVALIDATION_REQUIRED" if due else "REVALIDATION_ALREADY_REQUESTED","request":due,"pointer":active["sha256"],"receipt":active["receipt"],"native_application_verified":False}
            if due:health_at=now
    decision={"at":now,"registry_head":obs["registry_head"],"scanned":len(obs["files"]),"classified":len(current),"parse_holds":len(obs["errors"]),"bootstrap":bootstrap,"observed_changes":arrivals,"reported_positive_backlog":len(backlog),"historical_versions":historical,"interval_seconds":interval,"next_due":now+interval,"predicted_arrival":forecast,"forecast_samples":len(errors),"forecast_mae_seconds":sum(errors)/len(errors) if errors else None,"health":health,"activation_authority":False,"priorities":[{"path":v["path"],"blob":v["blob"],"lane":v["lane"],"priority":priority(v)} for v in top],"lanes":dict(collections.Counter(v["lane"] for v in current))}
    state=seal({"schema":SCHEMA,"at":now,"seen":obs["files"],"ledger":ledger,"ema":ema,"idle":idle,"last_arrival":last,"forecast":forecast,"forecast_errors":errors,"active_pointer":health.get("pointer"),"health_requested_at":health_at,"next_due":decision["next_due"],"history":(old.get("history",[])+[decision])[-128:]})
    return state,decision
def main():
    p=argparse.ArgumentParser();p.add_argument("--registry",type=Path,required=True);p.add_argument("--state",type=Path,required=True);p.add_argument("--active",type=Path);p.add_argument("--force-observe",action="store_true");a=p.parse_args()
    old=json.loads(a.state.read_text()) if a.state.exists() else None
    if old and not verify(old):raise ValueError("STATE_CORRUPT")
    now=int(time.time())
    if old and now<old["next_due"] and not a.force_observe:
        print("EVOLUTION_HOMEOSTASIS=NOT_DUE");return
    active=json.loads(a.active.read_text()) if a.active and a.active.exists() else None
    obs=scan(a.registry);state,decision=advance(old,obs,now,active)
    a.state.parent.mkdir(parents=True,exist_ok=True)
    temp=a.state.with_suffix(".tmp");temp.write_bytes(canonical(state)+b"\n");os.replace(temp,a.state)
    print("EVOLUTION_HOMEOSTASIS="+canonical(decision).decode(),flush=True)
if __name__=="__main__":main()
