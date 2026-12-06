"""Logical intellectual time: immutable history, prospective predictions, and evidence.
No clock, executor, model promotion or external action authority.
"""
import hashlib,json,re,os,tempfile,fcntl
from pathlib import Path
MAX_DIGITS=16384 # resource bound, not fixed-width integer representation
MAX_EVENTS=4096 # bounded R1 journal; future segmented journal required
MAX_BYTES=24_000_000
SCHEMA="janus.temporal.address.v1"
HEX=re.compile(r"[0-9a-f]{64}")
KEY=re.compile(r"[A-Za-z0-9_.:/-]{1,160}")
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()
def digest(x):return hashlib.sha256(canonical(x)).hexdigest()
def sha(v):
    if not isinstance(v,str) or not HEX.fullmatch(v):raise ValueError("DIGEST")
    return v
def key(v):
    if not isinstance(v,str) or not KEY.fullmatch(v):raise ValueError("EVENT_KEY")
    return v
def epoch(v):
    if not isinstance(v,str) or len(v)>MAX_DIGITS or not re.fullmatch("0|[1-9][0-9]*",v):raise ValueError("EPOCH")
    return v
def increment(v):
    a=list(epoch(v));i=len(a)-1
    while i>=0 and a[i]=="9":a[i]="0";i-=1
    if i<0:a.insert(0,"1")
    else:a[i]=chr(ord(a[i])+1)
    return epoch("".join(a))
def display(v,width=5):
    if type(width) is not int or not 1<=width<=MAX_DIGITS:raise ValueError("WIDTH")
    return epoch(v).zfill(width)
def maximum(values):return max(values,key=lambda x:(len(epoch(x)),x))
def seal(record):return {**record,"sha256":digest(record)}
def verified(record):
    return type(record) is dict and record.get("sha256")==digest({k:v for k,v in record.items() if k!="sha256"})
class Ledger:
    def __init__(self,events=()):
        self.events=[];self.by_id={};self.keys={};self.states={};self.forecasts={};self.resolved={}
        for r in events:
            if not verified(r) or r.get("index")!=len(self.events):raise ValueError("EVENT_HASH_OR_REPLAY")
            got=self.append(r["op"],r["key"],r["data"])
            if got!=r:raise ValueError("JOURNAL_BINDING")
    @property
    def tip(self):return self.events[-1]["sha256"] if self.events else None
    def ancestors(self,ids):
        seen=set();pending=list(ids)
        while pending:
            h=pending.pop()
            if h in seen:continue
            if h not in self.states:raise ValueError("STATE_UNKNOWN")
            seen.add(h);pending.extend(self.states[h]["parents"])
        return seen
    def append(self,op,event_key,data):
        key(event_key)
        if type(data) is not dict:raise ValueError("DATA")
        if event_key in self.keys:
            old=self.keys[event_key]
            if old["op"]!=op or old["data"]!=data:raise ValueError("REPLAY_CONFLICT")
            return json.loads(canonical(old))
        if len(self.events)>=MAX_EVENTS:raise ValueError("SEGMENT_REQUIRED")
        # Event identity excludes physical observation metadata and execution provider.
        logical=canonical({"op":op,"key":event_key,"data":data})
        if len(logical)>32768:raise ValueError("EVENT_SIZE")
        if op in ("GENESIS","ADVANCE","FORK","MERGE"):
            if set(data)!={"parents","checkpoint_sha256","evidence_sha256","outcome"}:raise ValueError("STATE_SCHEMA")
            parents=data["parents"]
            if type(parents) is not list or len(set(parents))!=len(parents):raise ValueError("PARENTS")
            for h in parents:sha(h)
            sha(data["checkpoint_sha256"]);sha(data["evidence_sha256"])
            if data["outcome"] not in ("SUCCESS","FAILURE","ABORTED","TIMEOUT","REVOKED","OBSERVED"):raise ValueError("OUTCOME")
            expected={"GENESIS":0,"ADVANCE":1,"FORK":1}
            if op in expected and len(parents)!=expected[op] or op=="MERGE" and not 2<=len(parents)<=16:raise ValueError("ARITY")
            if any(h not in self.states for h in parents):raise ValueError("PARENT_UNKNOWN")
            if op=="GENESIS" and self.states:raise ValueError("GENESIS_EXISTS")
            if op=="FORK" and data["checkpoint_sha256"]!=self.states[parents[0]]["checkpoint_sha256"]:raise ValueError("RESTORE_BINDING")
            if op=="MERGE":
                if parents!=sorted(parents) or len({self.states[h]["branch"] for h in parents})!=len(parents):raise ValueError("MERGE_BRANCHES")
                # Merge experience only, not fabricated model-weight fusion. The selected
                # checkpoint must be one of the explicit parents' existing checkpoints.
                if data["checkpoint_sha256"] not in {self.states[h]["checkpoint_sha256"] for h in parents}:raise ValueError("MERGE_CHECKPOINT")
            e="0" if not parents else increment(maximum(self.states[h]["epoch"] for h in parents))
            if op=="ADVANCE":
                b=self.states[parents[0]]["branch"]
                if any(v["branch"]==b and parents[0] in v["parents"] for v in self.states.values()):raise ValueError("BRANCH_ALREADY_ADVANCED_USE_FORK")
            else:b=digest({"branch_origin":event_key,"op":op,"parents":parents})
            value={"epoch":e,"branch":b,**data,"fusion":"EVIDENCE_UNION_ONLY" if op=="MERGE" else None}
        elif op=="FORECAST":
            if set(data)!={"anchor","target","predicted_sha256","confidence_ppm"}:raise ValueError("FORECAST_SCHEMA")
            if data["anchor"] not in self.states:raise ValueError("ANCHOR")
            key(data["target"]);sha(data["predicted_sha256"])
            if type(data["confidence_ppm"]) is not int or not 0<=data["confidence_ppm"]<=1000000:raise ValueError("CONFIDENCE")
            if data["target"] in self.keys:raise ValueError("TARGET_ALREADY_OBSERVED")
            value={"status":"PROSPECTIVE","observational_authority":False,**data}
        elif op=="RESOLVE":
            if set(data)!={"forecast","observed_state"}:raise ValueError("RESOLVE_SCHEMA")
            f=self.forecasts.get(data["forecast"]);s=self.states.get(data["observed_state"])
            if f is None or s is None or data["forecast"] in self.resolved:raise ValueError("RESOLUTION")
            observed=self.by_id[data["observed_state"]]
            if observed["key"]!=f["target"] or observed["index"]<=self.by_id[data["forecast"]]["index"] or f["anchor"] not in self.ancestors(s["parents"]):raise ValueError("PROSPECTIVE_ORDER")
            value={"status":"MATCH" if f["predicted_sha256"]==s["evidence_sha256"] else "MISS","observed_evidence_sha256":s["evidence_sha256"],**data}
        else:raise ValueError("OP")
        # Logical record ID is independent of journal arrival order for independent branches.
        identifier=digest({"schema":SCHEMA,"op":op,"key":event_key,"value":value})
        if identifier in self.by_id:raise ValueError("ID_COLLISION")
        record=seal({"schema":SCHEMA,"index":len(self.events),"previous":self.tip,"id":identifier,"op":op,"key":event_key,"data":data,"value":value})
        # Detach caller-owned mutable objects.
        record=json.loads(canonical(record));self.events.append(record);self.keys[event_key]=record;self.by_id[identifier]=record
        if op in ("GENESIS","ADVANCE","FORK","MERGE"):self.states[identifier]=record["value"]
        elif op=="FORECAST":self.forecasts[identifier]=record["value"]
        else:self.resolved[data["forecast"]]=identifier
        return json.loads(canonical(record))
    def experience(self,state):
        return sorted(self.ancestors([state]))
    def document(self):
        return seal({"schema":SCHEMA,"tip":self.tip,"events":self.events})
def load(path,expected_tip=None):
    path=Path(path)
    if not path.exists():
        if expected_tip is not None:raise ValueError("MISSING_JOURNAL")
        return Ledger()
    if path.is_symlink() or path.stat().st_size>MAX_BYTES:raise ValueError("JOURNAL_BOUND")
    x=json.loads(path.read_bytes())
    if not verified(x) or x.get("schema")!=SCHEMA or len(x["events"])>MAX_EVENTS:raise ValueError("JOURNAL_HASH")
    l=Ledger(x["events"])
    if l.tip!=x["tip"] or expected_tip is not None and l.tip!=expected_tip:raise ValueError("TIP_MISMATCH")
    return l
def append_file(path,expected_tip,op,event_key,data):
    """Local CAS with process lock and atomic replacement; external Git CAS is separate."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with open(str(path)+".lock","a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        l=load(path)
        if l.tip!=expected_tip:raise ValueError("CAS_STALE")
        r=l.append(op,event_key,data);raw=canonical(l.document())+b"\n"
        if len(raw)>MAX_BYTES:raise ValueError("JOURNAL_BOUND")
        fd,name=tempfile.mkstemp(dir=path.parent)
        try:
            with os.fdopen(fd,"wb") as f:f.write(raw);f.flush();os.fsync(f.fileno())
            os.replace(name,path)
            d=os.open(path.parent,os.O_RDONLY)
            try:os.fsync(d)
            finally:os.close(d)
        finally:
            if os.path.exists(name):os.unlink(name)
        return json.loads(canonical(r))
def checkpoint_reference(receipt,expected_seal):
    """Validate shape and seal of R1.6 receipt. Not proof of external trust or payload possession."""
    sha(expected_seal)
    if not verified(receipt) or receipt.get("sha256")!=expected_seal or receipt.get("schema")!="janus.native.training-continuity.receipt.v1" or receipt.get("promotion_authority") is not False:raise ValueError("RECEIPT")
    for k in ("manifest_sha256","payload_sha256","identity_sha256","trace_sha256"):sha(receipt[k])
    if type(receipt["step"]) is not int or type(receipt["target"]) is not int or not 1<=receipt["step"]<=receipt["target"]:raise ValueError("STEP")
    return {"checkpoint_sha256":receipt["manifest_sha256"],"evidence_sha256":expected_seal,"outcome":"OBSERVED"}
