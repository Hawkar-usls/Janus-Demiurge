"""GOLEM R16: bounded organ-call candidate, isolated public-data trial only.
The GitHub CAS is a single-use experiment ledger, NOT a production global cap.
No inference API, provider secret, paid operation, or arbitrary network target.
"""
import base64, hashlib, json, os, re, urllib.request, urllib.error
from datetime import datetime, timezone
from tools.pantheon_r8 import NoRedirect
from tools.steam_observatory_r1 import PLAYER_URL, prequential

REPO="Hawkar-usls/Janus-Demiurge"
LEDGER="https://api.github.com/repos/"+REPO+"/contents/golem/R16_LEDGER.json"
REF="probe/golem-r16-shared-ledger"
ROUTE="BEETLE.steam_current_players"
CASE="steam-cs2-r16-public-observation"
SHA=re.compile(r"[0-9a-f]{40}")
class Hold(RuntimeError):pass

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def digest(value):return hashlib.sha256(canonical(value)).hexdigest()

class CAS:
    def __init__(self,token,transport=None):
        if not token:raise Hold("ledger credential absent")
        self.token=token
        self.transport=transport or urllib.request.build_opener(NoRedirect()).open
    def _call(self,url,method,body=None):
        req=urllib.request.Request(url,method=method,data=None if body is None else canonical(body),headers={
            "Authorization":"Bearer "+self.token,"Accept":"application/vnd.github+json",
            "Content-Type":"application/json","X-GitHub-Api-Version":"2022-11-28"})
        try:
            with self.transport(req,timeout=15) as r:
                raw=r.read(100001)
                if len(raw)>100000:raise Hold("ledger oversized")
                return json.loads(raw)
        except urllib.error.HTTPError as e:
            raise Hold("CAS_HTTP_"+str(e.code)) from None
        except (ValueError,OSError,TypeError):raise Hold("CAS_TRANSPORT_HOLD") from None
    def state(self):
        d=self._call(LEDGER+"?ref=probe%2Fgolem-r16-shared-ledger","GET")
        try:
            sha=d["sha"]
            if not SHA.fullmatch(sha) or d["encoding"]!="base64":raise ValueError()
            state=json.loads(base64.b64decode("".join(d["content"].split()),validate=True))
            if set(state)!={"schema","limit","reservations"} or state["schema"]!="golem.r16.probe.v1" or type(state["limit"]) is not int or state["limit"]!=1:raise ValueError()
            r=state["reservations"]
            if not isinstance(r,list) or len(r)>1:raise ValueError()
            for row in r:
                if set(row)!={"case","worker","route"} or row["case"]!=CASE or row["route"]!=ROUTE or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}",row["worker"]):raise ValueError()
            return sha,state
        except (KeyError,ValueError,TypeError,AttributeError):raise Hold("CAS_INVALID_LEDGER") from None
    def reserve(self,worker):
        if not isinstance(worker,str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}",worker):raise Hold("invalid worker")
        sha,state=self.state()
        if state["reservations"]:raise Hold("QUOTA_EXHAUSTED_OR_REPLAY")
        state["reservations"].append({"case":CASE,"worker":worker,"route":ROUTE})
        result=self._call(LEDGER,"PUT",{"message":"Reserve one public GOLEM R16 observation","branch":REF,"sha":sha,"content":base64.b64encode(canonical(state)).decode()})
        commit=result.get("commit",{}).get("sha","")
        if not isinstance(commit,str) or not SHA.fullmatch(commit):raise Hold("CAS_RECEIPT_UNKNOWN")
        return commit

def steam_observe():
    """Fixed public endpoint; no key, no user/account information."""
    req=urllib.request.Request(PLAYER_URL+"?appid=730",headers={"Accept":"application/json","User-Agent":"JANUS-GOLEM/16"})
    try:
        with urllib.request.build_opener(NoRedirect()).open(req,timeout=15) as r:
            raw=r.read(65537)
            if len(raw)>65536:raise Hold("oversized public data")
            d=json.loads(raw)["response"]
        if d.get("result")!=1 or type(d.get("player_count")) is not int or d["player_count"]<0:raise Hold("invalid public data")
        return {"appid":730,"players":d["player_count"],"observed_at":datetime.now(timezone.utc).isoformat()}
    except (OSError,ValueError,TypeError,KeyError):raise Hold("PUBLIC_DATA_HOLD") from None

def dispatch(organ,task,*,baseline_pass,public_input,worker,ledger,transport=steam_observe):
    if type(baseline_pass) is not bool:raise Hold("baseline verdict required")
    if baseline_pass:return {"status":"LOCAL_SUFFICIENT","network_calls":0}
    if public_input is not True:return {"status":"HOLD_PRIVATE","network_calls":0}
    if (organ,task)!=("BEETLE","steam_current_players"):return {"status":"HOLD_UNADMITTED_ROUTE","network_calls":0}
    commit=ledger.reserve(worker)
    # No refund or retry, including a lost response. Reservation precedes I/O.
    d=transport()
    if not isinstance(d,dict) or set(d)!={"appid","players","observed_at"} or d["appid"]!=730 or type(d["players"]) is not int or d["players"]<0:raise Hold("invalid observation")
    try:
        t=datetime.fromisoformat(d["observed_at"])
        if t.tzinfo is None:raise ValueError()
    except (TypeError,ValueError):raise Hold("invalid observation time") from None
    receipt={"status":"PUBLIC_ORGAN_OBSERVATION_PASS","route":ROUTE,"case":CASE,"worker":worker,"reservation_commit":commit,"observation":d,"observation_sha256":digest(d),"provenance":"steam_public_api","network_calls":1,"paid_operations":0,"home_admission":False,"training_admission":False}
    return receipt

def candidate_transfer(receipt):
    """Evidence packet, NOT learned weights or independent verification."""
    if receipt.get("status")!="PUBLIC_ORGAN_OBSERVATION_PASS" or receipt.get("route")!=ROUTE or receipt.get("case")!=CASE or receipt.get("provenance")!="steam_public_api" or not SHA.fullmatch(str(receipt.get("reservation_commit",""))):raise Hold("invalid source receipt")
    d=receipt.get("observation")
    if not isinstance(d,dict) or digest(d)!=receipt.get("observation_sha256"):raise Hold("receipt hash mismatch")
    return {"status":"AUTODIDACT_EVIDENCE_CANDIDATE","observation":d,"source_sha256":digest(receipt),"training_admission":False,"independent_verification":False}

def forecast(history):
    return prequential(history)

if __name__=="__main__":
    import sys
    try:
        ledger=CAS(os.environ.get("GITHUB_TOKEN"))
        if sys.argv[1:]==["audit"]:
            _,s=ledger.state()
            result={"status":"LEDGER_AUDIT_PASS" if len(s["reservations"])==1 else "LEDGER_AUDIT_HOLD","used":len(s["reservations"]),"limit":1,"reservations":s["reservations"]}
        else:
            result=dispatch("BEETLE","steam_current_players",baseline_pass=False,public_input=True,worker=os.environ["GOLEM_WORKER"],ledger=ledger)
            result["transfer"]=candidate_transfer(result)
        print("GOLEM_R16 "+json.dumps(result,sort_keys=True),flush=True)
        if result["status"]=="LEDGER_AUDIT_HOLD":raise SystemExit(1)
    except Hold as e:
        reason=str(e)
        # Only these explicit budget/competing CAS failures are expected blocks.
        allowed={"QUOTA_EXHAUSTED_OR_REPLAY","CAS_HTTP_409","CAS_HTTP_422"}
        print("GOLEM_R16 "+json.dumps({"status":"BLOCKED" if reason in allowed else "HOLD","reason":reason if reason in allowed else "CHECK_FAILED"}),flush=True)
        if reason not in allowed:raise SystemExit(1)
