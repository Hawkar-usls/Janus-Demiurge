"""KEY R3.6A: bounded CPU transport exam, not provider execution authority.
Reuses the R3.5 request and original BEACON seal. Reservation is exclusive
on one runner only; durable cross-run ROWAN admission remains HOLD.
"""
import argparse
import hashlib
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from tools.beacon_external_receiver import seal, check

CALLER="Hawkar-usls/Demi_Head"
COMPONENT="member:guardian_cortex"
TASK="key-r36-cpu-exam"
WORKFLOW=CALLER+"/.github/workflows/key-circulation-r36-exam.yml@"
MAX_BYTES=65536

def require(condition, reason):
    if not condition:
        raise ValueError(reason)

def read(path):
    with Path(path).open("rb") as f:
        raw=f.read(MAX_BYTES+1)
    require(len(raw)<=MAX_BYTES,"KEY_RECEIPT_BOUND")
    return json.loads(raw)

def write_once(path, value):
    with Path(path).open("x",encoding="utf-8") as f:
        json.dump(value,f,sort_keys=True,separators=(",",":"),allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())

def context(env):
    repo=env.get("GITHUB_REPOSITORY","")
    rid=env.get("GITHUB_RUN_ID","")
    commit=env.get("GITHUB_SHA","")
    wf=env.get("GITHUB_WORKFLOW_REF","")
    require(repo==CALLER and re.fullmatch(r"[1-9][0-9]*",rid) and re.fullmatch(r"[0-9a-f]{40}",commit),"KEY_CALLER_SCOPE")
    require(env.get("GITHUB_RUN_ATTEMPT")=="1","KEY_REPLAY_ATTEMPT")
    require(env.get("GITHUB_EVENT_NAME")=="pull_request" and re.fullmatch(re.escape(WORKFLOW)+r"refs/pull/[1-9][0-9]*/merge",wf),"KEY_WORKFLOW_SCOPE")
    return {"caller_repository":repo,"caller_run":rid,"caller_commit":commit,"caller_workflow":wf,"run_attempt":1}

def admit(receipt, env):
    c=context(env)
    check(receipt)
    q=receipt["request"]
    check(q)
    require(receipt["schema"]=="janus.key.request_port.r35" and all(receipt[k]==c[k] for k in ("caller_repository","caller_run","caller_commit")),"KEY_REQUEST_BINDING")
    require(receipt.get("repository_matches_catalog") is True and receipt.get("execution_authority") is False and type(receipt.get("paid_budget")) is int and receipt["paid_budget"]==0 and type(receipt.get("provider_calls")) is int and receipt["provider_calls"]==0,"KEY_REQUEST_AUTHORITY")
    require(q["schema"]=="janus.key.resource_request.r35" and q["component"]==COMPONENT and q["task_id"]==TASK and q["capability"]=="code" and q["catalog_member"] is True and q["status"]=="PLAN_ONLY" and q["execution_authority"] is False and type(q["paid_budget"]) is int and q["paid_budget"]==0,"KEY_REQUEST_SCOPE")
    return seal({"schema":"janus.key.cpu_exam.reservation.r36a",**c,"request_sha256":receipt["sha256"],"task_id":TASK,"max_cpu_tasks":1,"paid_budget":0,"provider_calls":0,"production_authority":False,"reservation_scope":"RUNNER_LOCAL_ONLY"})

def compute():
    # Fixed, bounded integer workload. No user payload, subprocess or network.
    primes=[n for n in range(2,4097) if all(n%d for d in range(2,__import__("math").isqrt(n)+1))]
    return {"prime_count":len(primes),"prime_sum":sum(primes),"prime_sha256":hashlib.sha256(",".join(map(str,primes)).encode()).hexdigest()}

def execute(receipt,env,out):
    claim=admit(receipt,env)
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    write_once(out/"reservation.json",claim)
    payload=compute()
    result=seal({"schema":"janus.key.cpu_exam.result.r36a","request_sha256":receipt["sha256"],"reservation_sha256":claim["sha256"],"caller_run":claim["caller_run"],"caller_commit":claim["caller_commit"],"task_id":TASK,"payload":payload,"provider_calls":0,"paid_budget":0,"production_authority":False})
    write_once(out/"result.json",result)
    return result

class Tests(unittest.TestCase):
    def setUp(self):
        self.env={"GITHUB_REPOSITORY":CALLER,"GITHUB_RUN_ID":"123","GITHUB_SHA":"a"*40,"GITHUB_WORKFLOW_REF":WORKFLOW+"refs/pull/1/merge","GITHUB_EVENT_NAME":"pull_request","GITHUB_RUN_ATTEMPT":"1"}
        self.q=seal({"schema":"janus.key.resource_request.r35","component":COMPONENT,"task_id":TASK,"capability":"code","catalog_member":True,"status":"PLAN_ONLY","execution_authority":False,"paid_budget":0})
        self.r=seal({"schema":"janus.key.request_port.r35","request":self.q,"caller_repository":CALLER,"caller_run":"123","caller_commit":"a"*40,"repository_matches_catalog":True,"execution_authority":False,"provider_calls":0,"paid_budget":0})
    def test_cpu_and_duplicate(self):
        with tempfile.TemporaryDirectory() as p:
            out=execute(self.r,self.env,p)
            check(out)
            self.assertEqual(out["payload"]["prime_count"],564)
            with self.assertRaises(FileExistsError):
                execute(self.r,self.env,p)
    def test_wrong_caller(self):
        with self.assertRaises(ValueError):admit(self.r,{**self.env,"GITHUB_REPOSITORY":"other/repo"})
    def test_retry(self):
        with self.assertRaises(ValueError):admit(self.r,{**self.env,"GITHUB_RUN_ATTEMPT":"2"})
    def test_wrong_commit(self):
        with self.assertRaises(ValueError):admit(self.r,{**self.env,"GITHUB_SHA":"b"*40})
    def test_tamper(self):
        with self.assertRaises(ValueError):admit({**self.r,"paid_budget":1},self.env)
    def test_resealed_authority(self):
        with self.assertRaises(ValueError):admit(seal({**check(self.r),"execution_authority":True}),self.env)
    def test_wrong_workflow(self):
        with self.assertRaises(ValueError):admit(self.r,{**self.env,"GITHUB_WORKFLOW_REF":"other"})
    def test_failed_reservation(self):
        with tempfile.TemporaryDirectory() as p:
            Path(p,"reservation.json").touch()
            with self.assertRaises(FileExistsError):execute(self.r,self.env,p)
            self.assertFalse(Path(p,"result.json").exists())

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--request",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--test",action="store_true")
    a=p.parse_args()
    if a.test:unittest.main(argv=["key_resource_circulation","-v"])
    else:
        result=execute(read(a.request),os.environ,a.out)
        print("KEY_R36A_RESULT",json.dumps(result,sort_keys=True))
