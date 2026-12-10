"""EGO R1.2: independently signed evidence intake, experimental only.

No production trust root is enrolled. Test keys must never be trusted live.
A signature authenticates the signer, not scientific correctness.
"""
import hashlib
import json
import pathlib
import re
import subprocess
import tempfile
from critic import BASELINE, EXAMS, seal

HEX = re.compile(r"[0-9a-f]{64}")
SHA = re.compile(r"[0-9a-f]{40}")
MAX_TASKS = 4096
REPAIR = {
    "NATIVE_LANGUAGE": "AUTODIDACT_LANGUAGE",
    "SEMANTIC_UNDERSTANDING": "AUTODIDACT_SEMANTICS",
    "TRANSFER_INTELLIGENCE": "RUBICON_TRANSFER",
    "CONTINUAL_LEARNING": "AUTODIDACT_RETENTION",
    "NIMB_EXPERIENCE_FUSION": "NIMB_FUSION",
    "AUTONOMOUS_ENGINEERING": "RUBICON_ENGINEERING",
    "SCIENTIFIC_FALSIFICATION": "AIFC_COUNTEREVIDENCE",
    "RESOURCE_INDEPENDENCE": "KEY_ROWAN_I0_RESOURCE",
}

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",",":"),
                      ensure_ascii=False, allow_nan=False).encode()

def verify_signature(key, payload, signature, pinned_key_sha):
    if not isinstance(key, bytes) or len(key)>4096 or hashlib.sha256(key).hexdigest()!=pinned_key_sha:
        raise ValueError("untrusted key")
    if not isinstance(signature, bytes) or len(signature)!=64:
        raise ValueError("invalid Ed25519 signature")
    with tempfile.TemporaryDirectory() as d:
        p=pathlib.Path(d)
        for name,data in (("key",key),("payload",canonical(payload)),("signature",signature)):
            (p/name).write_bytes(data)
        cmd=["openssl","pkeyutl","-verify","-pubin","-inkey",str(p/"key"),
             "-rawin","-in",str(p/"payload"),"-sigfile",str(p/"signature")]
        if subprocess.run(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=5).returncode:
            raise ValueError("signature rejected")

def assess(receipt, signature, key, policy, pinned_policy_sha, target, predecessor):
    # Pins must come from a separately reviewed trust root, never from receipt.
    if not SHA.fullmatch(target) or not SHA.fullmatch(predecessor):
        raise ValueError("exact Git SHA required")
    if seal(policy)!=pinned_policy_sha:
        raise ValueError("policy drift")
    if set(policy)!={"schema","custodian","key_sha256","exams"} or policy["schema"]!="janus.ego.exam_policy.v1":
        raise ValueError("policy schema")
    if not policy["custodian"] or set(policy["exams"])!=set(EXAMS):
        raise ValueError("incomplete preregistration")
    required={"schema","baseline","policy_sha256","custodian","target","predecessor",
              "exam","bank_sha256","compute_profile_sha256","external_llm","rows"}
    if set(receipt)!=required or receipt["schema"]!="janus.ego.exam_receipt.v1":
        raise ValueError("receipt schema")
    if (receipt["baseline"]!=BASELINE or receipt["policy_sha256"]!=pinned_policy_sha
        or receipt["custodian"]!=policy["custodian"] or receipt["target"]!=target
        or receipt["predecessor"]!=predecessor or receipt["external_llm"] is not False):
        raise ValueError("receipt binding")
    exam=receipt["exam"]
    if exam not in EXAMS:
        raise ValueError("invalid exam")
    cfg=policy["exams"][exam]
    if set(cfg)!={"bank_sha256","compute_profile_sha256","min_tasks","min_correct_bps","min_gain_bps"}:
        raise ValueError("exam policy schema")
    for name in ("bank_sha256","compute_profile_sha256"):
        if not isinstance(cfg[name],str) or not HEX.fullmatch(cfg[name]) or receipt[name]!=cfg[name]:
            raise ValueError("bank or compute profile mismatch")
    nmin=cfg["min_tasks"]
    threshold=cfg["min_correct_bps"]
    gain=cfg["min_gain_bps"]
    if type(nmin)!=int or not 1<=nmin<=MAX_TASKS or type(threshold)!=int or not 1<=threshold<=10000 or type(gain)!=int or not 1<=gain<=10000:
        raise ValueError("invalid frozen thresholds")
    rows=receipt["rows"]
    if not isinstance(rows,list) or not nmin<=len(rows)<=MAX_TASKS:
        raise ValueError("insufficient or oversized exam")
    ids=set()
    for row in rows:
        if set(row)!={"id","before","after","control"} or not isinstance(row["id"],str) or not HEX.fullmatch(row["id"]) or row["id"] in ids:
            raise ValueError("invalid or duplicate item")
        ids.add(row["id"])
        if any(type(row[k])!=bool for k in ("before","after","control")):
            raise ValueError("item verdict must be boolean")
    if seal(sorted(ids)) != cfg["bank_sha256"]:
        raise ValueError("item membership differs from committed bank")
    verify_signature(key,receipt,signature,policy["key_sha256"])
    n=len(rows)
    before=sum(r["before"] for r in rows)
    after=sum(r["after"] for r in rows)
    control=sum(r["control"] for r in rows)
    losses=sum(r["before"] and not r["after"] for r in rows)
    passed=(losses==0 and after*10000>=threshold*n and
            (after-before)*10000>=gain*n and (after-control)*10000>=gain*n)
    return {"exam":exam,"verdict":"PASS" if passed else "FAIL","receipt_sha256":seal(receipt),
            "policy_sha256":pinned_policy_sha,"target":target,"predecessor":predecessor,
            "n":n,"before":before,"after":after,"control":control,"protected_losses":losses,
            "claim_ceiling":"SIGNED_BINARY_EXAM_DIAGNOSTIC_NOT_NATIVE_ADMISSION"}

def shadow_plan(verified, budget=0):
    # This is advisory only: no dispatch, training, or mutation.
    if type(budget)!=int or not 0<=budget<=8:
        raise ValueError("invalid proposal budget")
    if set(verified)-set(EXAMS):
        raise ValueError("unknown exam")
    rows=[]
    for exam in EXAMS:
        v=verified.get(exam,{}).get("verdict","UNKNOWN")
        if v not in ("PASS","FAIL","UNKNOWN"):
            raise ValueError("invalid verdict")
        rows.append({"exam":exam,"verdict":v,"debt":int(v!="PASS"),
                     "repair":REPAIR[exam] if v=="FAIL" else None})
    proposals=[{"exam":r["exam"],"route":r["repair"],"authority":False}
               for r in rows if r["repair"]][:budget]
    return {"lanes":rows,"open_debt":sum(r["debt"] for r in rows),
            "confirmed_failures":sum(r["verdict"]=="FAIL" for r in rows),
            "unknown":sum(r["verdict"]=="UNKNOWN" for r in rows),
            "proposals":proposals,"forecast":None,"new_score":None,
            "ego_tears":"LOCKED","native_authority":False,"external_paid_calls":0}
