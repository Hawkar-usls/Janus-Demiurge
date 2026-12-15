"""EGO R1.2: independently signed evidence intake, experimental only.

No production trust root is enrolled. Test keys must never be trusted live.
A signature authenticates the signer, not scientific correctness.
"""
import hashlib
import json
import math
import pathlib
import re
import subprocess
import tempfile
import uuid
from datetime import datetime, timezone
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

def salted_commitment(domain, value, salt):
    if domain not in {"task","prompt","answer","scorer","split"}:
        raise ValueError("unknown commitment domain")
    if not isinstance(salt,bytes) or not 16<=len(salt)<=1024:
        raise ValueError("commitment salt must be 16..1024 private bytes")
    preimage=(b"JANUS-EGO-COMMITMENT-V1\0"+domain.encode("ascii")+b"\0"
              +salt+b"\0"+canonical(value))
    return {"commitment_sha256":hashlib.sha256(preimage).hexdigest(),
            "salt_sha256":hashlib.sha256(salt).hexdigest()}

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

def _utc(value):
    if not isinstance(value, str) or not value.endswith("Z"):
        raise ValueError("UTC timestamp required")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as exc:
        raise ValueError("invalid UTC timestamp") from exc
    if parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError("UTC timestamp required")
    return parsed.timestamp()

def _digest(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None

def _finite_number(value):
    return type(value) is int or type(value) is float and math.isfinite(value)

def replay_registry_seal(used_runs):
    if (not isinstance(used_runs,(list,tuple,set))
            or any(not isinstance(item,str) for item in used_runs)
            or len(set(used_runs))!=len(used_runs)):
        raise ValueError("invalid replay registry")
    return seal({"schema":"janus.ego.replay_registry.v1","runs":sorted(used_runs)})

def validate_enrollment(enrollment, approval, key, now, pinned_approval_sha,
                        revoked_fingerprints=(), test_only=False):
    required={"schema","custodian_id","custodian_type","key_sha256","scope",
              "not_before","expires_at","approval_sha256","status","test_fixture"}
    if not isinstance(enrollment,dict) or set(enrollment)!=required:
        raise ValueError("enrollment schema")
    approval_fields={"schema","approval_id","custodian_id","approver","key_sha256",
                     "scope","approved_at","expires_at","independence_attested",
                     "access_control_sha256","isolation_attestation_sha256","separation"}
    if not isinstance(approval,dict) or set(approval)!=approval_fields:
        raise ValueError("approval schema")
    fingerprint=(hashlib.sha256(key).hexdigest()
                 if isinstance(key,bytes) and 0<len(key)<=4096 else None)
    if (enrollment["schema"]!="janus.ego.custodian_enrollment.v1"
            or approval["schema"]!="janus.ego.enrollment_approval.v1"
            or not isinstance(enrollment["custodian_id"],str)
            or not enrollment["custodian_id"]
            or enrollment["custodian_type"] not in ("INDEPENDENT_HUMAN_ORG","INDEPENDENT_SERVICE")
            or enrollment["scope"]!="JANUS_EGO_EXAM_V2"
            or approval["scope"]!=enrollment["scope"]
            or enrollment["key_sha256"]!=fingerprint
            or approval["key_sha256"]!=fingerprint
            or enrollment["approval_sha256"]!=pinned_approval_sha
            or seal(approval)!=pinned_approval_sha
            or approval["custodian_id"]!=enrollment["custodian_id"]
            or approval["approver"]==enrollment["custodian_id"]
            or approval["independence_attested"] is not True
            or not _digest(approval["access_control_sha256"])
            or not _digest(approval["isolation_attestation_sha256"])):
        raise ValueError("unapproved or mismatched custodian")
    separation={"candidate_bank_read","candidate_answers_read","candidate_key_read",
                "trainer_bank_read","trainer_answers_read","trainer_key_read",
                "copilot_bank_read","copilot_answers_read","copilot_key_read",
                "scorer_candidate_writable","scorer_trainer_writable",
                "scorer_copilot_writable"}
    if (not isinstance(approval["separation"],dict)
            or set(approval["separation"])!=separation
            or any(value is not False for key_name,value in approval["separation"].items())):
        raise ValueError("custody separation not approved")
    if (not _finite_number(now)
            or type(test_only) is not bool
            or not _digest(pinned_approval_sha)
            or not _finite_number(enrollment["not_before"])
            or not _finite_number(enrollment["expires_at"])
            or not _finite_number(approval["expires_at"])
            or enrollment["not_before"]>=enrollment["expires_at"]
            or not enrollment["not_before"]<=now<enrollment["expires_at"]
            or enrollment["expires_at"]!=approval["expires_at"]
            or type(enrollment["test_fixture"]) is not bool
            or enrollment["test_fixture"] is not test_only
            or enrollment["status"]!=("TEST_ONLY" if test_only else "ACTIVE")
            or fingerprint in set(revoked_fingerprints)):
        raise ValueError("expired, revoked, or test-only enrollment")
    if (not isinstance(approval["approval_id"],str) or not approval["approval_id"]
            or not isinstance(approval["approver"],str) or not approval["approver"]
            or _utc(approval["approved_at"])>now):
        raise ValueError("invalid approval record")
    return {"custodian_id":enrollment["custodian_id"],"key_sha256":fingerprint,
            "scope":enrollment["scope"],"status":enrollment["status"],
            "approval_sha256":pinned_approval_sha}

def assess_v2(receipt, signature, key, policy, pinned_policy_sha, enrollment,
              approval, now, target, parent, seen_exam_runs,
              pinned_replay_registry_sha256, expected_evidence,
              pinned_evidence_sha256,
              revoked_fingerprints=(), test_only=False):
    required={"schema","baseline","policy_sha256","custodian_id","evaluator_id",
              "target","parent_checkpoint_sha256","parent_tensor_sha256",
              "candidate_checkpoint_sha256","candidate_tensor_sha256","candidate_freeze",
              "exam","exam_id","run_attempt","bank_version","commitments",
              "bank_registered_at","training_started_at","compute_profile_sha256",
              "challenge","scoring_evidence_sha256","labels","overlap_count",
              "nimb_parent_sha256","nimb_ledger_sha256","aifc_provenance_sha256",
              "rows","fixture_mode"}
    if not isinstance(policy,dict) or set(policy)!={"schema","custodian_id",
            "approval_sha256","key_sha256","target","parent_checkpoint_sha256",
            "nimb_ledger_sha256","aifc_provenance_sha256","enrollment_sha256","exams"}:
        raise ValueError("missing or invalid v2 policy")
    if seal(policy)!=pinned_policy_sha or policy["schema"]!="janus.ego.exam_policy.v2":
        raise ValueError("policy pin mismatch")
    if not isinstance(policy["exams"],dict) or set(policy["exams"])!=set(EXAMS):
        raise ValueError("incomplete frozen exam policy")
    if not isinstance(receipt,dict) or set(receipt)!=required:
        raise ValueError("v2 receipt schema")
    if seal(enrollment)!=policy["enrollment_sha256"]:
        raise ValueError("enrollment pin mismatch")
    enrolled=validate_enrollment(enrollment,approval,key,now,
        policy["approval_sha256"],revoked_fingerprints,test_only)
    if (receipt["schema"]!="janus.ego.exam_receipt.v2"
            or receipt["baseline"]!=BASELINE
            or receipt["policy_sha256"]!=pinned_policy_sha
            or receipt["custodian_id"]!=enrolled["custodian_id"]
            or receipt["evaluator_id"]!=enrolled["custodian_id"]
            or policy["custodian_id"]!=enrolled["custodian_id"]
            or policy["key_sha256"]!=enrolled["key_sha256"]
            or receipt["target"]!=target or policy["target"]!=target
            or receipt["parent_checkpoint_sha256"]!=parent
            or policy["parent_checkpoint_sha256"]!=parent
            or receipt["nimb_parent_sha256"]!=parent
            or receipt["nimb_ledger_sha256"]!=policy["nimb_ledger_sha256"]
            or receipt["aifc_provenance_sha256"]!=policy["aifc_provenance_sha256"]
            or receipt["fixture_mode"]!=("TEST_ONLY" if test_only else "OWNER_APPROVED")):
        raise ValueError("v2 receipt binding")
    if not SHA.fullmatch(receipt["target"]):
        raise ValueError("invalid target SHA")
    for field in ("parent_checkpoint_sha256","parent_tensor_sha256",
                  "candidate_checkpoint_sha256","candidate_tensor_sha256",
                  "scoring_evidence_sha256","nimb_parent_sha256","nimb_ledger_sha256",
                  "aifc_provenance_sha256"):
        if not _digest(receipt[field]):
            raise ValueError("invalid receipt digest")
    if (not isinstance(receipt["exam"],str) or receipt["exam"] not in EXAMS
            or not isinstance(receipt["exam_id"],str)
            or str(uuid.UUID(receipt["exam_id"]))!=receipt["exam_id"]
            or type(receipt["run_attempt"]) is not int or receipt["run_attempt"]<1):
        raise ValueError("invalid exam identity")
    replay_pin=replay_registry_seal(seen_exam_runs)
    if (not _digest(pinned_replay_registry_sha256)
            or replay_pin!=pinned_replay_registry_sha256):
        raise ValueError("replay registry pin mismatch")
    identity=f'{receipt["exam_id"]}:{receipt["run_attempt"]}'
    if identity in set(seen_exam_runs):
        raise ValueError("replayed exam run")
    cfg=policy["exams"].get(receipt["exam"]) if isinstance(policy["exams"],dict) else None
    cfg_fields={"bank_version","bank_commitments_sha256","rows_commitment_sha256",
                "compute_profile_sha256","min_tasks","min_correct_bps","min_gain_bps"}
    if not isinstance(cfg,dict) or set(cfg)!=cfg_fields:
        raise ValueError("exam policy schema")
    commitments=receipt["commitments"]
    commitment_names={"task","prompt","answer","scorer","split"}
    if (not isinstance(commitments,dict) or set(commitments)!=commitment_names
            or any(not isinstance(item,dict) or set(item)!={"commitment_sha256","salt_sha256"}
                   or not _digest(item["commitment_sha256"]) or not _digest(item["salt_sha256"])
                   for item in commitments.values())
            or seal(commitments)!=cfg["bank_commitments_sha256"]
            or receipt["bank_version"]!=cfg["bank_version"]
            or receipt["compute_profile_sha256"]!=cfg["compute_profile_sha256"]):
        raise ValueError("bank or compute profile mismatch")
    freeze=receipt["candidate_freeze"]
    freeze_fields={"receipt_sha256","target","checkpoint_sha256","tensor_sha256","frozen_at"}
    challenge=receipt["challenge"]
    challenge_fields={"release_sha256","response_sha256","released_at","submitted_at","labels_released_at"}
    if (not isinstance(freeze,dict) or set(freeze)!=freeze_fields
            or not isinstance(challenge,dict) or set(challenge)!=challenge_fields):
        raise ValueError("missing candidate freeze or challenge evidence")
    for field in ("receipt_sha256","checkpoint_sha256","tensor_sha256"):
        if not _digest(freeze[field]): raise ValueError("invalid freeze digest")
    for field in ("release_sha256","response_sha256"):
        if not _digest(challenge[field]): raise ValueError("invalid challenge digest")
    if (freeze["target"]!=target
            or freeze["checkpoint_sha256"]!=receipt["candidate_checkpoint_sha256"]
            or freeze["tensor_sha256"]!=receipt["candidate_tensor_sha256"]):
        raise ValueError("candidate freeze mismatch")
    evidence_fields={"candidate_freeze","release_sha256","response_sha256",
                     "scoring_evidence_sha256"}
    if (not isinstance(expected_evidence,dict)
            or set(expected_evidence)!=evidence_fields
            or not _digest(pinned_evidence_sha256)
            or seal(expected_evidence)!=pinned_evidence_sha256
            or expected_evidence["candidate_freeze"]!=freeze
            or expected_evidence["release_sha256"]!=challenge["release_sha256"]
            or expected_evidence["response_sha256"]!=challenge["response_sha256"]
            or expected_evidence["scoring_evidence_sha256"]!=receipt["scoring_evidence_sha256"]):
        raise ValueError("independent evidence pin mismatch")
    bank_registered=_utc(receipt["bank_registered_at"])
    training_started=_utc(receipt["training_started_at"])
    frozen=_utc(freeze["frozen_at"])
    released=_utc(challenge["released_at"])
    submitted=_utc(challenge["submitted_at"])
    labels_released=_utc(challenge["labels_released_at"])
    if not bank_registered<training_started<frozen<released<submitted<labels_released:
        raise ValueError("invalid registration, freeze, or disclosure order")
    if labels_released>now:
        raise ValueError("future exam event")
    labels=receipt["labels"]
    if (not isinstance(labels,dict)
            or set(labels)!={"candidate_access","trainer_access","copilot_access","inference_access"}
            or any(value is not False for value in labels.values())
            or type(receipt["overlap_count"]) is not int or receipt["overlap_count"]!=0):
        raise ValueError("label isolation or split overlap failure")
    rows=receipt["rows"]
    if not isinstance(rows,list) or not 1<=len(rows)<=MAX_TASKS:
        raise ValueError("insufficient or oversized exam")
    ids=set()
    for row in rows:
        if (not isinstance(row,dict)
                or set(row)!={"id","task_commitment_sha256","label_commitment_sha256",
                              "before","after","control"}
                or not isinstance(row["id"],str) or not HEX.fullmatch(row["id"])
                or row["id"] in ids
                or not _digest(row["task_commitment_sha256"])
                or not _digest(row["label_commitment_sha256"])
                or any(type(row[k]) is not bool for k in ("before","after","control"))):
            raise ValueError("invalid or duplicate scoring row")
        ids.add(row["id"])
    row_commitments=sorted([[row["id"],row["task_commitment_sha256"],
                             row["label_commitment_sha256"]] for row in rows])
    if seal(row_commitments)!=cfg["rows_commitment_sha256"]:
        raise ValueError("registered task or label commitment mismatch")
    nmin, threshold, gain=(cfg["min_tasks"],cfg["min_correct_bps"],cfg["min_gain_bps"])
    if (type(nmin) is not int or not 1<=nmin<=MAX_TASKS
            or type(threshold) is not int or not 1<=threshold<=10000
            or type(gain) is not int or not 1<=gain<=10000):
        raise ValueError("invalid frozen thresholds")
    if len(rows)<nmin:
        raise ValueError("insufficient exam")
    verify_signature(key,receipt,signature,enrolled["key_sha256"])
    n=len(rows)
    before=sum(row["before"] for row in rows)
    after=sum(row["after"] for row in rows)
    control=sum(row["control"] for row in rows)
    losses=sum(row["before"] and not row["after"] for row in rows)
    verdict=("PASS" if losses==0 and after*10000>=threshold*n
             and (after-before)*10000>=gain*n and (after-control)*10000>=gain*n else "FAIL")
    result={"exam":receipt["exam"],"exam_id":receipt["exam_id"],
            "run_attempt":receipt["run_attempt"],
            "verdict":"TEST_ONLY" if test_only else "HOLD",
            "receipt_sha256":seal(receipt),"policy_sha256":pinned_policy_sha,
            "replay_registry_sha256":replay_pin,
            "target":target,"parent_checkpoint_sha256":parent,"n":n,
            "before":before,"after":after,"control":control,
            "protected_losses":losses,"new_score":None,"authority":False,
            "claim_ceiling":"SIGNED_CUSTODY_DIAGNOSTIC_NOT_SCIENTIFIC_VALIDITY"}
    if test_only:
        result["test_fixture_gate"]="TEST_ONLY_ACCEPTED" if verdict=="PASS" else "TEST_ONLY_REJECTED"
    else:
        result["hold_reason"]="AUTHORITATIVE_REPLAY_CONSUMPTION_AND_PROVENANCE_REQUIRED"
    return result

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
