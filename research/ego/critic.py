"""EGO R1 shadow critic. No score inflation, no promotion or dispatch authority.

Input is an untrusted evidence manifest. This evaluator cannot authenticate
independence, source receipts or exam results; therefore it cannot award PASS
or unlock EGO_TEARS. It reports claims for external verification.
"""
import hashlib
import json
import re

BASELINE = "6f879cf8d792045c77acb1c50e7769185dcf1aff"
EXAMS = ("NATIVE_LANGUAGE", "SEMANTIC_UNDERSTANDING", "TRANSFER_INTELLIGENCE",
         "CONTINUAL_LEARNING", "NIMB_EXPERIENCE_FUSION", "AUTONOMOUS_ENGINEERING",
         "SCIENTIFIC_FALSIFICATION", "RESOURCE_INDEPENDENCE")
SHA = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
HEX64 = re.compile(r"[0-9a-f]{64}")

def seal(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                           separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def review(change_sha, observations, previous=None):
    if not isinstance(change_sha, str) or not SHA.fullmatch(change_sha):
        raise ValueError("exact change SHA required")
    if not isinstance(observations, dict) or set(observations) - set(EXAMS):
        raise ValueError("unknown exam or invalid observations")
    parent = None
    if previous is not None:
        if not isinstance(previous, dict):
            raise ValueError("invalid predecessor")
        payload = {k:v for k,v in previous.items() if k != "review_sha256"}
        if previous.get("review_sha256") != seal(payload) or previous.get("baseline") != BASELINE:
            raise ValueError("predecessor seal or baseline mismatch")
        if previous.get("change_sha") == change_sha:
            raise ValueError("duplicate immediate change")
        parent = previous["review_sha256"]
    results = {}
    for exam in EXAMS:
        item = observations.get(exam)
        result = {"verdict":"UNKNOWN", "reason":"NO_AUTHENTICATED_INDEPENDENT_EVIDENCE"}
        if item is not None:
            if not isinstance(item, dict):
                raise ValueError("invalid observation")
            claimed = item.get("verdict")
            digest = item.get("receipt_sha256")
            if claimed not in ("PASS", "FAIL", "UNKNOWN"):
                raise ValueError("invalid claimed verdict")
            if not isinstance(digest, str) or not HEX64.fullmatch(digest):
                raise ValueError("receipt digest required")
            if item.get("change_sha") != change_sha:
                raise ValueError("evidence bound to wrong change")
            result.update({"reported_verdict":claimed, "receipt_sha256":digest,
                           "reason":"UNVERIFIED_REPORTED_RESULT"})
        results[exam] = result
    record = {"schema":"janus.ego.shadow.review.v1", "baseline":BASELINE,
              "change_sha":change_sha, "parent_review_sha256":parent,
              "results":results, "historical_expert_score":3.6,
              "new_score":None, "ego_tears":"LOCKED", "authority":False,
              "independent_verification":False}
    record["review_sha256"] = seal(record)
    return record
