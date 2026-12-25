"""Authenticated DEMI-HEAD mechanism signal admission, without execution.

A matching HMAC proves possession of the shared secret, not human identity.
An externally durable replay ledger and authorized GitHub runner are required
before dispatch; this module never executes code or invokes GitHub APIs.
"""
import hashlib
import hmac
import json
import re

SCHEMA = "janus.demi_head.mechanism_signal.r2"
HEX = re.compile(r"[0-9a-f]{64}\Z")
FIELDS = {"schema", "issuer", "signal_id", "mechanism_id", "workflow_path",
          "target_commit_sha", "source_sha256", "signature"}
PATH_PREFIX = ".github/workflows/"

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")

def sign(body, secret):
    if not isinstance(secret, (bytes, bytearray)) or len(secret) < 32:
        raise ValueError("SECRET_MISSING_OR_WEAK")
    return hmac.new(secret, canonical(body), hashlib.sha256).hexdigest()

def verify(signal, secret, *, trusted_main_sha, allowlist, consumed_signal_ids=None):
    receipt = {"schema": "janus.conductor.demi_head_admission.r1",
               "signal_id": signal.get("signal_id") if isinstance(signal, dict) else None,
               "status": "HOLD", "execution_authorized": False,
               "execution_performed": False, "training_admission": False,
               "champion_change": False}
    if not isinstance(signal, dict) or set(signal) != FIELDS:
        receipt["status"] = "INVALID_SCHEMA"
        return receipt
    body = {k: v for k, v in signal.items() if k != "signature"}
    if any(not isinstance(v, str) for v in signal.values()):
        receipt["status"] = "INVALID_FIELDS"
    elif (signal["schema"] != SCHEMA or signal["issuer"] != "DEMI-HEAD"
          or not re.fullmatch(r"[A-Za-z0-9._:-]{1,120}", signal["signal_id"])
          or not COMMIT_SHA.fullmatch(signal["target_commit_sha"])
          or not HEX.fullmatch(signal["source_sha256"])
          or not HEX.fullmatch(signal["signature"])):
        receipt["status"] = "INVALID_FIELDS"
    elif not isinstance(secret, (bytes, bytearray)) or len(secret) < 32:
        receipt["status"] = "AUTH_SECRET_UNAVAILABLE"
    elif not hmac.compare_digest(sign(body, secret), signal["signature"]):
        receipt["status"] = "INVALID_SIGNATURE"
    elif signal["target_commit_sha"] != trusted_main_sha:
        receipt["status"] = "STALE_MAIN_SHA"
    elif type(allowlist) is not dict or signal["mechanism_id"] not in allowlist:
        receipt["status"] = "NOT_ALLOWLISTED"
    else:
        target = allowlist[signal["mechanism_id"]]
        if (type(target) is not dict or set(target) != {"workflow_path", "source_sha256"}
            or target["workflow_path"] != signal["workflow_path"]
            or target["source_sha256"] != signal["source_sha256"]
            or not signal["workflow_path"].startswith(PATH_PREFIX)
            or not signal["workflow_path"].endswith(".yml")
            or ".." in signal["workflow_path"]):
            receipt["status"] = "WORKFLOW_OR_SOURCE_PIN_MISMATCH"
        elif consumed_signal_ids is None:
            receipt["status"] = "HOLD_DURABLE_REPLAY_LEDGER_UNAVAILABLE"
        elif signal["signal_id"] in consumed_signal_ids:
            receipt["status"] = "REPLAY_REJECTED"
        else:
            receipt["status"] = "AUTHENTICATED_PREFLIGHT_ONLY"
    return receipt
