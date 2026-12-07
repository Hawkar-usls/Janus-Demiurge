"""I0 x FLOW: bounded, offline advisory policy; no executor or authority."""
from __future__ import annotations
import hashlib
import json
from fractions import Fraction
import i0_measurement_adapter as i0

SCHEMA = "janus.flow.i0.wave_advice.v1"
SIZES = (1, 2, 4, 8)
MAX_HISTORY = 64

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()

def _int(v, minimum=0):
    return type(v) is int and v >= minimum

def _fields(obj, keys):
    return isinstance(obj, dict) and set(obj) == set(keys.split())

def _hex(v):
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)

def choose(state, history):
    """Read only past finalized operational work, never hash quality or target hits.

    Work units are abstract scheduler units; they are not energy, hashes or
    provider credits. All operational inputs require separate authentication
    before any production use. Returns advice only.
    """
    if not _fields(state, "epoch available quota free_confirmed authorized cancelled in_flight drained"):
        raise ValueError("state fields")
    if not _int(state["epoch"]) or not _int(state["in_flight"]):
        raise ValueError("state integer")
    if any(type(state[k]) is not bool for k in ("free_confirmed","authorized","cancelled","drained")):
        raise ValueError("state flag")
    if state["available"] not in ("OBSERVED", "UNKNOWN", "STALE", "CONTAMINATED"):
        raise ValueError("availability")
    quota = state["quota"]
    if quota is not None and not _int(quota):
        raise ValueError("quota")
    if state["available"] != "OBSERVED" and quota is not None:
        raise ValueError("unobserved quota must remain unknown")
    if not isinstance(history, list) or len(history) > MAX_HISTORY:
        raise ValueError("bounded history")
    seen = set()
    previous = -1
    for h in history:
        if not _fields(h, "epoch size cost useful status receipt_sha256"):
            raise ValueError("feedback fields")
        if (not _int(h["epoch"]) or not previous < h["epoch"] < state["epoch"]
                or type(h["size"]) is not int or h["size"] not in SIZES
                or not _int(h["cost"], 1) or h["cost"] < h["size"]
                or not _hex(h["receipt_sha256"]) or h["receipt_sha256"] in seen):
            raise ValueError("feedback binding")
        if h["status"] not in ("FINALIZED", "FAILED", "UNKNOWN"):
            raise ValueError("feedback status")
        if h["status"] == "UNKNOWN":
            if h["useful"] is not None:
                raise ValueError("unknown is not zero")
        elif not _int(h["useful"]) or h["useful"] > h["size"] or (h["status"] == "FAILED" and h["useful"] != 0):
            raise ValueError("feedback useful work")
        previous = h["epoch"]
        seen.add(h["receipt_sha256"])
    def result(action, size, reason):
        return {"action":action, "suggested_batch":size, "reason":reason,
                "authority_delta":0, "execution_permitted":False}
    if state["cancelled"] or not state["authorized"] or not state["free_confirmed"]:
        return result("STOP", 0, "permission_or_free_only")
    if state["available"] != "OBSERVED" or quota is None:
        return result("HOLD", 0, "quota_unknown")
    if state["in_flight"] or not state["drained"]:
        return result("DRAIN", 0, "prior_wave_not_finalized")
    if quota == 0:
        return result("HOLD", 0, "quota_exhausted")
    eligible = [s for s in SIZES if s <= quota]
    known = [h for h in history if h["status"] != "UNKNOWN"]
    # Explore each size once per retained history, without treating unknown as failure.
    for s in eligible:
        if not any(h["size"] == s for h in history):
            return result("PROBE", s, "untried_batch")
    if not known or not any(h["size"] in eligible for h in known):
        return result("HOLD", 0, "no_verified_feedback")
    def score(s):
        recent = [h for h in known if h["size"] == s][-4:]
        return Fraction(sum(h["useful"] for h in recent), sum(h["cost"] for h in recent)) if recent else Fraction(-1)
    best = max(eligible, key=lambda s: (score(s), -s))
    # Periodic bounded exploration to recover after a regime shift.
    if state["epoch"] % 5 == 0:
        best = eligible[(state["epoch"] // 5) % len(eligible)]
        return result("PROBE", best, "bounded_reexploration")
    return result("GLIDE", best, "recent_finalized_useful_work_per_cost")

def build_packet(summary, receipt, state, history):
    if not i0.verify_receipt(summary, receipt):
        raise ValueError("I0 receipt replay failed")
    if receipt["evidence_controls"]["integrity_valid"] is not True or receipt["status"] in ("BLOCKED","REVOKED_BY_NEW_EVIDENCE","NOT_EVALUATED","INSUFFICIENT_DATA"):
        raise ValueError("I0 receipt not usable")
    body = {"schema":SCHEMA, "measurement_receipt_sha256":receipt["receipt_sha256"],
            "state_sha256":digest(state), "history_sha256":digest(history),
            "decision":choose(state, history), "source_truth_established":False,
            "scientific_claim_promotion":False, "live_delivery_established":False,
            "mode":"SHADOW_ONLY"}
    body["packet_sha256"] = digest(body)
    return body

def verify_packet(summary, receipt, state, history, packet):
    try:
        return packet == build_packet(summary, receipt, state, history)
    except (ValueError, TypeError, KeyError):
        return False
