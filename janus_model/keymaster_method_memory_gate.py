"""Fail-closed, shadow-only historical method evidence gate."""
def assess_method_memory(target, evidence):
    if not target or not target.get("from_type") or not target.get("to_type"):
        return {"status": "ABSTAIN", "reason": "NO_COMPLETE_TARGET"}
    eligible = []
    for e in evidence:
        if not isinstance(e, dict) or (e.get("from_type"), e.get("to_type")) != (target["from_type"], target["to_type"]):
            continue
        if any(e.get(k) != "PASS" for k in ("independent_exam", "survive", "maat")):
            continue
        if e.get("provenance_verified") is not True or e.get("production_admission") is not True:
            continue
        gain = e.get("measured_gain")
        if not isinstance(gain, (int, float)) or isinstance(gain, bool) or not 0 < gain < float("inf"):
            continue
        if not e.get("method") or not e.get("evidence_ref"):
            continue
        eligible.append({"method": e["method"], "evidence_ref": e["evidence_ref"], "measured_gain": gain})
    if not eligible:
        return {"status": "ABSTAIN", "reason": "NO_COMPARABLE_INDEPENDENTLY_ADMITTED_GAIN"}
    return {"status": "ELIGIBLE_SHADOW_ONLY", "eligible": sorted(eligible, key=lambda x: (-x["measured_gain"], x["method"]))}
