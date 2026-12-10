"""R3.6B.8: lifecycle state machine for shadow decisions. No dispatch or promotion."""
from tools.key_cache_intelligence_r36b7 import choose
def lifecycle(state):
    if state.get("integrity") is not True:
        return {"state":"QUARANTINE","route":"HOLD","authority":False}
    if state.get("regression") is True:
        return {"state":"REJECTED","route":"ROLLBACK_PROPOSAL","authority":False}
    if state.get("admitted") is not True:
        if state.get("exam_pass") is False:
            return {"state":"REJECTED_RESEARCH_ONLY","route":choose({"local_curriculum_verified":state.get("local_curriculum_verified")}),"authority":False}
        return {"state":"CANDIDATE","route":"HOLD_EXAM","authority":False}
    if state.get("exam_pass") is not True:
        return {"state":"QUARANTINE","route":"HOLD_INCONSISTENT_ADMISSION","authority":False}
    route=choose(state.get("route_evidence",{}))
    return {"state":"ADMITTED_SHADOW","route":route,"authority":False}
