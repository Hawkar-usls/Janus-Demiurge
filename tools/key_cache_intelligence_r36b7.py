"""KEY R3.6B.7: bounded evidence-driven route recommendation; never dispatch."""
import math
def choose(x):
    if x.get("verified_solution") is True:
        return "REUSE_VERIFIED_KNOWLEDGE"
    if x.get("cache_integrity") is False:
        return "HOLD_CORRUPT_CACHE"
    def number(k):
        v=x.get(k)
        return type(v) in (int,float) and math.isfinite(v) and v>=0
    if x.get("cache_integrity") is True and x.get("weights_admitted") is True and x.get("task_match") is True:
        if all(number(k) for k in ("restore_upper_seconds","cold_lower_seconds")) and x["restore_upper_seconds"]<x["cold_lower_seconds"]:
            return "RESTORE_ADMITTED_WEIGHTS"
    if x.get("training_checkpoint_verified") is True and x.get("resume_contract_verified") is True and x.get("retention_gate") is True and x.get("local_curriculum_verified") is True:
        if number("expected_gain_lower") and x["expected_gain_lower"]>0 and all(number(k) for k in ("resume_upper_seconds","restart_lower_seconds")) and x["resume_upper_seconds"]<x["restart_lower_seconds"]:
            return "RESUME_TRAINING_PROPOSAL"
    if x.get("local_exhausted_verified") is True and all(x.get(k) is True for k in ("billing_attested","model_attested","security_attested","terms_attested","teacher_novelty_verified","rowan_reservation_verified")):
        if all(number(k) for k in ("expected_gain_lower","credit_cost_upper","available_credits","reserve")) and x["expected_gain_lower"]>0 and x["credit_cost_upper"]>0 and x["available_credits"]-x["reserve"]>=x["credit_cost_upper"]:
            return "TEACHER_PROPOSAL_ONLY"
    if x.get("local_curriculum_verified") is True:
        return "LOCAL_CURRICULUM_PROPOSAL"
    return "HOLD_NO_PROVEN_UTILITY"
