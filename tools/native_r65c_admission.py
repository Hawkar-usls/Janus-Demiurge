"""Pure R65C routing contract; never grants production training authority."""
from janus_model.extensions import temporal_address as t

def research_route(plan, admission, parent, run, attempt):
    if not (
        attempt == "1" and t.verified(admission)
        and admission.get("schema") == "janus.phylogenesis.r311e.admission"
        and admission.get("force_scope") == "SOURCE_REUSE_ONLY__NO_METHOD_OVERRIDE"
        and admission.get("promotion_authority") is False
        and plan.get("parent") == admission.get("parent") == parent
        and plan.get("run") == admission.get("run") == run
        and plan.get("attempt") == admission.get("attempt") == attempt
        and admission.get("plan_sha256") == t.digest(plan)
        and type(admission.get("forced")) is bool
        and type(admission.get("allow_training")) is bool
    ):
        raise ValueError("R65C_GATE")
    if admission["allow_training"]:
        return "R65C_SKIPPED_NATIVE_TRAINING_ADMITTED"
    if admission["forced"]:
        return "R65C_HOLD_FORCE_REQUEST_NO_RESEARCH_OVERRIDE"
    return "R65C_RESEARCH_ELIGIBLE_FOR_REMAINING_GATES"
