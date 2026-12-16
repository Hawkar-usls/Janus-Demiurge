"""ARCUS proportional neural capacity proposal for the next registry experiment.

Advisory only: capacity is measured in parameters and context, not document
count. A real source cohort and an execution envelope are required. Compare the
same new sources and fit-only guard at equal data exposure before admitting any
increase. Independent MAAT and NIMB custody remain mandatory.
"""
from math import floor, isfinite, isqrt
from tools.arcus_elastic_context import plan_context


def propose(*, parent, parent_parameters, source_lengths, attention_pairs,
            checkpoint_limit, previously_exercised_parameters):
    lengths=list(source_lengths)
    if not lengths or any(type(v) is not int or v<1 for v in lengths):
        raise ValueError("PROPORTIONAL_GROWTH_REAL_SOURCE_LENGTHS_REQUIRED")
    if type(parent_parameters) is not int or parent_parameters<=0 or (
            type(previously_exercised_parameters) is not int or
            previously_exercised_parameters<parent_parameters):
        raise ValueError("PROPORTIONAL_GROWTH_PARAMETER_ENVELOPE")
    window_cap=min(isqrt(attention_pairs),checkpoint_limit)
    window_lengths=[min(v,window_cap) for v in lengths]
    context=plan_context(parent["context_length"],window_lengths,
                         attention_pairs=attention_pairs,checkpoint_limit=checkpoint_limit)
    chosen=context["chosen"]
    # Workload pressure counts only the portion of the prospective input
    # that does not fit into inherited context. Never infer capacity from the
    # count of registry files or claim this is acquired knowledge.
    fit_lengths=[min(v,chosen) for v in lengths]
    pressure=sum(max(0,v-parent["context_length"]) for v in fit_lengths)/sum(fit_lengths)
    if not isfinite(pressure):
        raise ValueError("PROPORTIONAL_GROWTH_PRESSURE")
    d=parent["d_model"]
    per_ff_quantum=parent["n_layers"]*(2*d*d+d)
    context_delta=(chosen-parent["context_length"])*d
    control_parameters=parent_parameters+context_delta
    if control_parameters>previously_exercised_parameters:
        raise ValueError("PROPORTIONAL_GROWTH_CONTEXT_ENVELOPE")
    # The proportional budget is an exploratory hypothesis, not a law of
    # model quality. One FFN quantum per study limits confounding; the next
    # study may start from the independently admitted enlarged parent.
    cap=min(previously_exercised_parameters,
            parent_parameters+max(context_delta,floor(parent_parameters*pressure)))
    extra_ff=int(pressure>0 and control_parameters+per_ff_quantum<=cap)
    candidate={**parent,"context_length":chosen,"ff_mult":parent["ff_mult"]+extra_ff}
    control={**parent,"context_length":chosen}
    return {"status":"MATCHED_GROWTH_STUDY_REQUIRED" if extra_ff else "NO_JUSTIFIED_FFN_GROWTH",
            "context":context,"long_input_pressure":pressure,
            "source_lengths":lengths,"deferred_source_units":sum(max(0,v-chosen) for v in lengths),
            "parent_parameters":parent_parameters,
            "context_control":{"config":control,"parameters":control_parameters},
            "proportional_candidate":{"config":candidate,"parameters":control_parameters+extra_ff*per_ff_quantum},
            "parameter_budget":cap,"ffn_growth_quantum":per_ff_quantum,
            "same_source_exposure_required":True,"same_fit_guard_required":True,
            "require_exact_inherited_prefixes":True,"require_independent_maat":True,
            "require_durable_nimb_custody":True,"production_authority":False,
            "policy_scope":"PROSPECTIVE_RESEARCH__NO_AUTOMATIC_PROMOTION"}


def diagnostic():
    import hashlib,json,os
    from pathlib import Path
    state=Path("demiurge/conductor/state/REGISTRY_ASSIMILATION_R2")
    def checked(path):
        obj=json.loads(path.read_text())
        digest=hashlib.sha256(json.dumps({k:v for k,v in obj.items() if k!="sha256"},
            sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
        if digest!=obj["sha256"]:
            raise ValueError("R3_PREDECESSOR_SEAL")
        return obj
    r=checked(state/"result.json")
    plan=checked(state/"r2-plan.json")
    if r["plan"]!=plan["sha256"] or r["production_authority"] is not False:
        raise ValueError("R3_PREDECESSOR_BIND")
    # Observed workload for engineering sizing only, excluded from future fit.
    mig=r["migration"]
    native=json.loads(Path("janus_model/state/JANUS_MODEL_STATE.json").read_text())
    if native["checkpoint_sha256"]!=r["parent"]:
        raise ValueError("R3_PARENT_CHANGED_REPLAN_REQUIRED")
    candidate=propose(parent=native["config"],parent_parameters=mig["old_parameters"],
        source_lengths=[v["bytes"]-1 for v in plan["fresh"]],
        attention_pairs=mig["new_context"]**2,checkpoint_limit=mig["new_context"],
        previously_exercised_parameters=mig["new_parameters"])
    candidate.update(schema="janus.registry.proportional_growth.r3.diagnostic.v1",
        reference_r2=r["sha256"],reference_r2_plan=plan["sha256"],
        source_scope="HISTORICAL_ENGINEERING_SIZING_ONLY__FRESH_R3_COHORT_REQUIRED",
        run=os.environ.get("GITHUB_RUN_ID"),native_training=False)
    candidate["sha256"]=hashlib.sha256(json.dumps(candidate,sort_keys=True,
        separators=(",",":"),allow_nan=False).encode()).hexdigest()
    path=state/"r3-growth-diagnostic.json"
    path.write_text(json.dumps(candidate,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print("REGISTRY_R3_GROWTH_DIAGNOSTIC="+json.dumps(candidate,sort_keys=True),flush=True)


if __name__=="__main__":
    diagnostic()
