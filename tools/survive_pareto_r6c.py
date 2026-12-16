"""SURVIVE R6C bounded research kernel; no execution or admission on import.

Uses the existing R6B protection and native transactional rollback. All
callbacks must be fit/reserved-validation only. No heldout or promotion path.
"""
import copy
import math

from tools import conductor_hereditary_successor_r1 as s
from tools.native_selective_plasticity_r65g import actual_step_transaction

DIRECTIONS = ("FIXED", "ADAPTIVE")
MAX_SEARCH_EVALS = 10
RISK = .0005


def select_direction(candidates, previous):
    """Minimize actual current-row NLL, then worst relative memory drift."""
    s.need(len(previous) == 8 and all(math.isfinite(x) and x >= 0 for x in previous),
           "R6C_PREVIOUS")
    s.need(tuple(v["direction"] for v in candidates) == DIRECTIONS,
           "R6C_DIRECTIONS")
    feasible = []
    for index, candidate in enumerate(candidates):
        decision = candidate["decision"]
        trials = decision["trials"]
        s.need(1 <= len(trials) <= 5, "R6C_BUDGET")
        if not decision["accepted"]:
            s.need(not any(t["pass"] for t in trials), "R6C_REJECTED_PASS")
            continue
        last = trials[-1]
        memory, current = last["memory_nll"], last["current_nll"]
        s.need(last["pass"] is True and last.get("validation_pass") is True
               and len(memory) == 8
               and all(math.isfinite(x) and x >= 0 for x in (*memory, current)),
               "R6C_FEASIBLE")
        drift = max((y-x)/max(x, 1e-12) for x,y in zip(previous,memory,strict=True))
        feasible.append(((current, drift, index), candidate))
    return min(feasible,key=lambda v:v[0])[1] if feasible else None


def paired_search(model, before, fixed_direction, adaptive_direction, evaluate_fit,
                  evaluate_validation, initial, previous, current_before,
                  validation_initial, validation_previous, *, ceiling):
    """Two protected directions of the same actual optimizer displacement.

    Directions are callbacks mutating weights only. Each starts from the
    identical raw proposal. No optimizer or policy updates inside the search.
    The caller supplies the outer weight/AdamW/RNG transaction.
    """
    import torch
    items=dict(model.named_parameters())
    s.need(set(items)==set(before), "R6C_PARAMETER_BIND")
    raw={k:v.detach().clone() for k,v in items.items()}
    candidates=[]
    snapshots={}
    def restore(snapshot):
        with torch.no_grad():
            for k,v in items.items():v.copy_(snapshot[k])
    def validation():
        after=evaluate_validation()
        passed=s.survive_validation_gate(validation_initial,validation_previous,after,RISK)
        return passed,{"validation_nll":after,"validation_pass":passed}
    selected=None
    try:
        for name,direction in zip(DIRECTIONS,(fixed_direction,adaptive_direction),strict=True):
            restore(raw)
            diagnostic=direction()
            decision=s.survive_homeostasis_backtrack(
                model,before,evaluate_fit,initial,previous,current_before,
                ceiling=ceiling,validation=validation)
            candidates.append({"direction":name,"decision":decision,"diagnostic":diagnostic})
            if decision["accepted"]:
                snapshots[name]={k:v.detach().clone() for k,v in items.items()}
        spent=sum(len(v["decision"]["trials"]) for v in candidates)
        s.need(spent<=MAX_SEARCH_EVALS,"R6C_BUDGET")
        selected=select_direction(candidates,previous)
        restore(snapshots[selected["direction"]] if selected else before)
        return {"selected":selected["direction"] if selected else None,
                "scale":selected["decision"]["scale"] if selected else 0.,
                "candidates":candidates,"search_evaluations":spent}
    except BaseException:
        restore(before)
        raise



def protect_replay_conflicts(model, before, group_refs, gradient):
    """Fit-only replay conflict governor on the *actual* AdamW displacement.

    The existing historical training rows supply group_refs. For each layer,
    shrink a displacement when it points against a replay gradient. No held
    labels, exam scores, optimizer resets or extra trainable model are used.
    The subsequent SURVIVE projection and transactional gate remain binding.
    """
    import torch
    diagnostics = {}
    with torch.no_grad():
        for layer, items in gradient.groups(model).items():
            displacement = torch.cat([
                (v.detach().double() - before[k].double()).reshape(-1)
                for k, v in items
            ])
            norm = float(displacement.norm())
            refs = [torch.cat([ref[k].detach().double().reshape(-1)
                               for k, _ in items]) for ref in group_refs]
            s.need(bool(refs) and all(bool(torch.isfinite(ref).all()) for ref in refs)
                   and bool(torch.isfinite(displacement).all()), "R6C_REPLAY_FINITE")
            # A positive dot means that this displacement raises replay loss.
            pressure = max((max(0., float(torch.dot(displacement, ref))) /
                            (norm * float(ref.norm()) + 1e-30)
                            for ref in refs), default=0.)
            pressure = min(1., pressure)
            scale = 1. - pressure
            for k, value in items:
                value.copy_(before[k].double() +
                            scale * (value.detach().double() - before[k].double()))
            diagnostics[layer] = {"replay_pressure": pressure,
                                  "displacement_scale": scale,
                                  "reference_rows": len(refs)}
    return diagnostics


def step(model,optimizer,generator,propose,*,anchor,importance,normalized,
         layer_state,group_refs,gradient,evaluate_fit,evaluate_validation,
         initial,previous,current_before,validation_initial,validation_previous,ceiling,mode="PARETO"):
    """Run one bounded proposal; retain adaptive policy only if committed.

    Existing MAAT guarded_step must be supplied by the admitted research runner.
    This kernel cannot grant execution, exam, or checkpoint authority.
    """
    s.need(mode in ("FIXED","ADAPTIVE","PARETO"),"R6C_ARM")
    next_state=copy.deepcopy(layer_state)
    def protect(before):
        nonlocal next_state
        def fixed():
            s.survive_importance_displacement(model,before,anchor,importance)
            return s.survive_guard_displacement(model,before,group_refs,gradient)
        def adaptive():
            nonlocal next_state
            effective,next_state,pressure=s.survive_selective_weights(
                model,before,group_refs,normalized,layer_state,gradient)
            s.survive_importance_displacement(model,before,anchor,effective)
            replay = protect_replay_conflicts(model,before,group_refs,gradient)
            return {"projection":s.survive_guard_displacement(model,before,group_refs,gradient),
                    "pressure":pressure,"replay":replay}
        if mode=="PARETO":
            return paired_search(model,before,fixed,adaptive,evaluate_fit,evaluate_validation,
                                 initial,previous,current_before,validation_initial,
                                 validation_previous,ceiling=ceiling)
        def validation():
            after=evaluate_validation()
            passed=s.survive_validation_gate(validation_initial,validation_previous,after,RISK)
            return passed,{"validation_nll":after,"validation_pass":passed}
        diagnostic=(fixed if mode=="FIXED" else adaptive)()
        decision=s.survive_homeostasis_backtrack(model,before,evaluate_fit,initial,previous,
            current_before,ceiling=ceiling,validation=validation)
        return {"selected":mode if decision["accepted"] else None,"scale":decision["scale"],
                "candidates":[{"direction":mode,"diagnostic":diagnostic,"decision":decision}],
                "search_evaluations":len(decision["trials"])}
    def measure():
        memory,current=evaluate_fit()
        return {"memory":memory,"current":current,"validation":evaluate_validation()}
    def accept(row):
        return (s.survive_homeostasis_accept(previous,row["memory"],initial,current_before,row["current"])
                and s.survive_validation_gate(validation_initial,validation_previous,row["validation"],RISK))
    outcome=actual_step_transaction(model,optimizer,generator,propose,protect,measure,accept)
    chosen=outcome["protection"]["selected"]
    outcome["layer_state_next"]=copy.deepcopy(next_state if outcome["accepted"] and chosen=="ADAPTIVE" else layer_state)
    outcome["ceiling_next"]=s.survive_arcus_ceiling(ceiling,outcome["accepted"],
        outcome["protection"]["scale"] if outcome["accepted"] else 0.)
    outcome["authority"]=False
    outcome["production_promotion"]=False
    return outcome
