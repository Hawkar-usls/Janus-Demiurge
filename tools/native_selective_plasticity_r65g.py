"""R65G heritage preparation, research-only. No production admission.

P01C actual AdamW displacement, SURVIVE transactional protection, and the
existing R60 Replay baseline. This module does not start training on import.
The agent diagnostic gate is necessary, not independent native evidence.
"""
import copy
import math
import random
import subprocess
from pathlib import Path

from tools import conductor_closed_learning as lane

STATE = lane.STATE
G2 = STATE / "HEREDITARY_CIVILIZATION_G2_R1" / "result.json"
ARMS = ("REPLAY", "P01C_STATIC", "SURVIVE_SELECTIVE")
RISK = .0005


def need(ok, code):
    if not ok:
        raise ValueError(code)


def agent_gate(adaptive, control, source_g2):
    """Verify matched historical agent receipts; never grants weight authority."""
    for row in (adaptive, control):
        lane.verify(row)
        need(row["source_g2"] == source_g2 and row["authority"] is False
             and row["production_promotion"] is False and row["independent_exam"] is False
             and row["proposed_optimizer_steps"] == 12
             and row["protected_corpus_matches_original"] is True,
             "R65G_AGENT_RECEIPT")
    need(control["source_r6b"] == adaptive["sha256"] and control["matched_control"] is True
         and all(adaptive[k] == control[k] for k in
                 ("validation_sha256", "optimization_fit_sha256", "protected_corpus_sha256"))
         and set(adaptive["agents"]) == set(control["agents"]) == set(control["matched_comparison"])
         and len(adaptive["agents"]) == 2, "R65G_MATCHED_AGENT_BIND")
    rows = {}
    for name, a in adaptive["agents"].items():
        b = control["agents"][name]
        comparison = control["matched_comparison"][name]
        x, y = a["current_held"]["mean"], b["current_held"]["mean"]
        need(all(math.isfinite(z) and z > 0 for z in (x, y))
             and comparison["adaptive_held_nll"] == x and comparison["fixed_held_nll"] == y,
             "R65G_MATCHED_AGENT_LOSS")
        rows[name] = {"adaptive_nll": x, "fixed_nll": y,
                      "relative_gain": (y-x)/y,
                      "retention": a["retention"]["passed"] is True,
                      "dual_pass": a["local_dual_pass"] is True,
                      "accepted_updates": a["gradient_updates"]}
    eligible = all(v["retention"] and v["dual_pass"] and v["accepted_updates"] > 0
                   and v["relative_gain"] > 0 for v in rows.values())
    return {"status": "AGENT_DIAGNOSTIC_PASS__NATIVE_RESEARCH_PLAN_REQUIRED" if eligible
            else "HOLD_AGENT_MATCHED_EVIDENCE", "agents": rows,
            "adaptive": adaptive["sha256"], "control": control["sha256"],
            "production_promotion": False, "independent_exam": False, "authority": False}


def preflight():
    try:
        g2 = lane.published(G2)
        lane.verify(g2)
        digest = g2["sha256"]
        need(len(digest) == 64 and all(x in "0123456789abcdef" for x in digest), "R65G_G2_ID")
        paths = [STATE / k / digest / "result.json" for k in
                 ("SURVIVE_SELECTIVE_META_R6B", "SURVIVE_FIXED_META_CONTROL_R6B")]
        if not all(p.is_file() for p in paths):
            return {"status": "HOLD_AGENT_RECEIPTS_NOT_PUBLISHED", "authority": False}
        return agent_gate(*(lane.published(p) for p in paths), digest)
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
        return {"status": "HOLD_AGENT_RECEIPT_INVALID_OR_MISSING", "error": type(exc).__name__,
                "authority": False}


def static_names(model):
    """Original P01C mask, only for the native architecture with two blocks."""
    names = {k for k, _ in model.named_parameters()}
    need(model.config.n_layers == 2 and any(k.startswith("blocks.layers.1.") for k in names),
         "R65G_P01C_ARCHITECTURE")
    return {k for k in names if k.startswith(("blocks.layers.1.", "norm."))}


def actual_step_transaction(model, optimizer, generator, propose, protect, measure, accept):
    """Isolated candidate transaction. All evaluation callbacks must use fit only.
    propose uses the existing MAAT guarded_step; protect may correct displacement.
    Rejection (including an exception) restores parameters, optimizer and RNG.
    No heldout labels or promotion path are provided here.
    """
    import torch
    weights = copy.deepcopy(model.state_dict())
    before = {k: v.detach().clone() for k,v in model.named_parameters()}
    moments = copy.deepcopy(optimizer.state_dict())
    cpu_rng, py_rng = torch.get_rng_state().clone(), random.getstate()
    sampler_rng = generator.get_state().clone()
    modes = [(m, m.training) for m in model.modules()]
    grads = {k: None if v.grad is None else v.grad.detach().clone() for k,v in model.named_parameters()}
    committed = False
    try:
        propose()
        diagnostic = protect(before)
        need(all(bool(torch.isfinite(v).all()) for v in model.parameters()), "R65G_FINITE")
        measured = measure()
        committed = bool(accept(measured)) and any(not torch.equal(v,before[k]) for k,v in model.named_parameters())
        return {"accepted": committed, "protection": diagnostic, "fit": measured}
    finally:
        if not committed:
            model.load_state_dict(weights, strict=True)
            optimizer.load_state_dict(moments)
            torch.set_rng_state(cpu_rng)
            random.setstate(py_rng)
            generator.set_state(sampler_rng)
            for k,v in model.named_parameters():
                v.grad = grads[k]
        for m, mode in modes:
            m.training = mode


def p01c_displacement(model, before, retention, trainable):
    """Historical first-order projection after AdamW, with rounded residual check.
    Frozen mask requires optimizer to exclude frozen parameters before propose.
    """
    import torch
    items = dict(model.named_parameters())
    need(set(items) == set(before) and trainable <= set(items) and bool(trainable)
         and set(retention) == trainable, "R65G_P01C_BIND")
    with torch.no_grad():
        need(all(torch.equal(items[k],before[k]) for k in items if k not in trainable),
             "R65G_FROZEN_DRIFT")
        keys = sorted(trainable)
        d = {k: items[k].double()-before[k].double() for k in keys}
        r = {k: retention[k].double() for k in keys}
        need(all(d[k].shape == r[k].shape and bool(torch.isfinite(r[k]).all()) for k in keys),
             "R65G_REFERENCE")
        dot = sum(float((d[k]*r[k]).sum()) for k in keys)
        norm = sum(float(r[k].square().sum()) for k in keys)
        need(math.isfinite(dot) and math.isfinite(norm), "R65G_GEOMETRY")
        if dot > 0 and norm > 1e-20:
            for k in keys:
                items[k].copy_(before[k].double()+d[k]-(dot/norm)*r[k])
        residual = sum(float(((items[k].double()-before[k].double())*r[k]).sum()) for k in keys)
        # Rounding can undo projection. Fail closed; caller restores transaction.
        need(math.isfinite(residual) and residual <= 1e-6*max(abs(dot),1e-12)+1e-12,
             "R65G_ROUNDED_RESIDUAL")
        return {"dot_before": dot, "dot_after": residual, "corrected": dot > 0 and norm > 1e-20,
                "frozen_exact": True}


if __name__ == "__main__":
    import json
    print("R65G_PREFLIGHT", json.dumps(preflight(), sort_keys=True, allow_nan=False), flush=True)
