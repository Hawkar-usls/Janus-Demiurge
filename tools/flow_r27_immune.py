"""FLOW R2.7A: pinned ANARCHY R1.8/R1.9 shadow compatibility.
CI risk only requests observation. Synthetic semantic consensus only restricts advice.
No live authority, provider calls, or learned parameters.
"""
from fractions import Fraction
from anarchy_r18_adaptation import consensus
from anarchy_r19_predictive import validate_checkpoint, history
from tools.flow_r26_anarchy import sense, curiosity, Snapshot
from tools.flow_r2_flight import NAMES
from tools.flow_i0_wave import digest

ANARCHY_HEAD = "3e60e3dd9d5f8cf56ada50cc5e7f0904b1cb5405"

def ci_advice(checkpoint):
    if checkpoint is None:
        return dict(scope="CI_METADATA_ONLY", forecasts=[], health="UNKNOWN",
                    authority=False, checkpoint=None)
    root = validate_checkpoint(checkpoint)
    if (checkpoint.get("target_scope") != "CI_METADATA_ONLY"
        or checkpoint.get("budget_authority") != "NONE"
        or checkpoint.get("paid_model_calls") != 0
        or checkpoint.get("external_effects") != 0):
        raise ValueError("checkpoint scope")
    # Derive observation priorities from validated reports, not editable profiles.
    h = history(checkpoint["reports"])
    rows = []
    for f in checkpoint["pending"]:
        p, b = Fraction(f["p"]), Fraction(f["baseline"])
        vals = h[f["organ"]].values()
        observed_negative = any(v == {1} for v in vals)
        conflict = any(len(v) > 1 for v in vals)
        rows.append(dict(organ=f["organ"], p=str(p), baseline=str(b),
                         action="REQUEST_OBSERVATION" if conflict or observed_negative or p > b else "OBSERVE",
                         health="UNKNOWN", authority=False))
    return dict(scope="CI_METADATA_ONLY", forecasts=rows, health="UNKNOWN",
                authority=False, checkpoint=root)

def step(previous, epoch, witnesses, trust, verify, now, obs, hist, total, spent,
         horizon, probes, *, checkpoint=None, price=Fraction(1,2),
         immune=True, cancelled=False):
    if set(witnesses) != set(NAMES) or type(immune) is not bool:
        raise ValueError("inventory/control")
    if type(epoch) is not int or epoch < 0:
        raise ValueError("epoch")
    ci = ci_advice(checkpoint)
    events, reports = {}, {}
    for p in NAMES:
        # R1.8 accepts only SYNTHETIC_ONLY and requires distinct source groups.
        r = consensus(witnesses[p], trust, verify, p, str(epoch), now)
        reports[p] = r
        state = r["state"]
        accepted = state != "UNKNOWN" and not r["conflict"]
        events[p] = dict(state=state, verified=accepted,
                         receipt=digest(["r27-semantic", p, str(epoch), r["accepted"]]))
    next_state, anarchy, restricted = sense(previous, epoch, events)
    decision, policy = curiosity(epoch, obs, hist, total, spent, horizon, probes,
                                  price=price, restricted=restricted if immune else (),
                                  cancelled=cancelled)
    return next_state, decision, dict(policy=policy, ci=ci, semantic=reports,
        anarchy=anarchy, restricted=restricted, immune_enabled=immune,
        authority=False, native_admission=False, gs_delta=0, paid_calls=0,
        anarchy_head=ANARCHY_HEAD, evidence_class="SYNTHETIC_ONLY", home="HOLD")
