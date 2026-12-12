"""R6.5: receipt-bound feedback from native knowledge-dose research.
Advisory only. Never training evidence for a different checkpoint, a promotion
decision, or a claim that an organ ran. Missing evidence stays HOLD.
"""
import hashlib,json,math,statistics
from pathlib import Path

ROOT=Path("janus_model/state/counterfactual-r311i/candidates/48990852779/1/r64b-dose")
EXPECTED_RUN="49008205323"
EXPECTED_RESULT="0a03ead22947857b0c7a7f3692199f7363f388417568d6e4aad14f66f0ccf3e5"
ARMS=("RANDOM_50","DOC_50","DOC_25","MEMORY_ONLY")
QUERY='(all:"continual learning" OR all:"knowledge acquisition") AND (all:"replay" OR all:"gradient interference")'
def digest(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def sealed(v):
    return {**v,"sha256":digest(v)}
def read(path):
    if not path.is_file() or path.is_symlink() or path.stat().st_size>2_000_000:
        raise ValueError("R65_FILE_BOUND")
    v=json.loads(path.read_bytes())
    if v.get("sha256")!=digest({k:x for k,x in v.items() if k!="sha256"}):
        raise ValueError("R65_SEAL")
    return v
def need(ok,reason):
    if not ok:raise ValueError(reason)
def observe(active_parent=None,root=ROOT):
    try:
        plan=read(root/"plan.json");r=read(root/"result.json")
        need(r["schema"]=="janus.causal.gradient.result.r64b.v1" and r["sha256"]==EXPECTED_RESULT and r["run"]==plan["run"]==EXPECTED_RUN and r["plan_sha256"]==plan["sha256"],"R65_SOURCE")
        need(r["authority"] is False and r["production_promotion"] is False and r["gs_delta"]==0,"R65_AUTHORITY")
        rows=r["acquisition"]["records"];arms=r["arms"]
        keys={(x["cohort"],x["seed"],x["arm"]) for x in rows}
        need(len(rows)==len(arms)==len(keys)==16 and keys=={(c,s,a) for c in ("A","B") for s in plan["seeds"] for a in ARMS},"R65_CONTEXTS")
        by={(x["cohort"],x["seed"],x["arm"]):x for x in arms}
        need(set(by)==keys and sum(x["gradient_updates"] for x in arms)==r["gradient_updates"]==128,"R65_UPDATES")
        threshold=plan["acquisition_min_relative_gain"];need(threshold==.0005,"R65_THRESHOLD")
        for x in rows:
            key=x["cohort"],x["seed"],x["arm"];arm=by[key];control=by[(key[0],key[1],"MEMORY_ONLY")]
            own="new_"+key[0].lower();other="new_b" if own=="new_a" else "new_a"
            base=arm["baseline"];loss=arm["losses"]
            need(base==control["baseline"] and x["receipt_sha256"]==arm["sha256"] and arm["authority"] is False and arm["production_promotion"] is False,"R65_ARM")
            gain=(base[own]-loss[own])/base[own];excess=(control["losses"][own]-loss[own])/base[own];other_gain=(base[other]-loss[other])/base[other]
            need(all(math.isfinite(v) for v in (gain,excess,other_gain)) and all(abs(a-b)<1e-12 for a,b in zip((gain,excess,other_gain),(x["own_gain"],x["own_gain_over_memory_only"],x["other_gain"]))),"R65_METRICS")
            safe=bool(arm["gate"]["promote"] and arm["additional_improved"] and other_gain>=-threshold)
            need(x["protected_gate"] is safe and x["acquisition_pass"] is bool(safe and gain>=threshold and excess>=threshold),"R65_GATE")
        summary={a:{"mean_own_gain":statistics.mean(x["own_gain"] for x in rows if x["arm"]==a),"mean_excess_over_memory":statistics.mean(x["own_gain_over_memory_only"] for x in rows if x["arm"]==a),"protected_pass":sum(x["protected_gate"] for x in rows if x["arm"]==a),"acquisition_pass":sum(x["acquisition_pass"] for x in rows if x["arm"]==a)} for a in ARMS}
        need(not r["acquisition"]["eligible_acquisition_across_contexts"] and not any(x["acquisition_pass"] for x in rows),"R65_NEGATIVE_REQUIRED")
        return sealed({"schema":"janus.epistemic.feedback.r65.v1","status":"VERIFIED_HISTORICAL_NEGATIVE","source_run":r["run"],"source_sha256":r["sha256"],"plan_sha256":plan["sha256"],"research_parent":plan["candidate"],"production_parent_at_research":plan["production_parent"],"active_parent":active_parent,"relation":"SAME_RESEARCH_PARENT" if active_parent==plan["candidate"] else "HISTORICAL_RESEARCH_ONLY","gradient_updates":r["gradient_updates"],"protected_pass":sum(x["protected_gate"] for x in rows),"acquisition_pass":0,"arms":summary,"unresolved_question":"Which task-relevant, prospectively unseen evidence and training dose improve acquisition without protected regression?","research_query":QUERY,"query_origin":"DETERMINISTIC_DIAGNOSTIC_RULE_NOT_AKINATOR_SELECTION","forecast":None,"authority":False,"production_promotion":False,"training_eligible":False,"gs_delta":0})
    except (ValueError,KeyError,TypeError,OSError,ArithmeticError) as exc:
        return sealed({"schema":"janus.epistemic.feedback.r65.v1","status":"HOLD_UNVERIFIED","error":type(exc).__name__,"reason":str(exc)[:120],"authority":False,"production_promotion":False,"training_eligible":False,"gs_delta":0})
def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("--out",required=True);a=ap.parse_args()
    state=Path("janus_model/state/JANUS_MODEL_STATE.json")
    parent=json.loads(state.read_bytes()).get("checkpoint_sha256") if state.is_file() else None
    v=observe(parent);out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(v,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print("R65_FEEDBACK",json.dumps(v,sort_keys=True),flush=True)
if __name__=="__main__":main()
