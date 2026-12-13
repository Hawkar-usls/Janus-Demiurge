"""JANUS Gear Score R1: fixed-suite quality, strict non-regression and best-state guard.
The score is a versioned diagnostic, not an IQ or authorization to deploy.
The adaptive corpus changes; its loss is used by the original paired gate,
never mixed into the historical scoreboard."""
from __future__ import annotations
import hashlib,json,math,os,tempfile
from pathlib import Path
from janus_model.competency_baseline import TASKS,SEED,MAX_NEW_TOKENS,suite_digest,score_response
SCHEMA="janus.gear_score.v1"
def digest(d):
    return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def contract(anchor_contract):
    c={"schema":SCHEMA,"anchor":anchor_contract,"competency_suite_sha256":suite_digest(),"sampling":{"seed":SEED,"max_new_tokens":MAX_NEW_TOKENS,"temperature":.65,"top_k":20},"formula":"10000*(0.7/(1+anchor_nll)+0.3*exact_fraction)","weights":{"language":7000,"competency":3000},"protected_items":True,"strict_anchor_nonregression":True}
    return {**c,"sha256":digest(c)}
def evaluate(anchor_nll,items,contract_sha):
    if type(anchor_nll) not in (float,int) or not math.isfinite(anchor_nll) or anchor_nll<0:raise ValueError("INVALID_ANCHOR")
    if not isinstance(items,dict) or set(items)!={r[0] for r in TASKS} or any(type(v)is not bool for v in items.values()):raise ValueError("INVALID_COMPETENCY_ITEMS")
    if not isinstance(contract_sha,str) or len(contract_sha)!=64 or any(x not in "0123456789abcdef" for x in contract_sha):raise ValueError("INVALID_CONTRACT")
    exact=sum(items.values());score=7000/(1+anchor_nll)+3000*exact/len(items)
    return {"schema":SCHEMA,"contract_sha256":contract_sha,"anchor_nll":float(anchor_nll),"competency_items":items,"competency_exact":exact,"competency_total":len(items),"score":score}
def verify_record(r):
    if not isinstance(r,dict) or r!=evaluate(r["anchor_nll"],r["competency_items"],r["contract_sha256"]):raise ValueError("INVALID_SCORE_RECORD")
def decide(parent,candidate,original_gate):
    if type(original_gate)is not bool:raise ValueError("INVALID_ORIGINAL_GATE")
    verify_record(candidate)
    if parent is None:return {"allow":original_gate,"reason":"BOOTSTRAP_ORIGINAL_GATE","lost_items":[],"score_delta":None}
    verify_record(parent)
    if parent["contract_sha256"]!=candidate["contract_sha256"]:return {"allow":False,"reason":"GEAR_CONTRACT_MISMATCH_HOLD","lost_items":[],"score_delta":None}
    lost=[k for k,v in parent["competency_items"].items() if v and not candidate["competency_items"][k]]
    delta=candidate["score"]-parent["score"]
    reason=("GEAR_SCORE_REGRESSION" if delta<0 else "GEAR_PROTECTED_SKILL_LOSS" if lost else "GEAR_ANCHOR_REGRESSION" if candidate["anchor_nll"]>parent["anchor_nll"] else "ORIGINAL_PROMOTION_GATE_REJECTED" if not original_gate else "GEAR_NONREGRESSION_PASS")
    return {"allow":reason=="GEAR_NONREGRESSION_PASS","reason":reason,"lost_items":lost,"score_delta":delta}
def measure(model,anchor_nll,contract_sha):
    import torch
    from janus_model.model import ByteTokenizer
    model.eval();items={}
    # Preserve caller RNG; identical original public competency protocol.
    with torch.random.fork_rng(devices=[]),torch.no_grad():
        for i,(ident,question,expected) in enumerate(TASKS):
            prompt=f"Q: {question}\nJANUS:"
            ids=ByteTokenizer.encode(prompt,bos=True)
            if len(ids)>model.config.context_length:raise ValueError("CONTEXT_HOLD")
            torch.manual_seed(SEED+i)
            out=model.generate(torch.tensor([ids]),max_new_tokens=MAX_NEW_TOKENS,temperature=.65,top_k=20)
            items[ident]=score_response(question,expected,ByteTokenizer.decode(out[0].tolist()))["exact_match"]
    return evaluate(anchor_nll,items,contract_sha)
def rollback_shadow(active,best,expected_active_sha,best_sha):
    """Restore exact prior verified bytes atomically in disposable test workspace.
    Caller must own/serialize access; no cross-host CAS or main deployment here."""
    from janus_model.checkpoint_admission import preflight,sha256_file,is_canonical_promoted
    active=Path(active);best=Path(best)
    if is_canonical_promoted(active) or active.resolve()==best.resolve():raise ValueError("SHADOW_ONLY")
    if preflight(active,expected_sha256=expected_active_sha)!=expected_active_sha or preflight(best,expected_sha256=best_sha)!=best_sha:raise ValueError("IDENTITY_HOLD")
    fd,tmp=tempfile.mkstemp(dir=active.parent,prefix=".gear-restore-");os.close(fd);tmp=Path(tmp)
    try:
        tmp.write_bytes(best.read_bytes());preflight(tmp,expected_sha256=best_sha)
        if sha256_file(active)!=expected_active_sha:raise ValueError("STALE_ACTIVE")
        os.replace(tmp,active)
        if sha256_file(active)!=best_sha:raise ValueError("ROLLBACK_VERIFY_FAIL")
    finally:
        if tmp.exists():tmp.unlink()
    return {"restored_sha256":best_sha,"rejected_sha256":expected_active_sha,"verified":True,"production_changed":False}
