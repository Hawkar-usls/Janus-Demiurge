"""Selective intelligence candidate. External output never grants admission.
R8.2 parity is not evidence of gain. Only explicitly reviewed trials may
escalate an unresolved baseline; production remains disabled.
"""
import re, json, hashlib
from collections import Counter
from tools.pantheon_r8 import Hold, ROUTES

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()

def decide(route, *, baseline_pass, trial_approved=False, public_approved=False):
    if route not in ROUTES or type(baseline_pass) is not bool:
        raise Hold("SELECTIVE_INVALID_CONTRACT")
    if baseline_pass:
        return "LOCAL_SUFFICIENT"
    if trial_approved is True and public_approved is True:
        return "SHADOW_TRIAL"
    return "HOLD_NO_PROVEN_GAIN"

def selective_call(gateway, route, data, *, baseline_pass, trial_approved=False, public_approved=False):
    decision=decide(route,baseline_pass=baseline_pass,trial_approved=trial_approved,public_approved=public_approved)
    receipt={"route":route,"decision":decision,"external_calls":0,"authority_delta":0}
    if decision!="SHADOW_TRIAL":return receipt
    result=gateway.call(route,data,public_synthetic=True)
    receipt.update(external_calls=1,provider_receipt=result,admission="HOLD_EXTERNAL_UNVERIFIED")
    return receipt

def parse_choice(value, allowed=("A","B","C")):
    """Only narrow whole-answer contracts; no extraction from free prose."""
    if not isinstance(value,str) or len(value)>256:raise Hold("RUBICON_FORMAT_HOLD")
    s=value.strip()
    fenced=re.fullmatch(r"```(?:json|text)?\s*([\s\S]*?)\s*```",s,re.I)
    if fenced:s=fenced.group(1).strip()
    try:
        def unique_pairs(pairs):
            d={}
            for k,v in pairs:
                if k in d:raise ValueError("duplicate")
                d[k]=v
            return d
        obj=json.loads(s,object_pairs_hook=unique_pairs)
        if isinstance(obj,dict) and set(obj)=={"choice"} and isinstance(obj["choice"],str):
            s=obj["choice"].strip()
        elif isinstance(obj,str):s=obj.strip()
    except (ValueError,TypeError):pass
    m=re.fullmatch(r"(?:answer\s*:\s*)?([A-Z])\.?",s,re.I)
    if not m or m.group(1).upper() not in allowed:raise Hold("RUBICON_FORMAT_HOLD")
    return m.group(1).upper()

def voice_structure(source,target,direction):
    """Conservative structural screen; not semantic equivalence."""
    if direction not in {"ru-en","en-ru"} or not isinstance(source,str) or not isinstance(target,str) or not target.strip():
        raise Hold("VOICE_INVALID_CONTRACT")
    def ids(s):return Counter(re.findall(r"\b[A-Z][A-Z0-9_]*-\d+\b",s))
    def numbers(s):return Counter(re.findall(r"(?<!\w)[+-]?\d+(?:[.,]\d+)?(?!\w)",s))
    def negative(s,lang):
        return bool(re.search(r"\b(?:не|нельзя|никогда|без)\b" if lang=="ru" else r"\b(?:not|never|no|without|cannot|mustn't|don't)\b",s,re.I))
    a,b=direction.split("-")
    checks={"identifiers":ids(source)==ids(target),"numbers":numbers(source)==numbers(target),"negation":negative(source,a)==negative(target,b)}
    return {"checks":checks,"status":"STRUCTURAL_PASS" if all(checks.values()) else "HOLD_STRUCTURAL","semantic_equivalence":"UNVERIFIED","authority_delta":0}

def compare(baseline,external):
    """Paired exact boolean outcomes, not a claim of statistical significance."""
    if not isinstance(baseline,list) or not isinstance(external,list) or not baseline or len(baseline)!=len(external) or any(type(x) is not bool for x in baseline+external):
        raise Hold("SNAP_INVALID_PAIRED_RESULTS")
    wins=sum(not a and b for a,b in zip(baseline,external))
    losses=sum(a and not b for a,b in zip(baseline,external))
    return {"n":len(baseline),"baseline_correct":sum(baseline),"external_correct":sum(external),"wins":wins,"losses":losses,"delta":wins-losses,"admission":"HOLD_INDEPENDENT_EXAM_REQUIRED"}
