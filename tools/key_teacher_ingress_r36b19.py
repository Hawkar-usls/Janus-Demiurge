"""Fail-closed per-question teacher ingress. No provider call, no training.
Real historical prompts are a development format regression set only.
Never treats structural admission as semantic equivalence.
"""
import collections, hashlib, json, re, sys
from pathlib import Path
from tools.key_credit_metabolism_r36b18 import PROMPTS, canonical, sha
from tools.beacon_external_receiver import check,seal
MAX_BYTES=8192
def unique(pairs):
    out={}
    for k,v in pairs:
        if k in out:raise ValueError("DUPLICATE_KEY")
        out[k]=v
    return out
def ingress(raw,expected_answers=None):
    out={"raw_sha256":sha(raw),"raw_bytes":len(raw),"envelope":"HOLD","accepted":{},"rejected":{},"semantic_review_required":True,"training_authority":False}
    def finish(reason):
        out["reason"]=reason;return out
    if len(raw)>MAX_BYTES:return finish("RESPONSE_SIZE")
    try:text=raw.decode("utf-8")
    except UnicodeError:return finish("UTF8")
    text=text.strip()
    fence=re.fullmatch(r"\x60{3}(?:json)?\s*(.*?)\s*\x60{3}",text,re.S|re.I)
    if fence:text=fence.group(1);out["envelope"]="FENCED"
    else:out["envelope"]="STRICT"
    try:d=json.loads(text,object_pairs_hook=unique)
    except (ValueError,RecursionError) as e:
        return finish("DUPLICATE_KEY" if str(e)=="DUPLICATE_KEY" else "JSON_PARSE")
    if type(d) is not dict or set(d)-set(PROMPTS):return finish("UNKNOWN_FIELDS_OR_SCHEMA")
    for k,original in PROMPTS.items():
        v=d.get(k);reason=None
        if v is None:reason="MISSING"
        elif type(v) is not str or not 10<=len(v)<=80:reason="QUESTION_TYPE_OR_SIZE"
        elif not re.fullmatch(r"[A-Za-z0-9 ,.'()?/-]+\?",v):reason="QUESTION_CHARACTERS"
        elif v.strip().casefold()==original.strip().casefold():reason="UNCHANGED"
        elif collections.Counter(re.findall(r"\d+",v))!=collections.Counter(re.findall(r"\d+",original)):reason="NUMERIC_IDENTITY"
        elif any(re.search(r"\b"+term+r"\b",original,re.I) and not re.search(r"\b"+term+r"\b",v,re.I) for term in ("ROWAN","BBC1","COUSTEAU","ARGO")):reason="MISSING_ENTITY"
        elif expected_answers and k in expected_answers:
            answer=expected_answers[k]
            if re.search(r"(?<!\w)"+re.escape(answer)+r"(?!\w)",v,re.I) and not re.search(r"(?<!\w)"+re.escape(answer)+r"(?!\w)",original,re.I):reason="POSSIBLE_ANSWER_LEAK"
        if reason:out["rejected"][k]=reason
        else:out["accepted"][k]=v
    return finish("STRUCTURE_REVIEW_REQUIRED" if out["accepted"] else "NO_ADMISSIBLE_QUESTIONS")
def main():
    root=Path("teacher-ingress");root.mkdir()
    prior=json.loads(Path("prior/receipt.json").read_bytes());r=check(prior)
    assert prior["sha256"]=="ceb0c1db55c4901d7ca2cd160c5a2fb7dfe2d50ddb74174dc0db256d0530268c"
    assert r["teacher"]["questions"] is None and r["teacher"]["session_total_nano_aiu"]==2997000000
    manifest=Path("prior/manifest.sha256")
    assert manifest.is_file()
    rows=json.loads(Path("tests/fixtures/semantic-assimilation-r36b14.json").read_bytes())
    real={x["id"].removesuffix("-paraphrase"):x["query"] for x in rows if x["kind"]=="paraphrase"}
    answers={x["id"].removesuffix("-replay"):x["answer"] for x in rows if x["kind"]=="replay"}
    assert set(real)==set(answers)==set(PROMPTS)
    plain=ingress(canonical(real),answers)
    wrapped=ingress(b"\x60\x60\x60json\n"+canonical(real)+b"\n\x60\x60\x60",answers)
    assert plain["accepted"]==wrapped["accepted"] and plain["rejected"]==wrapped["rejected"]
    assert len(plain["accepted"])>0 and len(plain["accepted"])+len(plain["rejected"])==12
    replay=ingress(canonical(PROMPTS),answers)
    assert len(replay["accepted"])==0 and set(replay["rejected"].values())=={"UNCHANGED"}
    # Numeric order was a known brittle condition, not an established cause of prior failure.
    # Test reordering on an existing source question, never invent a factual answer.
    moved={"r1":"At quantile 5, which ROWAN BBC1 mutation was recorded?"}
    assert ingress(canonical(moved),answers)["accepted"]==moved
    report=seal({"schema":"janus.key.teacher_ingress.r36b19","prior_run":"48616191253","prior_receipt":prior["sha256"],"prior_response_recoverable":False,"observed_meter_credits":"2.997","billing_observed_account_delta_credits":"2.99700","billing_delta_matches_meter":True,"extra_paid_observed_usd":"0","development_structure_accepted":len(plain["accepted"]),"development_reasons":plain["rejected"],"format_controls":{"strict_fenced_parity":True,"unchanged_rejection":12,"numeric_reorder":True},"real_existing_questions":12,"synthetic_facts":0,"teacher_invocations":0,"teacher_training_examples":0,"prior_rejection_cause":"UNKNOWN_RAW_RESPONSE_NOT_RETAINED","semantic_equivalence_verified":False,"ipc":None,"production_authority":False,"status":"INGRESS_SHADOW_PASS_PENDING_NEW_TEACHER_PACKET"})
    (root/"report.json").write_bytes(canonical(report)+b"\n")
    print(json.dumps(report,sort_keys=True))
if __name__=="__main__":main()
