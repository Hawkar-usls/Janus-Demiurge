"""Context metabolism: privacy-preserving runtime pressure and bounded admission planning."""
import argparse
import hashlib
import json
import math
from pathlib import Path

SCHEMA="janus.context_metabolism.observation.v1"

def seal(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def observe(original, retained, packed, generated, window, checkpoint, source):
    if any(type(x) is not int or x<0 for x in (original,retained,packed,generated,window)) or not (0<=retained<=original and retained<=packed<=window and window>=32):
        raise ValueError("CONTEXT_OBSERVATION_INVALID")
    if source not in ("NATIVE_RUNTIME","CONTROLLED_NATIVE_PROBE"):
        raise ValueError("CONTEXT_SOURCE_INVALID")
    if len(checkpoint)!=64 or any(c not in "0123456789abcdef" for c in checkpoint):
        raise ValueError("CHECKPOINT_ID_INVALID")
    r={"schema":SCHEMA,"source":source,"checkpoint_sha256":checkpoint,"window":window,
       "original_user_bytes":original,"retained_user_bytes":retained,"packed_tokens":packed,
       "generated_tokens":generated,"prompt_bytes_lost":original-retained,
       "rolling_prompt_tokens_evicted":min(packed,max(0,packed+generated-window)),
       "raw_prompt_stored":False}
    return {**r,"sha256":seal(r)}

def pressure(rows,checkpoint,window):
    if not isinstance(rows,list) or not rows or len(rows)>1024:
        raise ValueError("OBSERVATIONS_REQUIRED")
    verified=[]
    for r in rows:
        raw={k:v for k,v in r.items() if k!="sha256"}
        if r.get("sha256")!=seal(raw) or r.get("schema")!=SCHEMA or r.get("checkpoint_sha256")!=checkpoint or r.get("window")!=window:
            raise ValueError("OBSERVATION_BINDING_HOLD")
        expected=observe(r["original_user_bytes"],r["retained_user_bytes"],r["packed_tokens"],r["generated_tokens"],window,checkpoint,r["source"])
        if expected!=r:
            raise ValueError("OBSERVATION_RECOMPUTE_HOLD")
        verified.append(r)
    # Controlled probe is an experiment, not a representative production workload.
    sources={r["source"] for r in verified}
    if len(sources)!=1:
        raise ValueError("MIXED_OBSERVATION_SOURCE")
    n=len(verified)
    return {"source":sources.pop(),"observations":n,
            "truncation_rate":sum(r["prompt_bytes_lost"]>0 for r in verified)/n,
            "rolling_eviction_rate":sum(r["rolling_prompt_tokens_evicted"]>0 for r in verified)/n,
            "pressure":sum(r["prompt_bytes_lost"]>0 or r["rolling_prompt_tokens_evicted"]>0 for r in verified)/n,
            "input_sha256":seal(rows)}

def admission_plan(parent, candidate, receipt, expected_parent, expected_candidate, quota_verified=False, independent_exam=False, durable_lineage=False):
    # This is deliberately a planning gate, not an actuator or attestation verifier.
    blockers=[]
    if parent!=expected_parent or receipt.get("parent_sha256")!=parent: blockers.append("STALE_PARENT")
    if candidate!=expected_candidate or receipt.get("candidate_sha256")!=candidate: blockers.append("CANDIDATE_MISMATCH")
    if receipt.get("status")!="ELIGIBLE_FOR_SEPARATE_ADMISSION_REVIEW": blockers.append("QUALITY_HOLD")
    if not quota_verified: blockers.append("ROWAN_QUOTA_UNVERIFIED")
    if not independent_exam: blockers.append("INDEPENDENT_EXAM_MISSING")
    if not durable_lineage: blockers.append("NIMB_LINEAGE_MISSING")
    return {"status":"HOLD" if blockers else "REVIEW_CAS_PLAN_ONLY","blockers":blockers,"write_authority":False}

def controlled_probe(out):
    import torch
    from janus_model.checkpoint_admission import PROMOTED,sha256_file
    from janus_model.train_registry import load_checkpoint
    from janus_model.model import ByteTokenizer
    from janus_model.cli import _augment_prompt
    torch.set_num_threads(2)
    torch.manual_seed(733)
    sha=sha256_file(PROMOTED)
    model,_=load_checkpoint(PROMOTED,expected_sha256=sha)
    w=model.config.context_length
    prompts=[
        "What is two plus two?",
        "Summarize the evidence, distinguish observation from interpretation, and identify a missing independent measurement.",
        "Сопоставь предыдущие результаты с новым наблюдением и укажи, какие выводы подтверждены, а какие требуют независимого эксперимента.",
        "A source records an observation. A second source disputes its interpretation. Compare the evidence in both accounts without treating either account as independently verified truth.",
        "Given the original hypothesis, the negative control, the repeated observation, and the reported uncertainty, identify what is known and propose a falsifiable next step.",
        "Янус, объясни разницу между сохранением знаний, проверкой гипотез, прогнозированием и фактическим подтверждением результата. Не смешивай эти понятия."
    ]
    rows=[]
    for p in prompts:
        packed=_augment_prompt(p,None,w)
        ids=ByteTokenizer.encode(packed,bos=True)
        output=model.generate(torch.tensor([ids]),max_new_tokens=8,temperature=.65,top_k=20)
        rows.append(observe(len(p.encode()),len(packed.encode()),len(ids),output.shape[1]-len(ids),w,sha,"CONTROLLED_NATIVE_PROBE"))
    report=pressure(rows,sha,w)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(rows,indent=2)+"\n")
    print(json.dumps(report,sort_keys=True))

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--probe-out",type=Path,required=True)
    controlled_probe(ap.parse_args().probe_out)
