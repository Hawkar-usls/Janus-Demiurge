"""FLANDERS HOUSE R1: common external benchmark, independent from internal Gear Score.
Pinned ARC-Easy dataset and SmolLM2 reference; bounded shared 0-shot subset.
Not the official full lm-evaluation-harness score. No training on exam rows."""
from __future__ import annotations
import hashlib,json,math,os,random,sys,time
from pathlib import Path
import torch
from torch.nn import functional as F
from janus_model.model import ByteTokenizer
from janus_model.train_registry import load_checkpoint
from janus_model.checkpoint_admission import PROMOTED,preflight
from chronos_native_r20 import Predictor
from nimb_r2 import Journal
DATA="allenai/ai2_arc"
DATA_REV="210d026faf9955653af8916fad021475a3f00453"
REF="HuggingFaceTB/SmolLM2-135M"
REF_REV="93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
N=64
def sha(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def filehash(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def choose(s):
    return max(range(len(s)),key=lambda i:s[i])
def score_rows(rows):
    return {"accuracy":sum(r["pred"]==r["gold"] for r in rows)/len(rows),"accuracy_norm":sum(r["pred_norm"]==r["gold"] for r in rows)/len(rows),"correct":sum(r["pred"]==r["gold"] for r in rows),"correct_norm":sum(r["pred_norm"]==r["gold"] for r in rows),"n":len(rows)}
def native_ll(m,ctx,answer):
    c=ByteTokenizer.encode(ctx,bos=True);a=ByteTokenizer.encode(answer)
    # Fixed context budget; retain full answer, truncate earliest prompt bytes.
    if len(a)>m.config.context_length:raise ValueError("answer exceeds native context")
    seq=(c+a)[-(m.config.context_length+1):];x=torch.tensor([seq[:-1]]);y=torch.tensor(seq[-len(a):])
    z,_=m(x);lp=F.log_softmax(z[0,-len(a):],dim=-1)
    return float(lp.gather(1,y[:,None]).sum())
def hf_ll(m,t,ctx,answer):
    # Retokenize the full string, following the continuation-boundary convention.
    c=t.encode(ctx,add_special_tokens=False);full=t.encode(ctx+answer,add_special_tokens=False)
    if full[:len(c)]!=c:raise ValueError("token boundary mismatch")
    a=full[len(c):]
    if not a:raise ValueError("empty continuation")
    seq=([t.bos_token_id] if t.bos_token_id is not None else [])+full
    z=m(torch.tensor([seq[:-1]])).logits[0,-len(a):]
    return float(F.log_softmax(z,dim=-1).gather(1,torch.tensor(a)[:,None]).sum())
def validate_previous(prev,contract):
    if prev is None:return []
    body={k:v for k,v in prev.items() if k!="receipt_sha256"}
    if prev["receipt_sha256"]!=sha(body) or prev["contract_sha256"]!=contract:raise ValueError("prior contract/integrity")
    hist=prev["history"]
    if not hist or len(hist)>256 or hist[-1]["checkpoint"]!=prev["checkpoint"]:raise ValueError("history shape")
    if any(type(r["correct_norm"]) is not int or not 0<=r["correct_norm"]<=N for r in hist):raise ValueError("invalid count")
    return hist
def prospective(history,checkpoint):
    # A repeated checkpoint is reproducibility evidence, not new learning.
    distinct=[]
    for r in history:
        if not distinct or r["checkpoint"]!=distinct[-1]["checkpoint"]:distinct.append(r)
    p=Predictor("symbiosis");prediction=None
    for r in distinct:prediction=p.observe(round(r["correct_norm"]*63/N))
    persistence=distinct[-1]["correct_norm"] if distinct else None
    return {"target_checkpoint":checkpoint,"history_count":len(distinct),"persistence":persistence,"tachyon_count":round(prediction*N/63) if prediction is not None else None,"tachyon_raw_0_63":prediction,"eligible_new_checkpoint":bool(distinct and distinct[-1]["checkpoint"]!=checkpoint),"interpretation":"forecast next observed benchmark score, not future facts; original modulo-64 predictor exploratory"}
def tests():
    assert choose([1.,2.,0.])==1
    assert score_rows([{"pred":0,"pred_norm":1,"gold":1}])["correct_norm"]==1
    assert prospective([],"a")["tachyon_count"] is None
    assert prospective([{"checkpoint":"a","correct_norm":20}],"b")["persistence"]==20
    assert not prospective([{"checkpoint":"a","correct_norm":20}],"a")["eligible_new_checkpoint"]
    return 5
def main(out,prior_path=None):
    from datasets import load_dataset
    from transformers import AutoTokenizer,AutoModelForCausalLM
    torch.set_num_threads(2);torch.manual_seed(196);torch.use_deterministic_algorithms(True)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    checkpoint=preflight(PROMOTED);native,_=load_checkpoint(PROMOTED,checkpoint);native.eval()
    # Real public test data pinned by revision. Sample is stable by hashed item ID,
    # independent of labels and model outputs; only answer-length eligibility.
    ds=load_dataset(DATA,"ARC-Easy",split="test",revision=DATA_REV)
    eligible=[r for r in ds if all(0<len((" "+x).encode())<=native.config.context_length for x in r["choices"]["text"])]
    sample=sorted(eligible,key=lambda r:hashlib.sha256(("FLANDERS-R1:"+r["id"]).encode()).hexdigest())[:N]
    assert len(sample)==N and len({r["id"] for r in sample})==N
    contract={"schema":"janus.flanders.arc_pilot.v1","dataset":DATA,"revision":DATA_REV,"config":"ARC-Easy","split":"test","sample_ids":[r["id"] for r in sample],"sample_sha256":sha(sample),"fewshot":0,"prompt":"Question: {question}\\nAnswer:","continuation":"space + choice text","metric":"acc and character-length normalized conditional log likelihood","native_context":native.config.context_length,"reference":REF,"reference_revision":REF_REV,"precision":"float32 CPU","sample_count":N,"eligible_count":len(eligible),"dataset_count":len(ds),"official_harness":False}
    contract_sha=sha(contract);prior=json.loads(Path(prior_path).read_text()) if prior_path and Path(prior_path).exists() else None
    history=validate_previous(prior,contract_sha);forecast=prospective(history,checkpoint)
    # Persist forecast before evaluating either model; the eventual outcome cannot
    # feed the issued prediction. GitHub artifact receipt is run-scoped.
    (out/"forecast_before_exam.json").write_text(json.dumps({"contract_sha256":contract_sha,"forecast":forecast},indent=2))
    journal=Journal(out/"experience.sqlite");s=journal.state({"checkpoint":checkpoint});b=journal.fork(0,s)
    journal.record(b,"forecast","DEFERRED",forecast)
    tok=AutoTokenizer.from_pretrained(REF,revision=REF_REV,trust_remote_code=False)
    ref=AutoModelForCausalLM.from_pretrained(REF,revision=REF_REV,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32).eval()
    results={}
    with torch.no_grad():
        for name,model,fn in (("JANUS",native,lambda c,a:native_ll(native,c,a)),("SmolLM2-135M",ref,lambda c,a:hf_ll(ref,tok,c,a))):
            rows=[];start=time.monotonic();cpu=time.process_time()
            for r in sample:
                ctx="Question: "+r["question"]+"\nAnswer:";choices=r["choices"]["text"];gold=r["choices"]["label"].index(r["answerKey"])
                scores=[fn(ctx," "+a) for a in choices];norm=[v/len(a) for v,a in zip(scores,choices)]
                assert all(math.isfinite(x) for x in scores)
                rows.append({"id":r["id"],"gold":gold,"pred":choose(scores),"pred_norm":choose(norm),"scores":scores,"scores_norm":norm})
            result=score_rows(rows);result.update(parameters=sum(p.numel() for p in model.parameters()),cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start,rows=rows)
            results[name]=result;journal.record(b,name,"SUCCESS",{k:v for k,v in result.items() if k!="rows"})
    observed=results["JANUS"]["correct_norm"];errors={"persistence":None,"tachyon":None}
    if forecast["eligible_new_checkpoint"]:
        for k,field in (("persistence","persistence"),("tachyon","tachyon_count")):
            if forecast[field] is not None:errors[k]=abs(observed-forecast[field])
    history=history+[{"checkpoint":checkpoint,"correct_norm":observed,"forecast":forecast,"errors":errors}]
    journal.record(b,"observation","SUCCESS",history[-1])
    report={"schema":"janus.flanders.report.v1","contract":contract,"contract_sha256":contract_sha,"checkpoint":checkpoint,"tests":tests(),"results":results,"forecast":forecast,"forecast_errors":errors,"history":history,"previous_receipt":prior["receipt_sha256"] if prior else None,"gear_score_credit":None,"production_changed":False,"limits":"64-item deterministic ARC-Easy test subset, not full official harness score or independent blind exam. Native byte context 128 vs reference model context; accuracy protocol same, architecture/resource budgets not equal. Public data may be contaminated. Forced-choice loglikelihood not free generation. Reference model read-only. No API calls to paid models; no training, no live Gear credit. Forecast abstention is not prediction success. Scheduled operation requires reviewed merge."}
    report["receipt_sha256"]=sha(report);(out/"report.json").write_text(json.dumps(report,indent=2));print("FLANDERS_R1 "+json.dumps({**{k:v for k,v in report.items() if k not in ("history","results","contract")},"contract":{k:v for k,v in contract.items() if k!="sample_ids"},"results":{k:{a:b for a,b in v.items() if a!="rows"} for k,v in results.items()}},sort_keys=True),flush=True)
if __name__=="__main__":main(*sys.argv[1:])
