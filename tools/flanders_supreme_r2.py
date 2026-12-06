"""SUPREME R2 controlled factorial diagnostic on fresh public ARC validation.
Frozen native model; extend positional table with last-row repeat (experimental).
Train-only lexical evidence retrieval; fixed choice scoring and dev-selected fusion.
Neither intervention establishes intrinsic knowledge or general reasoning."""
import copy,hashlib,json,math,re,sys,time,collections
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from flanders_house_r1 import DATA,DATA_REV,sha,native_ll
from chronos_native_r20 import Predictor
from nimb_r2 import Journal
from janus_model.model import ByteTokenizer as T,JanusModelConfig,JanusTinyTransformer
from janus_model.train_registry import load_checkpoint
from janus_model.checkpoint_admission import PROMOTED,preflight,sha256_file
R1="2ba54da70637cbcc0b93fcf80d949ef33fdf21f489f5088e8d1a7aab987f6a43"
F1="acb5f01d9363a8b6d9da9ee027c2c6015e681f435564b3819f8cae1ab10f2fce"
def verify(p,expected):
    d=json.loads(Path(p).read_text());assert d["receipt_sha256"]==expected==sha({k:v for k,v in d.items() if k!="receipt_sha256"});return d
def words(s):return re.findall(r"[a-z0-9]+",s.lower())
def normquestion(s):return " ".join(words(s))
def label(r):return r["choices"]["label"].index(r["answerKey"])
def prompt(r):return "Question: "+r["question"]+"\nAnswer:"
def select(rows,seed,n,ctx=128):
    valid=[r for r in rows if len(r["choices"]["text"])>=2 and all(0<len((" "+a).encode())<=ctx for a in r["choices"]["text"])]
    return sorted(valid,key=lambda r:hashlib.sha256((seed+r["id"]).encode()).hexdigest())[:n]
def zscore(x):
    x=torch.tensor(x,dtype=torch.float64);return ((x-x.mean())/x.std(unbiased=False).clamp_min(1e-8)).tolist()
def argmax(a):return max(range(len(a)),key=lambda i:a[i])
def main(prior,flanders,out):
    from datasets import load_dataset
    torch.set_num_threads(2);torch.manual_seed(198);torch.use_deterministic_algorithms(True)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    r1=verify(prior,R1);f1=verify(flanders,F1)
    assert r1["data"]["assessment_truncation"]==39 and all(not a["research_gate"] for a in r1["arms"].values())
    checkpoint=preflight(PROMOTED);assert checkpoint==r1["checkpoint"]==f1["checkpoint"]
    base,_=load_checkpoint(PROMOTED,checkpoint);base.eval().requires_grad_(False)
    # Preserve original positions exactly. Extend only by copying final row;
    # beyond trained context, position semantics are unvalidated.
    cfg=JanusModelConfig.from_dict({**base.config.to_dict(),"context_length":256})
    ext=JanusTinyTransformer(cfg);state=copy.deepcopy(base.state_dict())
    state["pos.weight"]=torch.cat([state["pos.weight"],state["pos.weight"][-1:].repeat(128,1)])
    ext.load_state_dict(state);ext.eval().requires_grad_(False)
    assert all(torch.equal(v,ext.state_dict()[k]) for k,v in base.state_dict().items() if k!="pos.weight")
    assert torch.equal(ext.pos.weight[:128],base.pos.weight)
    train=list(load_dataset(DATA,"ARC-Easy",split="train",revision=DATA_REV))
    val=list(load_dataset(DATA,"ARC-Easy",split="validation",revision=DATA_REV))
    old=select(val,"SUPREME-VALID:",96);oldids={r["id"] for r in old}
    rows=select([r for r in val if r["id"] not in oldids],"SUPREME-R2-FRESH:",192)
    dev,exam=rows[:64],rows[64:];assert len(dev)==64 and len(exam)==128
    testids=set(f1["contract"]["sample_ids"])
    assert not testids&{r["id"] for r in rows+train}
    assert not oldids&{r["id"] for r in rows}
    evalq={normquestion(r["question"]) for r in rows+old}
    bank=[r for r in train if normquestion(r["question"]) not in evalq]
    bank=sorted(bank,key=lambda r:r["id"]);assert bank and not {r["id"] for r in bank}&{r["id"] for r in rows+old}
    # Train-only question plus correct answer as bounded lexical evidence.
    docs=[collections.Counter(words(r["question"])) for r in bank]
    df=collections.Counter(w for d in docs for w in d)
    def weight(d):
        return {w:(1+math.log(n))*math.log(1+len(docs)/(1+df[w])) for w,n in d.items()}
    vec=[weight(d) for d in docs];norms=[math.sqrt(sum(x*x for x in v.values())) or 1 for v in vec]
    evidence=[set(words(r["choices"]["text"][label(r)])) for r in bank]
    def retrieve(r):
        q=weight(collections.Counter(words(r["question"])));qn=math.sqrt(sum(x*x for x in q.values())) or 1
        sim=[sum(x*v.get(w,0) for w,x in q.items())/(qn*n) for v,n in zip(vec,norms)]
        idx=sorted(range(len(sim)),key=lambda i:(-sim[i],bank[i]["id"]))[:5]
        vals=[]
        for a in r["choices"]["text"]:
            aw=set(words(a));vals.append(sum(sim[i]*len(aw&evidence[i])/max(1,len(aw|evidence[i])) for i in idx))
        return vals,[{"id":bank[i]["id"],"similarity":sim[i]} for i in idx]
    def trunc(r,n):return any(len(T.encode(prompt(r),bos=True))+len(T.encode(" "+a))>n+1 for a in r["choices"]["text"])
    @torch.no_grad()
    def evaluate(rows):
        out=[];cpu=time.process_time()
        for r in rows:
            ctx=prompt(r);choices=r["choices"]["text"];a=[native_ll(base,ctx," "+x)/len(x) for x in choices];b=[native_ll(ext,ctx," "+x)/len(x) for x in choices]
            if not trunc(r,128):assert all(abs(x-y)<1e-6 for x,y in zip(a,b))
            rv,ids=retrieve(r)
            out.append({"id":r["id"],"gold":label(r),"trunc128":trunc(r,128),"trunc256":trunc(r,256),"base":a,"extended":b,"retrieval":rv,"evidence":ids,"length":[-len(x) for x in choices]})
        return out,time.process_time()-cpu
    def pred(row,mode,w=0):
        if mode in ("retrieval","length"):return argmax(row[mode])
        a=zscore(row["extended" if mode.startswith("extended") else "base"]);b=zscore(row["retrieval"])
        return argmax([x+w*y for x,y in zip(a,b)])
    def score(rows,mode,w=0):
        predictions=[pred(r,mode,w) for r in rows];ok=[p==r["gold"] for p,r in zip(predictions,rows)]
        return {"correct":sum(ok),"n":len(rows),"truncated128":{"correct":sum(v and r["trunc128"] for v,r in zip(ok,rows)),"n":sum(r["trunc128"] for r in rows)},"untruncated128":{"correct":sum(v and not r["trunc128"] for v,r in zip(ok,rows)),"n":sum(not r["trunc128"] for r in rows)},"predictions":predictions}
    j=Journal(out/"experience.sqlite");s=j.state({"checkpoint":checkpoint});b=j.fork(0,s)
    j.record(b,"prior_failure","FAILURE",{"receipt":R1,"old_truncation":39,"rejected_methods":list(r1["arms"])})
    j.record(b,"plan","SUCCESS",{"dev_ids":sha([r["id"] for r in dev]),"exam_ids":sha([r["id"] for r in exam]),"bank_ids":sha([r["id"] for r in bank]),"interventions":["context extension","train-only lexical evidence","factorial combination"],"forecasts":"persistence and original Tachyon on same dev observations; no comparison across different splits"})
    # R1 histories are from different questions and cannot seed numeric prediction.
    # Each dev outcome is used only after it is observed. No exam selection.
    dr,dcpu=evaluate(dev)
    modes=[("base",0),("extended",0),("retrieval",0),("length",0)]+[(m,w) for m in ("base_fusion","extended_fusion") for w in (.25,.5,1,2)]
    ds=[]
    for m,w in modes:
        x=score(dr,m,w);ds.append({"mode":m,"weight":w,"correct":x["correct"],"n":x["n"]})
    eligible=[x for x in ds if x["mode"] not in ("retrieval","length")]
    selected=max(eligible,key=lambda x:(x["correct"],-int(x["mode"].startswith("extended")),-x["weight"]))
    # The only legitimate prior for new exam is an explicitly labeled
    # dev-derived estimate; TACHYON abstains without a same-contract time series.
    # The pinned native TACHYON predicts the next workload index (0..63), not
    # task success. A dev accuracy fraction is a different target, so fail closed.
    forecast_record={"selected":selected,"tachyon":None,"tachyon_status":"HOLD_INCOMPATIBLE_TARGET","dev_rate_estimate":selected["correct"]/64,"persistence_same_exam":None,"reason":"native TACHYON target is next workload index; no compatible same-contract longitudinal success history"}
    assert forecast_record["tachyon"] is None and forecast_record["tachyon_status"]=="HOLD_INCOMPATIBLE_TARGET"
    (out/"forecast_before_assessment.json").write_text(json.dumps(forecast_record,indent=2));j.record(b,"forecast","DEFERRED",forecast_record)
    er,ecpu=evaluate(exam);results={}
    # Predeclared report all four factor arms, plus standalone baselines.
    for m in ("base","extended","retrieval","length","base_fusion","extended_fusion"):
        w=max((x for x in ds if x["mode"]==m),key=lambda x:(x["correct"],-x["weight"]))["weight"]
        sc=score(er,m,w);sc["weight"]=w;results[m]=sc
    chosen=score(er,selected["mode"],selected["weight"])
    parent=results["base"];lost=sum(a==r["gold"] and z!=r["gold"] for a,z,r in zip(parent["predictions"],chosen["predictions"],er))
    gained=sum(a!=r["gold"] and z==r["gold"] for a,z,r in zip(parent["predictions"],chosen["predictions"],er))
    ctx_delta=results["extended"]["correct"]-parent["correct"];know_delta=results["base_fusion"]["correct"]-parent["correct"]
    # Observed intervention effects, not cause attribution. No external leaderboard score.
    lesson={"context_delta":ctx_delta,"retrieval_fusion_delta":know_delta,"selected_delta":chosen["correct"]-parent["correct"],"lost":lost,"gained":gained,"next":"HOLD_OR_EXPAND_FRESH_EVIDENCE" if lost or chosen["correct"]<=parent["correct"] else "INDEPENDENT_REPLICATION_REQUIRED"}
    for m,sc in results.items():j.record(b,m,"SUCCESS" if sc["correct"]>parent["correct"] else "FAILURE",{k:v for k,v in sc.items() if k!="predictions"})
    j.record(b,"lesson","SUCCESS",lesson);before=j.memory();j.restore(b,s,"rollback");assert j.memory()==before
    assert sha256_file(PROMOTED)==checkpoint
    report={"schema":"janus.flanders.supreme.r2","parent_receipt":R1,"flanders_receipt":F1,"checkpoint":checkpoint,"data":{"train_bank":len(bank),"dev":64,"assessment":128,"r1_validation_excluded":len(oldids),"test_ids_excluded":len(testids),"assessment_truncated128":sum(r["trunc128"] for r in er),"assessment_truncated256":sum(r["trunc256"] for r in er)},"dev":ds,"selected":selected,"results":results,"selected_assessment":chosen,"lesson":lesson,"forecast":forecast_record,"cpu_seconds":{"dev_all_features":dcpu,"assessment_all_features":ecpu},"gear_credit":None,"production_changed":False,"limits":"Public held-out validation, not blind independent. Context extension repeats final positional embedding, untrained beyond 128; intervention combines more text with changed positions. Retrieval uses lexical overlap with correct answers from train split only, not proof of missing knowledge or reasoning. Fixed fusion grid chosen on dev; same held-out rows across arms. No training of native weights, original checkpoint unchanged; no proof of live retention for changed system. No external reference retest or comparative superiority. TACHYON abstains; no learned causal strategy model yet. CPU aggregate, not matched per-arm efficiency."}
    (out/"items.json").write_text(json.dumps({"dev":dr,"assessment":er},indent=2));report["receipt_sha256"]=sha(report);(out/"report.json").write_text(json.dumps(report,indent=2))
    print("SUPREME_R2 "+json.dumps({**report,"results":{k:{a:v for a,v in x.items() if a!="predictions"} for k,x in results.items()},"selected_assessment":{k:v for k,v in chosen.items() if k!="predictions"}},sort_keys=True),flush=True)
if __name__=="__main__":main(*sys.argv[1:])
