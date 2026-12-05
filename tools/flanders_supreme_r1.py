"""SUPREME R1: convert measured benchmark gap to a bounded executable experiment.
Read-only historical test receipt; training and development use separate ARC splits.
No public test rerun or promotion; no inference API."""
from __future__ import annotations
import copy,hashlib,json,math,random,sys,time
from pathlib import Path
import torch
import torch.nn.functional as F
from flanders_house_r1 import DATA,DATA_REV,REF,REF_REV,sha,native_ll,choose
from chronos_native_r20 import Predictor
from nimb_r2 import Journal
from janus_model.model import ByteTokenizer as T
from janus_model.train_registry import load_checkpoint,save_checkpoint,eval_loss,tokens
from janus_model.checkpoint_admission import PROMOTED,preflight,sha256_file
from janus_model.eval_contract import contract_identity,DEFAULT_ANCHOR,EVAL_BATCHES,EVAL_BATCH_SIZE
from janus_model.gear_score import contract as gear_contract,measure as gear_measure,decide as gear_decide
PRIOR="acb5f01d9363a8b6d9da9ee027c2c6015e681f435564b3819f8cae1ab10f2fce"
ATLAS="52742a286d32e13b84e82a64f9ebe971c77854ce"
METHODS=("DATA_CONTAMINATION","DATA_CURRICULUM","TRAIN_SFT","CONT_REPLAY","CONT_LWF","EVAL_RETENTION","EVAL_BUDGET","EVAL_SHORTCUTS")
def plan(report):
    a=report["results"]["JANUS"];b=report["results"]["SmolLM2-135M"]
    if a["n"]!=b["n"] or not 0<=a["correct_norm"]<=a["n"] or not 0<=b["correct_norm"]<=b["n"]:raise ValueError("invalid matched metrics")
    n=a["n"];target=b["correct_norm"]+1 if b["correct_norm"]<n else None
    gap=b["correct_norm"]-a["correct_norm"]
    return {"benchmark_contract":report["contract_sha256"],"metric":"character-normalized accuracy","current":a["correct_norm"],"reference":b["correct_norm"],"n":n,"strict_overtake_target":target,"additional_correct_needed":max(0,target-a["correct_norm"]) if target is not None else None,"gap":gap,"status":"RUN_BOUNDED_TRAINING" if gap>0 and target is not None else "HOLD_NO_FEASIBLE_GAP","actions":[{"id":"arc_rank_selective","methods":["DATA_CURRICULUM","TRAIN_SFT"],"hypothesis":"train normalized choice ranking on train split only","steps":80},{"id":"arc_rank_replay","methods":["CONT_REPLAY","CONT_LWF","EVAL_RETENTION"],"hypothesis":"same rank objective with frozen-language rehearsal","steps":80}],"next_hypotheses":[{"id":"context_bottleneck","evidence":"128-byte native context truncates question when prompt plus answer exceed limit","method":"measure truncation and ablate longer context separately"},{"id":"external_knowledge","evidence":"gap does not identify missing facts versus reasoning","method":"evaluate retrieval and knowledge coverage on new development data"}],"limits":"diagnostic hypotheses, not causal claims or guaranteed overtaking; public test never used as training data"}
def main(prior,atlas,out):
    from datasets import load_dataset
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(197)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    d=json.loads(Path(prior).read_text());assert d["receipt_sha256"]==PRIOR and sha({k:v for k,v in d.items() if k!="receipt_sha256"})==PRIOR
    raw=Path(atlas).read_bytes();assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==ATLAS
    ids={m["id"] for m in json.loads(raw)["methods"]};assert set(METHODS)<=ids
    p=plan(d);assert p["status"]=="RUN_BOUNDED_TRAINING" and p["additional_correct_needed"]==19
    (out/"plan.json").write_text(json.dumps(p,indent=2))
    checkpoint=preflight(PROMOTED);assert checkpoint==d["checkpoint"]
    base,_=load_checkpoint(PROMOTED,checkpoint);base.eval().requires_grad_(False);ctxlen=base.config.context_length
    def q(r):return "Question: "+r["question"]+"\nAnswer:"
    def select(ds,prefix,n):
        rows=[r for r in ds if len(r["choices"]["text"])>=2 and all(0<len((" "+a).encode())<=ctxlen for a in r["choices"]["text"])]
        return sorted(rows,key=lambda r:hashlib.sha256((prefix+r["id"]).encode()).hexdigest())[:n]
    tr=select(load_dataset(DATA,"ARC-Easy",split="train",revision=DATA_REV),"SUPREME-TRAIN:",96)
    va=select(load_dataset(DATA,"ARC-Easy",split="validation",revision=DATA_REV),"SUPREME-VALID:",96)
    dev,exam=va[:32],va[32:]
    assert len(tr)==96 and len(dev)==32 and len(exam)==64
    test_ids=set(d["contract"]["sample_ids"])
    assert not test_ids&{r["id"] for r in tr+va} and not {r["id"] for r in tr}&{r["id"] for r in va}
    # Check exact question overlap between used splits; public test content is not read.
    assert not {r["question"].strip().lower() for r in tr}&{r["question"].strip().lower() for r in va}
    def trunc(rows):return sum(any(len(T.encode(q(r),bos=True))+len(T.encode(" "+a))>ctxlen+1 for a in r["choices"]["text"]) for r in rows)
    def choice_logits(m,r):
        c=T.encode(q(r),bos=True);seq=[];ys=[];lengths=[]
        for a in r["choices"]["text"]:
            aa=T.encode(" "+a);s=(c+aa)[-(ctxlen+1):];seq.append(s[:-1]);ys.append([-100]*(len(s)-1-len(aa))+aa);lengths.append(len(a))
        n=max(map(len,seq));x=torch.tensor([s+[0]*(n-len(s)) for s in seq]);y=torch.tensor([s+[-100]*(n-len(s)) for s in ys]);z,_=m(x)
        ll=-F.cross_entropy(z.reshape(-1,258),y.flatten(),ignore_index=-100,reduction="none").reshape(y.shape).sum(1)
        return ll/torch.tensor(lengths)
    def label(r):return r["choices"]["label"].index(r["answerKey"])
    @torch.no_grad()
    def score(m,rows):
        m.eval();answers=[]
        for r in rows:
            pred=int(choice_logits(m,r).argmax());answers.append({"id":r["id"],"correct":pred==label(r),"pred":pred,"gold":label(r)})
        return {"correct":sum(a["correct"] for a in answers),"n":len(rows),"rows":answers}
    ac=contract_identity();gc=gear_contract(ac["anchor"]);anchor=tokens(DEFAULT_ANCHOR)
    def an(m):return eval_loss(m,anchor,EVAL_BATCHES,EVAL_BATCH_SIZE,ac["anchor"]["seed"])
    # Separate replay and development language samples, never use final anchor for selection.
    replay=["A verified note is a record.","Memory keeps a prior state.","A result can be checked independently.","Память хранит опыт."]
    guard=["A record preserves earlier evidence.","Language conveys information.","Знание требует проверки.","История сохраняет результаты."]
    @torch.no_grad()
    def guardloss(m):
        m.eval();losses=[]
        for t in guard:
            ids=T.encode(t,bos=True);z,_=m(torch.tensor([ids[:-1]]));losses.append(float(F.cross_entropy(z[0],torch.tensor(ids[1:]))))
        return sum(losses)/len(losses)
    j=Journal(out/"experience.sqlite");s=j.state({"checkpoint":checkpoint});b=j.fork(0,s)
    j.record(b,"plan","SUCCESS",{"plan":p,"train_ids":sha([r["id"] for r in tr]),"dev_ids":sha([r["id"] for r in dev]),"exam_ids":sha([r["id"] for r in exam]),"atlas":ATLAS})
    bd=score(base,dev);bg=guardloss(base);selected={};arms={}
    for name in ("arc_rank_selective","arc_rank_replay"):
        torch.manual_seed(197);rng=random.Random(197);m=copy.deepcopy(base)
        for k,v in m.named_parameters():v.requires_grad_(k.startswith("blocks.layers.1.") or k.startswith("norm."))
        params=[v for v in m.parameters() if v.requires_grad];opt=torch.optim.AdamW(params,lr=.00015)
        child=j.fork(0,j.state({"arm":name}),b,name);predictor=Predictor("symbiosis");pending=predictor.observe(round(bd["correct"]*63/32));prev=bd["correct"];hist=[];best=None;weights=None;start=time.process_time()
        for step in range(1,81):
            m.train();r=rng.choice(tr);z=choice_logits(m,r);loss=F.cross_entropy(z[None,:],torch.tensor([label(r)]))
            if name.endswith("replay"):
                rx=torch.tensor([T.encode(replay[(step-1)%len(replay)],bos=True)])
                with torch.no_grad():ref,_=base(rx)
                zz,_=m(rx);loss=loss+4*F.kl_div(F.log_softmax(zz[0],dim=-1),F.softmax(ref[0],dim=-1),reduction="batchmean")
            assert bool(loss.isfinite());opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,1);opt.step()
            if step%20==0:
                pred=round(pending*32/63) if pending is not None else None
                j.record(child,"forecast-"+str(step),"DEFERRED",{"step":step,"tachyon":pred,"persistence":prev})
                ds=score(m,dev);gd=guardloss(m)-bg;row={"step":step,"dev_correct":ds["correct"],"guard_delta":gd,"tachyon":pred,"persistence":prev,"tachyon_abs_error":abs(pred-ds["correct"]) if pred is not None else None,"persistence_abs_error":abs(prev-ds["correct"])}
                hist.append(row);j.record(child,"dev-"+str(step),"SUCCESS",row)
                key=(int(gd<=.02),ds["correct"],-gd)
                if best is None or key>best:best=key;weights=copy.deepcopy(m.state_dict());best_step=step
                prev=ds["correct"];pending=predictor.observe(round(prev*63/32))
        m.load_state_dict(weights);w=out/(name+".pt");save_checkpoint(w,m,{"research_only":True,"method":name,"parent":checkpoint,"selected_step":best_step})
        selected[name]=(m,child);arms[name]={"steps":80,"selected_step":best_step,"dev_history":hist,"weights_sha256":sha256_file(w),"cpu_seconds":time.process_time()-start}
    # Frozen selection precedes assessment. No selection of methods using original test.
    base_exam=score(base,exam);base_gear=gear_measure(base,an(base),gc["sha256"])
    for name,(m,child) in selected.items():
        ex=score(m,exam);gs=gear_measure(m,an(m),gc["sha256"]);decision=gear_decide(base_gear,gs,True)
        lost=sum(a["correct"] and not b["correct"] for a,b in zip(base_exam["rows"],ex["rows"]))
        passed=decision["allow"] and lost==0 and ex["correct"]>base_exam["correct"]
        arms[name].update(assessment=ex,gear=gs,gear_decision=decision,old_correct_lost=lost,research_gate=passed)
        j.record(child,"assessment","SUCCESS" if passed else "FAILURE",{k:v for k,v in arms[name].items() if k!="assessment"})
        before=j.memory();j.restore(child,s,"rollback");assert j.memory()==before
    assert sha256_file(PROMOTED)==checkpoint
    result={"schema":"janus.flanders.supreme.r1","prior_receipt":PRIOR,"plan":p,"atlas_methods":METHODS,"checkpoint":checkpoint,"data":{"train":len(tr),"dev":len(dev),"assessment":len(exam),"train_truncation":trunc(tr),"dev_truncation":trunc(dev),"assessment_truncation":trunc(exam),"test_reused":False},"baseline":{"dev":bd,"assessment":base_exam,"gear":base_gear},"arms":arms,"new_api_calls":0,"production_changed":False,"external_reference_retested":False,"limits":"Small public ARC train/validation pilot, no official harness, no independent blind set. Assessment is different from initial test, cannot claim overtaking SmolLM2. Train/validation exact IDs and question strings disjoint; no comprehensive pretraining contamination audit. Same update count, replay adds compute. Native gear veto only, original adaptive corpus gate not rerun. TACHYON uses original quantized count predictor, compare to persistence; no guaranteed improvement. Reviewed action menu and code, not autonomous Rubicon dispatch. No promotion."}
    result["receipt_sha256"]=sha(result);(out/"report.json").write_text(json.dumps(result,indent=2))
    def compact(r):return {k:v for k,v in r.items() if k!="rows"}
    print("SUPREME_R1 "+json.dumps({**{k:v for k,v in result.items() if k not in ("baseline","arms")},"baseline":{k:compact(v) if k in ("dev","assessment") else v for k,v in result["baseline"].items()},"arms":{k:{a:compact(v) if a=="assessment" else v for a,v in r.items()} for k,r in arms.items()}},sort_keys=True),flush=True)
if __name__=="__main__":main(*sys.argv[1:])
