"""Structural JSON R1.2: bounded, source-pinned masked field-type exam.
Original frozen Janus Transformer + R1 CNN adapter; original HRAiN reference
extractor and MAAT numeric guard. No generated labels, external AI or promotion.
"""
from __future__ import annotations
import argparse, hashlib, json, random, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from janus_model.model import ByteTokenizer
from janus_model.train_registry import load_checkpoint, maat_guarded_step
from janus_model.extensions.json_causal_convolution import JsonAttentionCandidate

PINS={
"train":{
"data/JANUS-CROFT-R23-LIVE-ORGAN-TRANSITION-2026-12-10-v1.0.json":"be42c3d77cf15abe426c79ac7df24c26b1d86aeb",
"data/JANUS-CROFT-GENESIS-DEMIURGE-OSIRIS-REASSEMBLY-R1-2026-12-11-v1.0.json":"5d75b036b09a677bed7b7e4d67c5d61adf0afdd0",
"JANUS-GRAF-COMPOSITIONAL-NEURAL-INTELLIGENCE-R14-INAIHR-2026-12-10-v1.0.json":"e6c673a86e4c9cdb947759f9fe98a3052342a535",
"JANUS-GRAF-PROTECTED-NEURAL-ASSIMILATION-R1-2026-12-10-v1.0.json":"8ce5c27f2f70c06cc4d5027c784db012c057731b",
"data/JANUS-ARCHITECTURE-V26.9.json":"ed3a8920ffee24a5b4ec29b89b6ca8decbecf823",
"data/JANUS-PIPPI-SPIDER-SPIRAL-ATTENTION-ECOSYSTEM-2026-08-28-v1.0.json":"f2b76c64b8d3e12fd3c390ca98c2fb8ee61547d0"},
"dev":{
"data/JANUS_AKINATOR_R14C_R15C_RELATIONAL_KNOWLEDGE_GAP_2026-12-08.json":"b705fabb95e898327e620bfd49462274cbfe5f64",
"data/JANUS_AKINATOR_ADAPTIVE_CURIOSITY_R15B_FULL_REGISTRY_EXAM_RESULT_2026-12-08.json":"65a55a9f3edfa171a413c7f598a1201d102f80e6"},
"held":{
"data/MAAT_HEREDITARY_LEARNING_RESTORATION_2026-12-11.json":"79e4daece94976e78d3e4df699fb01addcc89a3b",
"data/JANUS-AUTODIDACT-R46-CALIBRATION-RESULT-20261204.json":"860e8e4692d2ce832c28505897ba6c6e70b72df0",
"data/JANUS-FUNDAMENTUM-PROOF-CARRYING-LAB-STATE-v2.0.json":"3097039554b62009de493f582b7082272d3a59e1",
"data/JANUS-KEYMASTER-LEARNING-GAIN-JOURNAL-2026-08-28-v1.0.json":"6e90596eeffac1cb0a09ddf4543199377672afe4"}}
TYPES=("null","bool","number","string","array","object")
ARMS=(("key",False),("key",True),("structure",False),("structure",True))
SEEDS=(261,262,263)
STEPS=96
BATCH=8
CTX=96

def need(c,msg):
    if not c: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def blob(b): return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
def encode(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False)
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
def strict_pairs(pairs):
    d={}
    for k,v in pairs:
        need(k not in d,"DUPLICATE_JSON_KEY")
        d[k]=v
    return d
def parse(b):
    return json.loads(b,object_pairs_hook=strict_pairs,parse_constant=lambda x: (_ for _ in ()).throw(ValueError("NONFINITE_JSON")))
def kind(v):
    if v is None:return 0
    if type(v) is bool:return 1
    if type(v) in (int,float):return 2
    if type(v) is str:return 3
    if type(v) is list:return 4
    if type(v) is dict:return 5
    raise ValueError("TYPE")
def escape(s):return str(s).replace("~","~0").replace("/","~1")
def resolve(doc,pointer):
    if pointer=="":return doc
    need(pointer.startswith("/"),"POINTER")
    v=doc
    for seg in pointer[1:].split("/"):
        s=seg.replace("~1","/").replace("~0","~")
        v=v[int(s)] if isinstance(v,list) else v[s]
    return v
def fields(doc):
    out=[]
    def walk(v,pointer,pattern):
        if isinstance(v,dict):
            for key in sorted(v):
                ptr=pointer+"/"+escape(key)
                siblings=[k for k in sorted(v) if k!=key]
                # All target value/descendants excluded. Sibling names only.
                out.append({"pointer":ptr,"key":key,"path_pattern":pattern+"/"+escape(key),
                            "context":encode({"parent":pattern,"depth":pointer.count("/"),"siblings":siblings}),
                            "type":kind(v[key])})
                walk(v[key],ptr,pattern+"/"+escape(key))
        elif isinstance(v,list):
            for i,x in enumerate(v):walk(x,pointer+"/"+str(i),pattern+"/*")
    walk(doc,"","")
    return out
def reorder(v):
    if isinstance(v,dict):return {k:reorder(v[k]) for k in reversed(sorted(v))}
    if isinstance(v,list):return [reorder(x) for x in v]
    return v
def tensor(row,mode):
    key=ByteTokenizer.encode(encode(row["key"]),eos=True)[-32:]
    context=ByteTokenizer.encode(row["context"])[-(CTX-32):] if mode=="structure" else []
    z=context+key
    return [ByteTokenizer.BOS]*(CTX-len(z))+z

class Candidate(nn.Module):
    def __init__(self,base,local):
        super().__init__()
        self.model=JsonAttentionCandidate(base,local=local)
        self.head=nn.Linear(base.config.d_model,len(TYPES))
    def forward(self,idx):
        b=self.model.base;t=idx.shape[1]
        x=b.token(idx)+b.pos(torch.arange(t,device=idx.device))[None,:,:]
        x=self.model.adapter(x)
        mask=torch.triu(torch.full((t,t),float("-inf"),device=x.device),diagonal=1)
        return self.head(b.norm(b.blocks(x,mask=mask))[:,-1,:])

def metrics(prob,rows):
    y=torch.tensor([r["type"] for r in rows]);hits=prob.argmax(-1)==y
    loss=-prob[torch.arange(len(y)),y].clamp_min(1e-12).log()
    groups=sorted(set(y.tolist()))
    unknown=torch.tensor([not r["key_seen"] for r in rows],dtype=torch.bool)
    return {"count":len(rows),"accuracy":float(hits.float().mean()),"nll":float(loss.mean()),
            "balanced_accuracy":sum(float(hits[y==k].float().mean()) for k in groups)/len(groups),
            "macro_nll":sum(float(loss[y==k].mean()) for k in groups)/len(groups),
            "per_type":{TYPES[k]:{"n":int((y==k).sum()),"accuracy":float(hits[y==k].float().mean()),"nll":float(loss[y==k].mean())} for k in groups},
            "unseen_key_count":int(unknown.sum()),"unseen_key_accuracy":float(hits[unknown].float().mean()) if unknown.any() else None,
            "per_document":{d:{"n":sum(r["document"]==d for r in rows),"accuracy":float(hits[torch.tensor([r["document"]==d for r in rows])].float().mean())} for d in sorted({r["document"] for r in rows})}}

def main():
    p=argparse.ArgumentParser()
    for name in ("parent","registry","hrain","out"):p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    source=a.hrain/"tools/janus_full_json_relations.py"
    need(blob(source.read_bytes())=="859af17fa49109a898b011b6b7e7f60a7bad9745","HRAIN_SOURCE")
    sys.path.insert(0,str(source.parent.resolve()))
    from janus_full_json_relations import extract_references
    contract=a.hrain/".janus/HRAIN_FUNDAMENTUM_MEMORY_CONTRACT.json"
    need(blob(contract.read_bytes())=="2fc13eb0519ae10da928008de048db419fb99ee2","HRAIN_FUNDAMENTUM_CONTRACT")
    policy=parse(contract.read_bytes())
    need(policy["source"]["mode"]=="READ_ONLY" and not policy["authority"]["proof"],"AUTHORITY")
    raw=a.parent.read_bytes();need(blob(raw)=="ca774f8e440be4aa7277eea89fb9a2b80c8d4f98","PARENT")
    ps=sha(raw)
    ds={k:[] for k in PINS};sources=[];refs_all=[];seen=set()
    for group,paths in PINS.items():
        for path,pin in paths.items():
            raw=(a.registry/path).read_bytes()
            need(blob(raw)==pin and len(raw)<500000,"SOURCE_PIN")
            doc=parse(raw);ch=sha(encode(doc).encode())
            need(ch not in seen,"DOCUMENT_DUPLICATE");seen.add(ch)
            rows=fields(doc)
            # Reformat and reorder only for equivalence testing, never extra samples.
            need(rows==fields(parse(json.dumps(reorder(doc),indent=4,ensure_ascii=False))),"FORMATTING_INVARIANCE")
            for r in rows:
                need(kind(resolve(doc,r["pointer"]))==r["type"],"EXACT_POINTER_TYPE")
                r["document"]=path
            refs,trunc=extract_references(doc)
            need(not trunc,"HRAIN_TRUNCATED")
            for r in refs:
                need(isinstance(resolve(doc,r["jsonPointer"]),str) and r["authoredUrl"] in resolve(doc,r["jsonPointer"]),"HRAIN_POINTER")
                refs_all.append(dict(r,document=path,source_blob=pin,authority="AUTHORED_LINK_NOT_TRUTH"))
            ds[group].extend(rows);sources.append({"path":path,"blob":pin,"sha256":sha(raw),"canonical_sha256":ch,"split":group,"fields":len(rows),"authored_links":len(refs)})
    train=ds["train"];keys=defaultdict(Counter);paths=defaultdict(Counter);prior=Counter()
    for r in train:
        keys[r["key"]][r["type"]]+=1;paths[r["path_pattern"]][r["type"]]+=1;prior[r["type"]]+=1
    for rows in ds.values():
        for r in rows:r["key_seen"]=r["key"] in keys
    def control(rows,mode):
        pp=[]
        for r in rows:
            counts=prior if mode=="prior" else keys.get(r["key"],prior)
            if mode=="path":counts=paths.get(r["path_pattern"],counts)
            v=torch.tensor([counts[k]+.5 for k in range(len(TYPES))]);pp.append(v/v.sum())
        return torch.stack(pp)
    plan={"schema":"janus.json.structural.r12.plan","sources":sources,"parent_sha256":ps,"types":TYPES,
          "seeds":SEEDS,"steps":STEPS,"batch":BATCH,"context":CTX,"arms":ARMS,
          "task":"predict masked object member value type; no target value/descendants supplied",
          "scope":"historical document-family split; incumbent overlap unknown; not semantic comprehension",
          "hrain_native_extractor":True,"fundamentum_contract_read_only":True,
          "graf_akinator_croft":"source documents only; live engine integration unverified"}
    write(a.out/"plan.json",plan);write(a.out/"hrain-authored-references.json",refs_all)
    write(a.out/"field-evidence.json",ds)
    baselines={g:{m:metrics(control(ds[g],m),ds[g]) for m in ("prior","key","path")} for g in ("dev","held")}
    rows=[]
    for seed in SEEDS:
        for mode,local in ARMS:
            torch.manual_seed(seed)
            b,_=load_checkpoint(a.parent,expected_sha256=ps);need(b.config.context_length>=CTX,"CONTEXT")
            m=Candidate(b,local);old={k:v.clone() for k,v in b.state_dict().items()}
            params=[v for v in m.parameters() if v.requires_grad]
            opt=torch.optim.AdamW(params,lr=.0003)
            rng=random.Random(seed);start=time.process_time();last=None
            for step in range(1,STEPS+1):
                # Fixed identical draws for all four conditions, no held data used.
                samples=rng.choices(train,k=BATCH)
                x=torch.tensor([tensor(r,mode) for r in samples]);y=torch.tensor([r["type"] for r in samples])
                m.train();z=m(x);loss=F.cross_entropy(z,y)
                last=maat_guarded_step(m,opt,z,loss,step)
            cpu=time.process_time()-start
            need(all(torch.equal(v,b.state_dict()[k]) for k,v in old.items()),"BACKBONE_MUTATED")
            def ev(model,group):
                model.eval();rr=ds[group];out=[]
                with torch.no_grad():
                    for i in range(0,len(rr),BATCH):
                        out.append(torch.softmax(model(torch.tensor([tensor(r,mode) for r in rr[i:i+BATCH]])),-1))
                return torch.cat(out)
            held=ev(m,"held");dev=ev(m,"dev")
            name=mode+("_cnn" if local else "_pointwise")
            dest=a.out/f"{seed}-{name}.pt"
            torch.save({"parent_sha256":ps,"adapter":m.model.adapter.state_dict(),"head":m.head.state_dict(),"local":local,"mode":mode,"research_only":True},dest)
            c=torch.load(dest,map_location="cpu",weights_only=True)
            bb,_=load_checkpoint(a.parent,expected_sha256=ps);mm=Candidate(bb,local)
            mm.model.adapter.load_state_dict(c["adapter"],strict=True);mm.head.load_state_dict(c["head"],strict=True)
            need(torch.equal(held,ev(mm,"held")),"RELOAD_PREDICTION_DRIFT")
            row={"seed":seed,"mode":name,"steps":STEPS,"trainable_parameters":sum(v.numel() for v in params),
                 "train_tokens":STEPS*BATCH*CTX,"cpu_seconds":cpu,"last_training_loss":last,
                 "dev":metrics(dev,ds["dev"]),"held":metrics(held,ds["held"]),"same_runner_reload":True,
                 "frozen_backbone":True,"checkpoint_sha256":sha(dest.read_bytes())}
            rows.append(row)
            print("STRUCTURAL_JSON_ARM",json.dumps({"seed":seed,"mode":name,"held":row["held"]["balanced_accuracy"],"macro_nll":row["held"]["macro_nll"],"n":row["held"]["count"]}),flush=True)
    result={"schema":"janus.json.structural.r12.result","status":"RESEARCH_ONLY__INDEPENDENT_EXAM_REQUIRED",
            "plan_sha256":sha((a.out/"plan.json").read_bytes()),"field_counts":{k:len(v) for k,v in ds.items()},
            "source_documents":len(sources),"format_invariance":len(sources),"exact_pointer_type_checks":sum(len(v) for v in ds.values()),
            "authored_reference_pointer_checks":len(refs_all),"baseline":baselines,"rows":rows,
            "optimizer_updates":len(rows)*STEPS,"tokens":len(rows)*STEPS*BATCH*CTX,
            "original_hrain_executed":True,"original_maat_executed":True,"original_graf_akinator_croft_executed":False,
            "fundamentum_source_claims_promoted":False,"production_admission":False,"gs_delta":0,"paid_api_calls":0}
    write(a.out/"result.json",result)
    print("STRUCTURAL_JSON_RESULT",json.dumps({k:v for k,v in result.items() if k not in ("rows","baseline")}),flush=True)
if __name__=="__main__":main()
