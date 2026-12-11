"""R1 real JSON adapter pilot. No provider calls, no promotion."""
from __future__ import annotations
import argparse, hashlib, json, random, time, sys, os
from pathlib import Path
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from janus_model.train_registry import load_checkpoint, maat_guarded_step
from janus_model.model import ByteTokenizer
from janus_model.extensions.json_causal_convolution import JsonAttentionCandidate

SPLIT={
"train":(
"data/JANUS-KENSHI-CAUSAL-COLLECTIVE-PLASTICITY-R11-RESULT-2026-12-11.json",
"data/JANUS-KENSHI-CAUSAL-INFORMATION-VALUE-R12-HERITAGE-2026-12-11.json",
"data/JANUS-CROFT-GENESIS-DEMIURGE-OSIRIS-REASSEMBLY-R1-2026-12-11-v1.0.json",
"data/JANUS-CROFT-R23-LIVE-ORGAN-TRANSITION-2026-12-10-v1.0.json",
"JANUS-GRAF-COMPOSITIONAL-NEURAL-INTELLIGENCE-R14-INAIHR-2026-12-10-v1.0.json",
"JANUS-GRAF-PROTECTED-NEURAL-ASSIMILATION-R1-2026-12-10-v1.0.json"),
"held":(
"data/MAAT_HEREDITARY_LEARNING_RESTORATION_2026-12-11.json",
"data/JANUS-AUTODIDACT-R46-CALIBRATION-RESULT-20261204.json",
"data/JANUS-KEYMASTER-LEARNING-GAIN-JOURNAL-2026-08-28-v1.0.json"),
"anchor":(
"data/JANUS-ARCHITECTURE-V26.9.json",
"data/JANUS-NEURAL-KOMBUCHA-HISTORICAL-TRANSFORMER-SOURCES-2026-11-12.json",
"data/JANUS-PIPPI-SPIDER-SPIRAL-ATTENTION-ECOSYSTEM-2026-08-28-v1.0.json")
}
SEEDS=(241,242,243)
STEPS=64
BATCH=4
CTX=64
def need(v,s):
    if not v:raise ValueError(s)
def sha(b):return hashlib.sha256(b).hexdigest()
def blob(b):return hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()
def write(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--registry",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);ap.add_argument("--parent",type=Path,required=True);a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    raw=a.parent.read_bytes();need(blob(raw)=="ca774f8e440be4aa7277eea89fb9a2b80c8d4f98","PARENT_BLOB_DRIFT")
    ps=sha(raw)
    docs={};pins={};seen=set()
    for group,paths in SPLIT.items():
        docs[group]=[]
        for path in paths:
            b=(a.registry/path).read_bytes()
            need(len(b)<500000 and sha(b) not in seen,"CORPUS_DUPLICATE_OR_SIZE")
            seen.add(sha(b));obj=json.loads(b)
            # Exact canonical JSON content; no generated task labels or mixed-doc windows.
            s=json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)
            t=torch.tensor(ByteTokenizer.encode(s,bos=True,eos=True),dtype=torch.long)
            need(len(t)>CTX+1,"DOCUMENT_TOO_SHORT")
            docs[group].append(t);pins[path]={"source_sha256":sha(b),"canonical_sha256":sha(s.encode()),"tokens":len(t),"split":group}
    def batches(group,seed,n):
        r=random.Random(seed);d=docs[group]
        for _ in range(n):
            samples=[]
            for __ in range(BATCH):
                t=d[r.randrange(len(d))];i=r.randrange(len(t)-CTX)
                samples.append(t[i:i+CTX+1])
            z=torch.stack(samples);yield z[:,:-1],z[:,1:]
    base,_=load_checkpoint(a.parent,expected_sha256=ps)
    need(base.config.vocab_size==258 and base.config.context_length>=CTX,"BYTE_MODEL")
    plan={"schema":"janus.json.conv_attention.r1.plan","parent_sha256":ps,"docs":pins,"seeds":list(SEEDS),"steps":STEPS,"batch":BATCH,"context":CTX,
          "scope":"historical real documents, family-separated by selected files; incumbent training overlap unknown; no fresh blind claim",
          "controls":["frozen_parent","pointwise_equal_parameter","causal_conv_3_7"],"retention":"anchor document NLL diagnostic only; no production skill attestation"}
    write(a.out/"plan.json",plan)
    def evaluate(m,group):
        m.eval();total=correct=n=struct_loss=struct_n=0
        with torch.no_grad():
            for x,y in batches(group,9831,32):
                z,_=m(x);l=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction="none")
                total+=float(l.sum());n+=y.numel();correct+=int((z.argmax(-1)==y).sum())
                # Byte class, not parsed syntax; punctuation can occur inside strings.
                mask=torch.zeros_like(y,dtype=torch.bool)
                for v in b'{}[]:,':mask|=y==v
                struct_loss+=float(l[mask.flatten()].sum());struct_n+=int(mask.sum())
        return {"nll":total/n,"accuracy":correct/n,"punctuation_byte_nll":struct_loss/struct_n if struct_n else None,"tokens":n}
    parent={g:evaluate(base,g) for g in ("held","anchor")}
    rows=[]
    for seed in SEEDS:
        for local in (False,True):
            torch.manual_seed(seed)
            b,_=load_checkpoint(a.parent,expected_sha256=ps);m=JsonAttentionCandidate(b,local=local)
            # Zero residual must preserve exact incumbent predictions.
            x,y=next(batches("held",441,1));m.eval()
            with torch.no_grad():
                z,_=m(x);p,_=b(x);need(torch.equal(z,p),"ZERO_ADAPTER_IDENTITY")
            params=list(m.adapter.parameters());opt=torch.optim.AdamW(params,lr=.001)
            before={k:v.detach().clone() for k,v in b.state_dict().items()}
            start=time.process_time();losses=[]
            for i,(x,y) in enumerate(batches("train",seed,STEPS),1):
                m.train();z,l=m(x,y);losses.append(maat_guarded_step(m,opt,z,l,i))
            cpu=time.process_time()-start
            need(all(torch.equal(v,b.state_dict()[k]) for k,v in before.items()),"BACKBONE_MUTATION")
            m.eval();x,_=next(batches("held",442,1))
            with torch.no_grad():
                z,_=m(x);q=x.clone();q[:,32:]=q[:,32:].flip(1);w,_=m(q)
                need(torch.allclose(z[:,:32],w[:,:32],atol=1e-6,rtol=1e-6),"FUTURE_TOKEN_LEAK")
            mode="conv" if local else "pointwise"
            dest=a.out/f"{seed}-{mode}.pt"
            torch.save({"schema":"janus.json.conv_attention.adapter.research.v1","parent_sha256":ps,"local":local,"adapter_state":m.adapter.state_dict()},dest)
            row={"seed":seed,"mode":mode,"steps":STEPS,"trainable_parameters":sum(p.numel() for p in params),"training_tokens":STEPS*BATCH*CTX,"cpu_seconds":cpu,
                 "first_loss":losses[0],"last_loss":losses[-1],"held":evaluate(m,"held"),"anchor":evaluate(m,"anchor"),"backbone_unchanged":True,"causal_prefix_check":True,"adapter_sha256":sha(dest.read_bytes())}
            rows.append(row);print("JSON_CONV_ARM",json.dumps(row),flush=True)
    report={"schema":"janus.json.conv_attention.r1.result","parent":parent,"rows":rows,"plan_sha256":sha((a.out/"plan.json").read_bytes()),
            "status":"RESEARCH_ONLY__INDEPENDENT_EXAM_REQUIRED","production_admission":False,"gs_delta":0,"paid_api_calls":0}
    write(a.out/"result.json",report);print("JSON_CONV_RESULT",json.dumps(report),flush=True)
if __name__=="__main__":main()
