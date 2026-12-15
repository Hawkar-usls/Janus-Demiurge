"""R1C.1/2 response-only neural copy acquisition; no production weight output."""
import argparse,copy,hashlib,json,random,time,math,statistics
from collections import Counter
from pathlib import Path
import torch
import torch.nn.functional as F
from janus_model.model import ByteTokenizer
from janus_model.train_registry import load_checkpoint,sha256_file,eval_loss
from janus_model.memory_cortex_growth import sealed,write_json

PIN="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
KNOWN="ABCDEFGHIJKLM01234"
UNKNOWN="NOPQRSTUVWXYZ56789"
GROUPS=("familiar_single","new_combinations","unfamiliar_characters","new_template")
def require(ok,msg):
    if not ok:raise ValueError(msg)
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()
def tensors(model):
    result={}
    for name,v in model.state_dict().items():
        t=v.detach().cpu().contiguous()
        result[name]=hashlib.sha256(bytes(t.reshape(-1).view(torch.uint8).tolist())).hexdigest()
    return result
def prompt(key,value,template):
    if template==0:return f"Q:copy {key}\nC:{key}="+(value or "")+"\nJANUS:"
    if template==1:return f"Q:value of {key}?\nC:{key}: "+(value or "")+"\nJANUS:"
    if template==2:return f"C:{key}="+(value or "")+f"\nQ:repeat {key}\nJANUS:"
    if template==3:return f"Q:read {key}\nC:[{key}] "+(value or "")+"\nJANUS:"
    raise ValueError("template")
def make_data():
    rng=random.Random(12601);train=[];used=set()
    for i in range(48):
        train.append((f"t{i:03d}",KNOWN[i%len(KNOWN)],i%2))
    def unique(alphabet,rng,used):
        while True:
            s="".join(rng.choice(alphabet) for _ in range(rng.randint(2,5)))
            if s not in used:used.add(s);return s
    for i in range(336):train.append((f"t{i+48:03d}",unique(KNOWN,rng,used),i%2))
    test_rng=random.Random(12603);pairs=[]
    for group in GROUPS:
        for i in range(12):
            if group=="familiar_single":v,z=test_rng.sample(KNOWN,2)
            elif group=="unfamiliar_characters":
                v,z=test_rng.sample(UNKNOWN,2) if i<6 else (unique(UNKNOWN,test_rng,used),unique(UNKNOWN,test_rng,used))
            else:v,z=unique(KNOWN,test_rng,used),unique(KNOWN,test_rng,used)
            pairs.append({"id":f"{group}:{i}","group":group,"key":f"e{len(pairs):03d}","values":[v,z],"template":2+i%2 if group=="new_template" else i%2})
    seq_train={v for _,v,_ in train if len(v)>1}
    seq_test=[v for p in pairs for v in p["values"] if len(v)>1]
    require(not seq_train.intersection(seq_test) and len(set(seq_test))==len(seq_test),"VALUE_LEAK")
    require(not {x[0] for x in train}&{p["key"] for p in pairs},"KEY_LEAK")
    return train,pairs
def batch(rows):
    full=[];masks=[]
    for key,v,fmt in rows:
        prefix=ByteTokenizer.encode(prompt(key,v,fmt),bos=True)
        all_ids=prefix+ByteTokenizer.encode(v,eos=True)
        require(len(all_ids)<=128,"CONTEXT")
        full.append(all_ids[:-1]);masks.append([-100]*(len(prefix)-1)+all_ids[len(prefix):])
    n=max(map(len,full))
    x=torch.tensor([v+[0]*(n-len(v)) for v in full],dtype=torch.long)
    y=torch.tensor([v+[-100]*(n-len(v)) for v in masks],dtype=torch.long)
    require(x.shape==y.shape,"MASK")
    return x,y
def train_arm(parent,rows,mode):
    model=copy.deepcopy(parent)
    for name,p in model.named_parameters():p.requires_grad_(mode=="full" or name.startswith("blocks.layers.1.") or name.startswith("norm."))
    params=[p for p in model.parameters() if p.requires_grad]
    count=sum(p.numel() for p in params);require(count>0,"NO_TRAINABLE")
    opt=torch.optim.AdamW(params,lr=.0003,weight_decay=.01)
    rng=random.Random(12602);torch.manual_seed(12602);model.train()
    start=time.perf_counter();cpu=time.process_time();losses=[]
    for step in range(240):
        x,y=batch([rows[rng.randrange(len(rows))] for _ in range(16)])
        logits,_=model(x);loss=F.cross_entropy(logits.reshape(-1,258),y.reshape(-1),ignore_index=-100)
        require(bool(torch.isfinite(loss)),"NONFINITE_LOSS")
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True);opt.step()
        losses.append(float(loss.item()))
    model.eval()
    return model,{"steps":240,"trainable_parameters":count,"seconds":time.perf_counter()-start,"cpu_seconds":time.process_time()-cpu,"first20_loss":statistics.mean(losses[:20]),"last20_loss":statistics.mean(losses[-20:]),"trainable_names":[n for n,p in model.named_parameters() if p.requires_grad]}
@torch.no_grad()
def generate(model,p):
    ids=torch.tensor([ByteTokenizer.encode(p,bos=True)],dtype=torch.long);out=[];eos=False;calls=0
    for _ in range(16):
        logits,_=model(ids[:,-128:]);require(bool(torch.isfinite(logits[0,-1]).all()),"NONFINITE_LOGITS")
        nxt=int(logits[0,-1].argmax());calls+=1
        if nxt==257:eos=True;break
        out.append(nxt);ids=torch.cat((ids,torch.tensor([[nxt]],dtype=torch.long)),dim=1)
    raw=ByteTokenizer.decode(out)
    return raw,eos,calls,digest(out),all(t<256 for t in out)
def exam(model,pairs):
    rows=[];start=time.perf_counter();cpu=time.process_time()
    for p in pairs:
        for mode,val in zip(("present","swapped","absent"),p["values"]+[None]):
            raw,eos,calls,h,valid=generate(model,prompt(p["key"],val,p["template"]))
            rows.append({"id":p["id"],"group":p["group"],"mode":mode,"exact":val is not None and raw==val and valid,"exact_eos":val is not None and raw==val and eos and valid,"prefix":val is not None and raw.startswith(val),"eos":eos,"calls":calls,"output_hash":h,"absent_matches_value":val is None and raw in p["values"]})
    groups={}
    for group in GROUPS:
        xs=[r for r in rows if r["group"]==group];active=[r for r in xs if r["mode"]!="absent"]
        groups[group]={"n":len(active),"exact":sum(r["exact"] for r in active),"exact_eos":sum(r["exact_eos"] for r in active),"prefix":sum(r["prefix"] for r in active),"paired":sum(all(r["exact"] for r in active if r["id"]==p["id"]) for p in pairs if p["group"]==group),"absent_matches_value":sum(r["absent_matches_value"] for r in xs),"eos":sum(r["eos"] for r in xs)}
    return {"groups":groups,"rows":rows,"forward_calls":sum(r["calls"] for r in rows),"seconds":time.perf_counter()-start,"cpu_seconds":time.process_time()-cpu}
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--checkpoint",type=Path,required=True);ap.add_argument("--anchor",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(12602)
    parent,_=load_checkpoint(a.checkpoint,expected_sha256=PIN);parent.eval();require(parent.config.context_length==128,"CONTEXT")
    original=tensors(parent);train,pairs=make_data();data_hash=digest({"train":train,"pairs":pairs})
    # Anchor is never fed to the optimizer.
    stream=torch.tensor(ByteTokenizer.encode(a.anchor.read_text(encoding="utf-8"),bos=True,eos=True),dtype=torch.long)
    with torch.no_grad():base_loss=eval_loss(parent,stream,24,8,1366)
    results={"parent":{"exam":exam(parent,pairs),"anchor_loss":base_loss,"training":None}}
    for mode in ("full","restricted"):
        m,receipt=train_arm(parent,train,mode);after=tensors(m)
        changed=[k for k in original if original[k]!=after[k]]
        if mode=="restricted":
            require(all(k.startswith("blocks.layers.1.") or k.startswith("norm.") for k in changed),"PROTECTED_PARAMETER_CHANGED")
        require(bool(changed),"NO_UPDATE")
        with torch.no_grad():loss=eval_loss(m,stream,24,8,1366)
        ex=exam(m,pairs);delta=loss/base_loss-1
        gates={g:ex["groups"][g]["exact"]>=20 and ex["groups"][g]["paired"]>=10 for g in GROUPS[:2]}
        gates["anchor_retention"]=delta<=.01
        results[mode]={"training":receipt,"changed_tensors":changed,"anchor_loss":loss,"anchor_relative_delta":delta,"exam":ex,"gates":gates,"candidate_tensor_digest":digest(after)}
        del m
    require(tensors(parent)==original and sha256_file(a.checkpoint)==PIN,"PARENT_MUTATION")
    report={"id":"MEMORY_CORTEX_R1C_1_2","status":"SYNTHETIC_DEVELOPMENT_ONLY__NO_PROMOTION__BLIND_HOLD","checkpoint":PIN,"anchor_sha256":sha256_file(a.anchor),"data_sha256":data_hash,"train_examples":len(train),"exam_pairs":len(pairs),"results":results,"parent_immutable":True,"independent_qa_passed":False,"production_weights_updated":False,"authority_delta":0}
    write_json(a.out,sealed(report))
    summary={**report,"results":{k:{**v,"exam":{x:y for x,y in v["exam"].items() if x!="rows"}} for k,v in results.items()}}
    print("R1C_SUMMARY="+json.dumps(summary,sort_keys=True),flush=True)
if __name__=="__main__":main()
