"""R4.6: learned dynamic receptors, two-dimensional working state.
Fixed synthetic field vocabulary; positions are never supplied to the model.
No production promotion or claim of general language reasoning.
"""
import argparse
import json
import random
from pathlib import Path
import torch
from torch import nn
from janus_model.model import ByteTokenizer
from janus_model.checkpoint_admission import PROMOTED,sha256_file
from janus_model.train_registry import load_checkpoint
from janus_model.cognitive_innervation_r2 import seal

def pages(seed,n,heldout=False):
    rng=random.Random(seed)
    return [{"address":f"{'LEFT_HRAIN' if i%2==0 else 'RIGHT_INAIHR'}:{i}",
             "update":[rng.randrange(2),rng.randrange(2)],"layout":rng.randrange(2**31),"heldout":heldout} for i in range(n)]

def render(state,page):
    rng=random.Random(page["layout"])
    values=dict(zip("ABXY",list(state)+page["update"]))
    values.update({k:rng.randrange(2) for k in "CD"})
    fields=list(values);rng.shuffle(fields)
    # Same field vocabulary, new separators and filler layout on heldout.
    sep=rng.choice(("|","/")) if page["heldout"] else rng.choice((";",","))
    alphabet="abcdefghijklmnop"
    chunks=[];spans=[]
    pos=1 # BOS
    for key in fields:
        filler="".join(rng.choice(alphabet) for _ in range(rng.randrange(1,10)))
        part=filler+sep+key+"="+str(values[key])+sep
        if key in "ABXY":
            at=pos+len(filler)+1
            spans.extend(range(at,at+3))
        chunks.append(part);pos+=len(part)
    text="".join(chunks)
    return ByteTokenizer.encode(text,bos=True),spans

class DynamicHead(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.local=nn.Conv1d(2*d,96,5,padding=2)
        self.score=nn.Conv1d(96,6,1)
        self.read=nn.Sequential(nn.Linear(96*6,128),nn.GELU(),nn.Linear(128,2))
    def forward(self,x,mask):
        f=nn.functional.gelu(self.local(x.transpose(1,2)))
        a=self.score(f).masked_fill(~mask[:,None,:],-1e9).softmax(-1)
        pooled=torch.einsum("bht,bct->bhc",a,f).flatten(1)
        return self.read(pooled),a

@torch.no_grad()
def receptors(model,items):
    n=max(len(x) for x in items)
    if n>model.config.context_length:raise ValueError("WINDOW")
    ids=torch.full((len(items),n),ByteTokenizer.EOS,dtype=torch.long)
    mask=torch.zeros_like(ids,dtype=torch.bool)
    for i,x in enumerate(items):
        ids[i,:len(x)]=torch.tensor(x);mask[i,:len(x)]=True
    data={};hooks=[]
    for key,layer in (("embedding",model.token),("context",model.norm)):
        def hook(_m,_i,out,key=key):data[key]=out.detach().clone()
        hooks.append(layer.register_forward_hook(hook))
    try:model(ids)
    finally:
        for h in hooks:h.remove()
    if set(data)!={"embedding","context"}:raise ValueError("RECEPTORS")
    # Padding carries no learned input and cannot contaminate convolution.
    emb=nn.functional.layer_norm(data["embedding"],(model.config.d_model,))
    ctx=data["context"]
    x=torch.cat((emb,ctx),-1)*mask[:,:,None]
    if not torch.isfinite(x).all():raise ValueError("NONFINITE")
    return x,mask

def dataset(model,seed,count,heldout=False):
    rng=random.Random(seed);items=[];targets=[];cost=0
    for i in range(count):
        p=pages(seed+i,1,heldout)[0]
        state=[rng.randrange(2),rng.randrange(2)]
        ids,_=render(state,p);items.append(ids)
        targets.append([a^b for a,b in zip(state,p["update"])])
    n=max(len(x) for x in items)
    x=[];m=[]
    for start in range(0,count,32):
        # Pad globally so training tensors have consistent shape.
        batch=items[start:start+32]
        z,mask=receptors(model,batch)
        cost+=len(batch)*z.shape[1]**2
        x.append(nn.functional.pad(z,(0,0,0,n-z.shape[1])))
        m.append(nn.functional.pad(mask,(0,n-mask.shape[1])))
    return torch.cat(x),torch.cat(m),torch.tensor(targets,dtype=torch.float32),cost

def train(model):
    x,m,y,cost=dataset(model,1100000,1536)
    torch.manual_seed(601)
    head=DynamicHead(model.config.d_model)
    opt=torch.optim.AdamW(head.parameters(),lr=.002)
    g=torch.Generator().manual_seed(602)
    for _ in range(80):
        for idx in torch.randperm(len(y),generator=g).split(64):
            opt.zero_grad(set_to_none=True)
            logits,_=head(x[idx],m[idx])
            loss=nn.functional.binary_cross_entropy_with_logits(logits,y[idx])
            loss.backward();opt.step()
    head.eval()
    with torch.no_grad():
        logits,_=head(x,m)
        acc=float(((logits>=0)==y.bool()).all(1).float().mean())
    return head,{"examples":len(y),"joint_accuracy":acc,"native_forward_calls":len(y),"padded_attention_pairs_upper_bound":cost}

def truth(ps):
    state=[0,0]
    for p in ps:state=[a^b for a,b in zip(state,p["update"])]
    return state

@torch.no_grad()
def walk(model,head,ps,mode):
    state=[0,0];rows=[];cost=0;calls=0;read=0;max_page=0;loc_hits=loc_total=0
    for p in ps:
        input_state=[0,0] if mode=="NO_STATE" else state
        ids,spans=render(input_state,p)
        read+=len(ids)-1;max_page=max(max_page,len(ids))
        if mode=="EXACT":
            next_state=[a^b for a,b in zip(input_state,p["update"])]
            peaks=[];confidence=[]
        else:
            x,mask=receptors(model,[ids])
            logits,att=head(x,mask)
            next_state=(logits[0]>=0).int().tolist()
            peaks=att[0].argmax(-1).tolist()
            confidence=(logits[0].abs().sigmoid()).tolist()
            loc_hits+=sum(j in spans for j in peaks);loc_total+=len(peaks)
            calls+=1;cost+=len(ids)**2
        rows.append({"address":p["address"],"page_sha256":seal(p),"before":input_state,"after":next_state,
                     "attention_peaks":peaks,"confidence_proxy":confidence,"input_tokens":len(ids)})
        state=next_state
    return {"state":state,"rows":rows,"calls":calls,"cost":cost,"input_bytes":read,"max_page_tokens":max_page,
            "receptor_peaks_on_labeled_fields":loc_hits,"receptor_peaks_total":loc_total}

def evaluate(model,head):
    scores={};journal=[];tip=None
    for layout in ("IN_DOMAIN","NEW_SEPARATORS"):
        lengths={}
        for n in (4,8,16,32):
            modes={k:{"tasks":0,"correct":0,"pairs_correct":0,"calls":0,"cost":0,"input_bytes":0,"max_page_tokens":0,
                      "receptor_peaks_on_labeled_fields":0,"receptor_peaks_total":0} for k in ("DYNAMIC","NO_STATE","EXACT")}
            for i in range(8):
                a=pages(1200000+n*1000+i+(100000 if layout=="NEW_SEPARATORS" else 0),n,layout=="NEW_SEPARATORS")
                b=[{**p,"update":list(p["update"])} for p in a]
                changed=i%(n-1);b[changed]["update"][i%2]^=1
                assert a[-1]==b[-1] and truth(a)!=truth(b)
                for mode,c in modes.items():
                    oks=[]
                    for side,ps in enumerate((a,b)):
                        r=walk(model,head,ps,mode);ok=r["state"]==truth(ps);oks.append(ok)
                        c["tasks"]+=1;c["correct"]+=int(ok)
                        for k in ("calls","cost","input_bytes","receptor_peaks_on_labeled_fields","receptor_peaks_total"):c[k]+=r[k]
                        c["max_page_tokens"]=max(c["max_page_tokens"],r["max_page_tokens"])
                        row={"layout":layout,"length":n,"pair":i,"side":side,"mode":mode,"expected":truth(ps),
                             "result":r,"parent":tip}
                        row["sha256"]=seal(row);tip=row["sha256"];journal.append(row)
                    c["pairs_correct"]+=int(all(oks))
            lengths[str(n)]=modes
        scores[layout]=lengths
    return scores,journal

def main(out):
    torch.set_num_threads(2)
    ck=sha256_file(PROMOTED);model,_=load_checkpoint(PROMOTED,expected_sha256=ck);model.eval()
    for p in model.parameters():p.requires_grad_(False)
    head,tr=train(model);scores,journal=evaluate(model,head)
    out.mkdir(parents=True,exist_ok=False)
    hp=out/"dynamic-head.pt";torch.save({"state_dict":head.state_dict(),"checkpoint":ck},hp)
    vcs=0
    for n in (4,8,16,32):
        if all(g[str(n)]["DYNAMIC"]["correct"]>=15 and g[str(n)]["DYNAMIC"]["pairs_correct"]>=7 for g in scores.values()):vcs=n
        else:break
    if sha256_file(PROMOTED)!=ck:raise ValueError("PARENT_DRIFT")
    r={"schema":"janus.semantic_generalization.r46","status":"CONTROLLED_DYNAMIC_RECEPTOR_EXAM","checkpoint":ck,
       "head_sha256":sha256_file(hp),"training":tr,"scores":scores,"candidate_vcs_pages":vcs,
       "physical_context":model.config.context_length,"state_bits":2,"fixed_receptor_positions":False,
       "fixed_field_vocabulary":True,"synthetic_tasks":True,"real_graph_reasoning":False,"durable_nimb":False,
       "production_admitted":False,"cross_runner_retest":False,"paid_provider_calls":0,"journal_tip":journal[-1]["sha256"]}
    r["sha256"]=seal(r)
    (out/"receipt.json").write_text(json.dumps(r,indent=2,sort_keys=True))
    (out/"journal.json").write_text(json.dumps(journal,indent=2,sort_keys=True))
    print(json.dumps(r,sort_keys=True))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);main(p.parse_args().out)
