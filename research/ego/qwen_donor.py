"""R1.4I: local-only direct lexical weight transplant into inherited JANUS.
No inference from a donor at student runtime; source GGUF never modified.
Run from pinned historical native source directory. No production admission.
"""
import argparse, collections, hashlib, io, json, math, pathlib, random, struct, time, zipfile
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, models, pre_tokenizers
import evolution as e

ARCHIVE="22b7209ef3fb4044cbb37b1d40055c66ec983b2931be22a67db4fc5b7d510d43"
PARENTS={1723:"b3eec73523074909330c19596edb324635cedee36642b7fc49b34f488ac416a9",
         1759:"99a874b8d6e8efbcb3e2cafcca5e8237fe9a6c9a424a1b993b12deff42fc7ace"}
QWEN25="Qwen/Qwen2.5-1.5B-Instruct"
QWEN25_REV="989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
G3_ORIGIN="924e6b7a183d91bdf419218e882b2e8bb556bf34"
G3_ADAPTER="55382c144fea189c84725022caf85d09b7ec8f80938dfc5a58bb6e625734389d"

class GGUFDonor:
    def __init__(self,path):
        self.path=pathlib.Path(path)
        self.f=self.path.open("rb")
        f=self.f
        def u(fmt):return struct.unpack("<"+fmt,f.read(struct.calcsize("<"+fmt)))[0]
        def s(keep=True):
            n=u("Q")
            if n>100000000:raise ValueError("string bound")
            if keep:return f.read(n).decode("utf-8",errors="strict")
            f.seek(n,1)
        def val(t,keep=True):
            codes={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
            if t in codes:return u(codes[t])
            if t==8:return s(keep)
            if t==9:
                kind=u("I");n=u("Q")
                if n>1000000:raise ValueError("array bound")
                if keep:return [val(kind) for _ in range(n)]
                if kind in codes:f.seek(n*struct.calcsize("<"+codes[kind]),1)
                else:
                    for _ in range(n):val(kind,False)
                return None
            raise ValueError(t)
        if f.read(4)!=b"GGUF" or u("I")!=3:raise ValueError("GGUF v3 required")
        nt,nk=u("Q"),u("Q");self.meta={}
        if nt>10000 or nk>10000:raise ValueError("header bound")
        for _ in range(nk):
            k=s();t=u("I")
            self.meta[k]=val(t,k in ("tokenizer.ggml.tokens","tokenizer.ggml.merges") or not k.startswith("tokenizer."))
        self.tensors={}
        for _ in range(nt):
            name=s();nd=u("I");dims=[u("Q") for _ in range(nd)];typ=u("I");off=u("Q")
            self.tensors[name]=(dims,typ,off)
        align=self.meta.get("general.alignment",32);self.start=(f.tell()+align-1)//align*align
        f.seek(0);self.header_sha=hashlib.sha256(f.read(self.start)).hexdigest()
        tokens=self.meta["tokenizer.ggml.tokens"]
        vocab={s:i for i,s in enumerate(tokens)}
        # ByteLevel BPE reconstruction, not a claim of identical Qwen regex.
        merges=[tuple(m.split(" ",1)) for m in self.meta["tokenizer.ggml.merges"]]
        self.tk=Tokenizer(models.BPE(vocab,merges))
        self.tk.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=True)
        self.eos=self.meta["tokenizer.ggml.eos_token_id"]
        self.bos=self.meta["tokenizer.ggml.bos_token_id"]
        self.width=self.tensors["token_embd.weight"][0][0]
        self.dim=2*self.width
        self.cache={};self.used={}
        for k in ("token_embd.weight","output.weight"):
            dims,t,off=self.tensors[k]
            if dims!=[self.width,len(tokens)] or t!=8 or self.width%32:raise ValueError("expected Q8_0 matrix")
    def row(self,name,i):
        dims,t,off=self.tensors[name]
        if not 0<=i<dims[1]:raise ValueError("token range")
        blocks=self.width//32;size=blocks*34
        self.f.seek(self.start+off+i*size);raw=self.f.read(size)
        if len(raw)!=size:raise ValueError("truncated tensor")
        self.used[(name,i)]=hashlib.sha256(raw).hexdigest()
        b=np.frombuffer(raw,dtype=np.uint8).reshape(blocks,34)
        scales=b[:,:2].copy().view("<f2").astype(np.float32)
        values=b[:,2:].copy().view(np.int8).astype(np.float32)
        return (scales*values).reshape(-1)
    def vector(self,i):
        if i not in self.cache:
            a=self.row("token_embd.weight",i);b=self.row("output.weight",i)
            self.cache[i]=np.concatenate((a,b))
        return self.cache[i]
    def spans(self,text):
        if not text.isascii():raise ValueError("first experiment ASCII only")
        ids=self.tk.encode(text)
        return list(zip(ids.ids,ids.offsets))
    def info(self):
        return {"family":self.meta["general.architecture"],"size":self.path.stat().st_size,
          "header_sha256":self.header_sha,"tensor_count":len(self.tensors),"hidden":self.width,
          "vocab":len(self.meta["tokenizer.ggml.tokens"]),"rows_read":len(self.cache),
          "raw_row_sha256":{f"{k}:{i}":v for (k,i),v in self.used.items()},
          "full_file_sha256":None,"tokenization":"GGUF vocabulary/merges with ByteLevel pretokenizer; approximate Qwen pretokenizer",
          "local_only":True}

class HFDonor:
    """Pinned Qwen2.5 input/output weight donor. Model loaded only at extraction."""
    def __init__(self,cache_dir):
        from transformers import AutoTokenizer,AutoModelForCausalLM
        self.tk=AutoTokenizer.from_pretrained(QWEN25,revision=QWEN25_REV,trust_remote_code=False,cache_dir=cache_dir,token=False)
        self.model=AutoModelForCausalLM.from_pretrained(QWEN25,revision=QWEN25_REV,trust_remote_code=False,
          use_safetensors=True,torch_dtype=torch.bfloat16,cache_dir=cache_dir,token=False).eval()
        if self.model.config._commit_hash!=QWEN25_REV:raise ValueError("revision mismatch")
        self.a=self.model.get_input_embeddings().weight.detach();self.b=self.model.get_output_embeddings().weight.detach()
        self.width=self.a.shape[1];self.dim=self.width*2;self.cache={}
        self.bos=self.tk.eos_token_id;self.eos=self.tk.eos_token_id
    def spans(self,text):
        r=self.tk(text,add_special_tokens=False,return_offsets_mapping=True)
        return list(zip(r["input_ids"],r["offset_mapping"]))
    def vector(self,i):
        if i not in self.cache:self.cache[i]=torch.cat((self.a[i].float(),self.b[i].float())).numpy().copy()
        return self.cache[i]
    def info(self):
        return {"family":QWEN25,"revision":QWEN25_REV,"hidden":self.width,"rows_read":len(self.cache),
                "g3_adapter_applied":False,"g3_adapter_scope":"q_proj/v_proj only; does not modify donor embedding matrices"}

def prepare(donor,rows,seed):
    # Unlabeled prompts only. Donor rows are preserved exactly in a compact
    # local bank; task supervision cannot alter the bank.
    seq={}
    for row in rows:
        text=row["prompt"];idx=[donor.bos]+[-1]*len(text)
        for token,(a,b) in donor.spans(text):
            if not 0<=a<=b<=len(text):raise ValueError("offset bound")
            for j in range(a,b):idx[j+1]=token
        for j in range(1,len(idx)):
            if idx[j]<0:
                z=donor.spans(text[j-1])
                if not z:raise ValueError("token coverage")
                idx[j]=z[0][0]
        seq[text]=idx
    unique=sorted({i for ids in seq.values() for i in ids})
    bank=np.stack([donor.vector(i) for i in unique]).astype(np.float32)
    if not np.isfinite(bank).all():raise ValueError("nonfinite donor")
    # Matched control uses the same real rows, randomly assigned to other tokens.
    mapping={i:j for j,i in enumerate(unique)}
    seq={k:[mapping[i] for i in v] for k,v in seq.items()}
    gen=np.random.default_rng(seed);permutation=gen.permutation(len(unique))
    return torch.from_numpy(bank),seq,torch.tensor(permutation),unique

class Perception(torch.nn.Module):
    def __init__(self,parent,history,bank,seq,permutation=None):
        super().__init__()
        self.parent=parent
        self.history=history
        for p in parent.parameters():p.requires_grad_(False)
        for p in history.parameters():p.requires_grad_(False)
        self.register_buffer("donor_bank",bank)
        self.seq=seq
        self.register_buffer("permutation",permutation if permutation is not None else torch.arange(len(bank)))
        # Projection is learned, not slicing an incompatible hidden space.
        self.proj=torch.nn.Linear(bank.shape[1],64,bias=False)
        self.enc=torch.nn.GRU(64,48,batch_first=True,bidirectional=True)
        self.attn=torch.nn.Linear(96,8)
        self.digit=torch.nn.Linear(96,10)
        self.intent_attn=torch.nn.Linear(96,1)
        self.intent=torch.nn.Linear(96,2)
        self.rel=torch.nn.Sequential(torch.nn.Linear(80,64),torch.nn.GELU(),torch.nn.Linear(64,2))
        self.route=torch.nn.Sequential(torch.nn.Linear(96,32),torch.nn.GELU(),torch.nn.Linear(32,1))
        self.routing=True
    def perception(self,rows):
        ids=[self.seq[r["prompt"]] for r in rows];lengths=torch.tensor([len(s) for s in ids])
        width=max(map(len,ids));ix=torch.tensor([s+[0]*(width-len(s)) for s in ids])
        z=self.donor_bank[self.permutation[ix]]
        # Scale each source half independently without altering stored weights.
        a,b=z.chunk(2,-1);z=torch.cat((F.normalize(a,dim=-1),F.normalize(b,dim=-1)),-1)
        z=self.proj(z)*8
        packed=torch.nn.utils.rnn.pack_padded_sequence(z,lengths.cpu(),batch_first=True,enforce_sorted=False)
        h,_=self.enc(packed);h,_=torch.nn.utils.rnn.pad_packed_sequence(h,batch_first=True,total_length=width)
        mask=torch.arange(width)[None,:]<lengths[:,None]
        roles=self.attn(h).transpose(1,2).masked_fill(~mask[:,None,:],-1e4)
        slots=roles.softmax(-1)@h
        digits=self.digit(slots)
        rel=self.rel(digits.softmax(-1).flatten(1))
        ia=self.intent_attn(h).squeeze(-1).masked_fill(~mask,-1e4).softmax(-1)
        pooled=(ia[:,:,None]*h).sum(1);intent=self.intent(pooled)
        route=self.route((h*mask[:,:,None]).sum(1)/lengths[:,None]).squeeze(-1)
        bind=self.history.binding(torch.cat((rel.softmax(-1),intent.softmax(-1)),-1))
        ctx=self.history.causal_bridge(bind.softmax(-1))
        gate=(route>=0).float() if self.routing else torch.ones_like(route)
        return torch.cat((ctx,gate[:,None]),-1),roles,digits,rel,intent,bind,route
    def train_batch(self,rows):
        ctx,roles,digits,rel,intent,bind,route=self.perception(rows)
        answers=[e.ByteTokenizer.encode(r["answer"],eos=True) for r in rows];w=max(map(len,answers))
        ds=torch.tensor([[e.ByteTokenizer.BOS]+a[:-1]+[0]*(w-len(a)) for a in answers])
        target=torch.tensor([a+[-100]*(w-len(a)) for a in answers])
        seq=[e.ByteTokenizer.encode(r["prompt"],bos=True)+a[:-1] for r,a in zip(rows,answers)]
        width=max(map(len,seq));full=torch.tensor([s+[0]*(width-len(s)) for s in seq])
        lengths=torch.tensor([len(e.ByteTokenizer.encode(r["prompt"],bos=True)) for r in rows])
        with torch.no_grad():
            raw,_=self.parent(full);de=self.parent.token(ds)
            idx=(lengths[:,None]-1+torch.arange(w)[None,:]).clamp(max=width-1)
            base=raw[torch.arange(len(rows))[:,None],idx]
        logits=base+self.history.decode(de,ctx)
        d,r,q=e.diagnostic_labels(rows);y=e.causal_labels(rows)
        p=torch.tensor([row["positions"] for row in rows])
        loss=F.cross_entropy(logits.reshape(-1,258),target.reshape(-1))
        aux=F.cross_entropy(roles.reshape(-1,roles.shape[-1]),p.flatten())+F.cross_entropy(digits.reshape(-1,10),d.flatten())+F.cross_entropy(rel,r)+F.cross_entropy(intent,q)+F.cross_entropy(bind,y)
        return loss,aux,route
    @torch.no_grad()
    def exam(self,rows):
        self.eval();results=[];heads=collections.Counter()
        for off in range(0,len(rows),16):
            group=rows[off:off+16]
            ctx,roles,digits,rel,intent,bind,route=self.perception(group)
            d,r,q=e.diagnostic_labels(group);y=e.causal_labels(group)
            heads.update({"relation":int((rel.argmax(-1)==r).sum()),"intent":int((intent.argmax(-1)==q).sum()),
                "binding":int((bind.argmax(-1)==y).sum()),"route":int((route>=0).sum()),
                "all_digits":int((digits.argmax(-1)==d).all(-1).sum()),"rows":len(group)})
            prefixes=[e.ByteTokenizer.encode(row["prompt"],bos=True) for row in group]
            generated=[[] for _ in group];done=[False]*len(group)
            for _ in range(8):
                full=[p+g for p,g in zip(prefixes,generated)];lens=torch.tensor([len(s) for s in full]);w=max(map(len,full))
                fx=torch.tensor([s+[0]*(w-len(s)) for s in full]);raw,_=self.parent(fx)
                ds=[[e.ByteTokenizer.BOS]+g for g in generated];dl=torch.tensor([len(s) for s in ds]);dw=max(map(len,ds))
                dx=torch.tensor([s+[0]*(dw-len(s)) for s in ds]);delta=self.history.decode(self.parent.token(dx),ctx)
                nxt=(raw[torch.arange(len(group)),lens-1]+delta[torch.arange(len(group)),dl-1]).argmax(-1)
                for i,t in enumerate(nxt.tolist()):
                    if not done[i]:generated[i].append(t);done[i]=t==e.ByteTokenizer.EOS
                if all(done):break
            for row,g,stop in zip(group,generated,done):
                actual=e.ByteTokenizer.decode(g)
                results.append({"prompt":row["prompt"],"expected":row["answer"],"actual":actual,"eos":stop,
                                "correct":stop and actual.strip().lower()==row["answer"].strip()})
        return {"cells":e.pair_stats(results),"heads":dict(heads),"rows":results}

def main():
    p=argparse.ArgumentParser();p.add_argument("--archive",type=pathlib.Path,required=True)
    p.add_argument("--gguf",type=pathlib.Path);p.add_argument("--qwen25",action="store_true")
    p.add_argument("--cache-dir",type=pathlib.Path);p.add_argument("--out",type=pathlib.Path,required=True)
    p.add_argument("--steps",type=int,default=160);p.add_argument("--threads",type=int,default=3)
    a=p.parse_args()
    if bool(a.gguf)==a.qwen25 or not 1<=a.steps<=240 or not 1<=a.threads<=4:raise ValueError("bounded arguments")
    torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True)
    a.out.mkdir(parents=True,exist_ok=False)
    if e.sha(a.archive)!=ARCHIVE:raise ValueError("predecessor archive mismatch")
    with zipfile.ZipFile(a.archive) as z:
        old=json.loads(z.read("contract.json"))
        if old["version"]!="R1.4H":raise ValueError("wrong history")
        inherited={}
        for seed,digest in PARENTS.items():
            raw=z.read(f"{seed}-causal_transfer.pt")
            if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError("inherited state mismatch")
            inherited[seed]=torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)["state"]
    # New eight-digit domain values are disjoint from E-H four-digit data.
    # This pilot keeps four digits per object and uses previously untouched 0000-0999.
    oldvalues={n for row in old["train"]+old["dev"]+e.flatten(list(old["test"].values())) for n in row["key"]}
    # Use 1000-9999 split from H contract for comparable held cases; H exams
    # are explicitly development here, NOT fresh independent exams.
    train=old["train"];dev=old["dev"];test=old["test"]
    negative_train=[{"prompt":f"Q: Record {r['key'][0]} and {r['key'][1]}. Repeat the two values.\nJANUS:"} for r in train[::4]]
    negatives={k:[{"prompt":f"Q: Values {r['key'][0]} and {r['key'][1]}. List both readings.\nJANUS:"} for r in v[::4]] for k,v in test.items()}
    # A new number-disjoint five-digit pilot; four role slots cannot represent
    # five digits, so do not count it as success. Instead fresh same-length
    # four-digit values exclude all historical E-H values by reconstructing them.
    dummy=(("Q: {a} to {b}. Did it rise?\nJANUS:",1),)
    db=(("Q: {a} to {b}. Did it {word}?\nJANUS:",("fall","rise")),)
    pools=[[n for n in range(1000,7000) if n%5 in rs] for rs in ((0,1,2),(3,),(4,))]+[list(range(7000,10000))]
    erows=[]
    for pool,count,seed in zip(pools,(384,48,64,64),(1701,1703,1705,1707)):erows+=e.genesis_pairs(pool,dummy,count,seed)
    ek={tuple(r["key"]) for r in erows};ev={n for k in ek for n in k}
    lower=[n for n in range(1000,7000) if n not in ev];upper=[n for n in range(7000,10000) if n not in ev]
    frows=[];used=ek
    for pool,count,seed in (([n for n in lower if n%5<3],384,1801),([n for n in lower if n%5==3],32,1803),([n for n in lower if n%5==4],64,1805),(upper,64,1807)):
        rows,used=e.binding_rows(pool,db,count,seed,used);frows+=rows
    fv={n for r in frows for n in r["key"]}|ev
    lower=[n for n in range(1000,7000) if n not in fv];upper=[n for n in range(7000,10000) if n not in fv]
    grows=[];used=set()
    for pool,count,seed in (([n for n in lower if n%5<3],384,1901),([n for n in lower if n%5==3],32,1903),([n for n in lower if n%5==4 and n<4000],64,1905),(upper,64,1907),([n for n in lower if n%5==4 and n>=4000],64,1909)):
        rows,used=e.binding_rows(pool,db,count,seed,used);grows+=rows
    excluded=oldvalues|fv|{n for r in grows for n in r["key"]}
    fresh=[n for n in range(1000,10000) if n not in excluded]
    held=(("Q: Past reading {a}; present reading {b}. Is it {word}?\nJANUS:",("lower","higher")),
          ("Q: Amount changed from {a} to {b}. Did it {word}?\nJANUS:",("diminish","expand")),
          ("Q: Original {a}, final {b}. Did it {word}?\nJANUS:",("shrink","grow")))
    if len(fresh)<100:raise ValueError("too few unseen values")
    fresh_rows,_=e.binding_rows(fresh,held,64,2109,set())
    test={**test,"fresh_values":fresh_rows}
    negatives["fresh_values"]=[{"prompt":f"Q: Values {r['key'][0]} and {r['key'][1]}. List both readings.\nJANUS:"} for r in fresh_rows[::4]]
    donor=GGUFDonor(a.gguf) if a.gguf else HFDonor(a.cache_dir)
    allrows=train+dev+e.flatten(list(test.values()))+negative_train+e.flatten(list(negatives.values()))
    bank,seq,perm,unique=prepare(donor,allrows,2101)
    source=donor.info()
    torch.save({"bank":bank,"token_ids":unique,"source":source},a.out/"donor-bank.pt")
    if a.gguf:donor.f.close()
    else:del donor
    print("DONOR_EXTRACTED "+json.dumps({"rows":len(bank),"dimension":bank.shape[1],"bytes":bank.numel()*4,"source":{k:v for k,v in source.items() if k!="raw_row_sha256"}}),flush=True)
    root=pathlib.Path("janus_model");checkpoint=root/"checkpoints/promoted.pt";anchor=root/"eval/JANUS_ANCHOR_EVAL-v1.txt"
    if e.sha(checkpoint)!=e.WEIGHTS or e.sha(anchor)!=e.ANCHOR:raise ValueError("base mismatch")
    parent,_=e.load_checkpoint(checkpoint,expected_sha256=e.WEIGHTS);parent.eval()
    parent_digest=e.tensor_digest(parent);protected=e.tokens(anchor);anchor_before=e.eval_loss(parent,protected,24,8,1366)
    e.write(a.out/"contract.json",{"version":"R1.4I","archive":ARCHIVE,"parents":PARENTS,"steps":a.steps,"source":source,
       "train":train,"dev":dev,"test":test,"historical_tests_are_development":True,"fresh_value_excluded":len(excluded),
       "arms":["shuffled_donor","direct_donor"],"scope":"lexical weights only; no donor contextual layers; no native production admission"})
    summary=[]
    for seed,state in inherited.items():
        history=e.CausalSpecialist(parent.config.d_model);history.load_state_dict(state,strict=True);history.eval();history.routing=True
        hd=e.tensor_digest(history)
        baseline={k:e.pair_stats(e.genesis_exam(parent,history,v)) for k,v in test.items()}
        for arm in ("shuffled_donor","direct_donor"):
            torch.manual_seed(seed)
            model=Perception(parent,history,bank,seq,perm if arm=="shuffled_donor" else None)
            params=[p for p in model.parameters() if p.requires_grad];opt=torch.optim.AdamW(params,lr=0.002,weight_decay=0)
            rng=random.Random(seed);groups=[train[i:i+4] for i in range(0,len(train),4)]
            trace=[];model.routing=False
            for step in range(a.steps):
                model.train();history.eval();parent.eval();model.routing=False
                rows=e.flatten(rng.sample(groups,4));opt.zero_grad()
                ce,aux,route=model.train_batch(rows)
                neg=model.perception(rng.sample(negative_train,8))[-1]
                routing=F.binary_cross_entropy_with_logits(route,torch.ones_like(route))+F.binary_cross_entropy_with_logits(neg,torch.zeros_like(neg))
                loss=ce+aux+routing
                if not torch.isfinite(loss):raise ValueError("nonfinite")
                loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);opt.step()
                if step+1 in (40,80,a.steps):
                    model.routing=True
                    result=model.exam(dev);result.pop("rows")
                    trace.append({"step":step+1,"loss":float(loss.detach()),"dev":result})
                    print("TRAIN "+json.dumps({"seed":seed,"arm":arm,**trace[-1]}),flush=True)
            model.routing=True;results={k:model.exam(v) for k,v in test.items()}
            with torch.no_grad():fp={k:int((model.perception(v)[-1]>=0).sum()) for k,v in negatives.items()}
            if e.tensor_digest(parent)!=parent_digest or e.tensor_digest(history)!=hd or e.eval_loss(parent,protected,24,8,1366)!=anchor_before:raise ValueError("frozen parent changed")
            name=f"{seed}-{arm}";dest=a.out/(name+".pt")
            # Keep frozen donor bank separate; all necessary learned weights and
            # bank mapping are stored locally for subsequent reproducible runs.
            torch.save({"state":{k:v for k,v in model.state_dict().items() if not k.startswith(("parent.","history.","donor_bank"))},
                        "bank_sha256":e.sha(a.out/"donor-bank.pt"),"inherited_sha":PARENTS[seed],
                        "source":source,"token_mapping":seq,"production_admission":False},dest)
            row={"seed":seed,"arm":arm,"baseline":baseline,"test":{k:{n:x for n,x in v.items() if n!="rows"} for k,v in results.items()},
                 "near_false_positive":fp,"parent_exact":True,"historical_weights_exact":True,"trainable_parameters":sum(p.numel() for p in params),
                 "checkpoint_sha256":e.sha(dest),"trace":trace}
            e.write(a.out/(name+".json"),{"summary":row,"rows":{k:v["rows"] for k,v in results.items()}})
            summary.append(row);print("ARM "+json.dumps(row),flush=True)
    comparisons=[]
    for seed in inherited:
        c,b=[r for r in summary if r["seed"]==seed]
        gains={k:b["test"][k]["cells"]["correct"]-c["test"][k]["cells"]["correct"] for k in test}
        comparisons.append({"seed":seed,"gains":gains,"fresh_gain":gains["fresh_values"]})
    result={"version":"R1.4I","status":"PILOT_COMPLETE_HOME_HOLD","donor":{k:v for k,v in source.items() if k!="raw_row_sha256"},
            "bank_sha256":e.sha(a.out/"donor-bank.pt"),"parent_exact":True,"runs":summary,"comparisons":comparisons,
            "native_admission":False,"independent_custody":False,"new_score":None,"paid_model_calls":0}
    e.write(a.out/"result.json",result);print("RESULT "+json.dumps(result),flush=True)
if __name__=="__main__":main()
