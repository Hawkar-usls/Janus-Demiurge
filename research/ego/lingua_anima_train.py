"""LINGUA ANIMA R1: matched bidirectional neural translation pilot.
Grammar constructs training and reference rows only. Inference is neural.
No native production integration or external API calls.
"""
import argparse, hashlib, json, pathlib, random
import torch
from torch import nn
import torch.nn.functional as F

def write(p,o):p.write_text(json.dumps(o,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def data(spec):
    gr=spec["grammar"];train=[];test=[]
    for i,(p,rp) in enumerate(gr["pronouns"].items()):
        for j,(v,rv) in enumerate(gr["verbs"].items()):
            for k,(o,ro) in enumerate(gr["objects"].items()):
                dest=test if (i+2*j+3*k)%5==0 else train
                for neg in (False,True):
                    la=" ".join([p]+(["nare"] if neg else [])+[v,o])
                    ru=" ".join([rp]+(["не"] if neg else [])+[rv[i],ro])
                    dest.extend([{"direction":"ru_to_jla","source":"<jla> "+ru,"target":la},
                                 {"direction":"jla_to_ru","source":"<ru> "+la,"target":ru}])
    return train,test

class Translator(nn.Module):
    def __init__(self,n):
        super().__init__();self.emb=nn.Embedding(n,64,padding_idx=0)
        self.enc=nn.GRU(64,96,batch_first=True,bidirectional=True)
        self.init=nn.Linear(192,96)
        self.dec=nn.GRUCell(64+192,96)
        self.q=nn.Linear(96,192,bias=False);self.out=nn.Linear(288,n)
    def encode(self,x,l):
        p=nn.utils.rnn.pack_padded_sequence(self.emb(x),l.cpu(),batch_first=True,enforce_sorted=False)
        v,h=self.enc(p);v,_=nn.utils.rnn.pad_packed_sequence(v,batch_first=True,total_length=x.shape[1])
        return v,torch.arange(x.shape[1])[None,:]<l[:,None],self.init(torch.cat([h[0],h[1]],-1)).tanh()
    def step(self,t,h,v,m):
        a=(v@self.q(h)[:,:,None]).squeeze(-1).masked_fill(~m,-1e4).softmax(-1)
        c=(a[:,None,:]@v).squeeze(1);h=self.dec(torch.cat([self.emb(t),c],-1),h)
        return self.out(torch.cat([h,c],-1)),h
    def forward(self,x,l,d):
        v,m,h=self.encode(x,l);out=[]
        for t in d.unbind(1):
            z,h=self.step(t,h,v,m);out.append(z)
        return torch.stack(out,1)
    @torch.no_grad()
    def generate(self,x,l):
        v,m,h=self.encode(x,l);t=torch.tensor([1]);ids=[]
        for _ in range(10):
            z,h=self.step(t,h,v,m);t=z.argmax(-1);k=int(t.item());ids.append(k)
            if k==2:break
        return ids

def main(out):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True,exist_ok=True)
    specpath=pathlib.Path(__file__).with_name("lingua_anima_r1.json");spec=json.loads(specpath.read_text(encoding="utf8"))
    train,test=data(spec);assert not {r["source"] for r in train}&{r["source"] for r in test}
    vocab=["<pad>","<bos>","<eos>","<unk>"]+sorted({w for r in train for f in ("source","target") for w in r[f].split()})
    ids={w:i for i,w in enumerate(vocab)}
    def enc(s):return [ids.get(w,3) for w in s.split()]
    assert all(3 not in enc(r[f]) for r in test for f in ("source","target"))
    def pack(rows):
        xx=[[1]+enc(r["source"])+[2] for r in rows];yy=[enc(r["target"])+[2] for r in rows]
        l=torch.tensor([len(x) for x in xx]);w=int(l.max());n=max(map(len,yy))
        x=torch.tensor([x+[0]*(w-len(x)) for x in xx]);y=torch.tensor([y+[-100]*(n-len(y)) for y in yy]);d=torch.tensor([[1]+y[:-1]+[0]*(n-len(y)) for y in yy])
        return x,l,d,y
    def exam(m):
        m.eval();raw=[]
        for r in test:
            x=torch.tensor([[1]+enc(r["source"])+[2]]);g=m.generate(x,torch.tensor([x.shape[1]]))
            actual=" ".join(vocab[i] for i in g if i!=2)
            raw.append({**r,"actual":actual,"eos":g[-1]==2,"correct":g[-1]==2 and actual==r["target"]})
        return {d:{"correct":sum(r["correct"] and r["direction"]==d for r in raw),"total":sum(r["direction"]==d for r in raw)} for d in ("ru_to_jla","jla_to_ru")},raw
    write(out/"contract.json",{"spec_sha256":sha(specpath),"train":train,"test":test,"vocab":vocab,"seeds":[81,82],"steps":500,"arms":["aligned","shuffled"],"gate":"both seeds >=85% each direction and >=20 percentage points over shuffled","scope":"held-out combinations of known words, not general speech or unknown vocabulary"})
    results=[]
    for seed in (81,82):
        for arm in ("aligned","shuffled"):
            torch.manual_seed(seed);m=Translator(len(vocab));opt=torch.optim.AdamW(m.parameters(),lr=.003)
            rng=random.Random(seed);pool=[dict(r) for r in train]
            if arm=="shuffled":
                for direction in ("ru_to_jla","jla_to_ru"):
                    group=[r for r in pool if r["direction"]==direction];targets=[r["target"] for r in group];random.Random(seed+1).shuffle(targets)
                    for r,t in zip(group,targets):r["target"]=t
            for step in range(500):
                m.train();x,l,d,y=pack(rng.sample(pool,24));opt.zero_grad();z=m(x,l,d);loss=F.cross_entropy(z.flatten(0,1),y.flatten())
                if not torch.isfinite(loss):raise ValueError("nonfinite")
                loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
            score,raw=exam(m);path=out/f"{seed}-{arm}.pt";torch.save({"state":m.state_dict(),"vocab":vocab,"spec_sha256":sha(specpath),"seed":seed,"arm":arm},path)
            reload=Translator(len(vocab));reload.load_state_dict(torch.load(path,weights_only=True)["state"])
            if exam(reload)!=(score,raw):raise ValueError("reload mismatch")
            result={"seed":seed,"arm":arm,"score":score,"checkpoint_sha256":sha(path),"parameters":sum(p.numel() for p in m.parameters())}
            results.append(result);write(out/f"{seed}-{arm}.json",{"summary":result,"raw":raw})
    gates=[]
    for seed in (81,82):
        a,b=[r["score"] for r in results if r["seed"]==seed]
        gates.append(all(a[k]["correct"]/a[k]["total"]>=.85 and (a[k]["correct"]-b[k]["correct"])/a[k]["total"]>=.20 for k in a))
    result={"status":"SHADOW_PASS" if all(gates) else "SHADOW_FAIL","train":len(train),"test":len(test),"results":results,"gates":gates,"independent_custody":False,"native_weights_updated":False,"production_admission":False,"paid_calls":0,"pc_used":False,"gs_delta":0}
    write(out/"result.json",result);print("LINGUA_ANIMA "+json.dumps(result))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True,type=pathlib.Path);main(p.parse_args().out)
