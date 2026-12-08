"""Game-style contextual NMT pilot. No external model inference or answer lookup."""
import argparse, hashlib, json, pathlib, random, time
import torch
from torch import nn
import torch.nn.functional as F
from janus_model.model import ByteTokenizer as BT
from janus_model.train_registry import load_checkpoint

BASE="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
SEED=20261208
STEPS=360
# Source strings deliberately identical for paired contexts. Contexts are natural
# text in the source language, not gold target translations or sense IDs.
# All text authored for this experiment, not copied from games.
FAMILIES=[
("en","ru","bank",["We are by the river.","The boat is near.","Water flows here.","The raft is nearby."],["We handle money.","The clerk counts coins.","Open a savings account.","The teller waits."],
 ["Go to the bank.","Find the bank.","Where is the bank?","Look for the bank."],
 ["Иди к берегу.","Найди берег.","Где берег?","Ищи берег."],["Иди в банк.","Найди банк.","Где банк?","Ищи банк."]),
("en","ru","chest",["The room contains loot.","A treasure is hidden.","The lock is rusty.","The dungeon has gold."],["The healer checks breathing.","The patient is hurt.","The ribs are injured.","A doctor is here."],
 ["Check the chest.","Look at the chest.","Find the chest.","Inspect the chest."],
 ["Проверь сундук.","Посмотри на сундук.","Найди сундук.","Осмотри сундук."],["Проверь грудь.","Посмотри на грудь.","Найди грудь.","Осмотри грудь."]),
("ru","en","ключ",["Дверь заперта.","Замок не открыт.","Нужно открыть сундук.","Ворота закрыты."],["Вода бьёт из земли.","Рядом ручей.","В лесу есть родник.","Путник хочет пить."],
 ["Найди ключ.","Где ключ?","Покажи ключ.","Ищи ключ."],
 ["Find the key.","Where is the key?","Show the key.","Look for the key."],["Find the spring.","Where is the spring?","Show the spring.","Look for the spring."]),
("ru","en","лук",["Лучник готовится стрелять.","Есть стрелы и мишень.","Охотник несёт оружие.","Стрелок ждёт."],["Повар готовит суп.","На кухне овощи.","Нужен салат.","Купец продаёт еду."],
 ["Возьми лук.","Найди лук.","Где лук?","Покажи лук."],
 ["Take the bow.","Find the bow.","Where is the bow?","Show the bow."],["Take the onion.","Find the onion.","Where is the onion?","Show the onion."])]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,o):p.write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
def dataset():
    train=[];test=[]
    # Train sees each context phrase and each target construction separately;
    # a checkerboard partition withholds particular context/utterance combinations.
    for f,(sl,tl,word,c0,c1,lines,t0,t1) in enumerate(FAMILIES):
        for i in range(4):
            for j in range(4):
                dest=test if (i+j)%4==3 else train
                for sense,contexts,targets in ((0,c0,t0),(1,c1,t1)):
                    dest.append({"family":word,"source_lang":sl,"target_lang":tl,"source":lines[j],
                    "context":contexts[i],"opposite_context":(c1 if sense==0 else c0)[i],
                    "target":targets[j],"opposite_target":(t1 if sense==0 else t0)[j],
                    "pair":f"{f}:{i}:{j}","sense":sense})
    return train,test
def source(r,mode="context"):
    ctx=r["context"] if mode=="context" else r["opposite_context"] if mode=="flip" else ""
    return r["target_lang"]+"\n"+ctx+"\n"+r["source"]
def pack(seq):
    ids=[BT.encode(x,bos=True,eos=True) for x in seq]; n=max(map(len,ids))
    return torch.tensor([s+[0]*(n-len(s)) for s in ids]),torch.tensor([len(s) for s in ids])
class NMT(nn.Module):
    def __init__(self,initial):
        super().__init__(); d=initial.shape[1]; h=96
        self.emb=nn.Embedding.from_pretrained(initial.detach().clone(),freeze=True)
        self.encoder=nn.GRU(d,h,batch_first=True,bidirectional=True)
        self.init=nn.Linear(h*2,h)
        self.decoder=nn.GRUCell(d+h*2,h)
        self.query=nn.Linear(h,h*2,bias=False)
        self.output=nn.Linear(h*3,258)
    def encode(self,x,lengths):
        packed=nn.utils.rnn.pack_padded_sequence(self.emb(x),lengths.cpu(),batch_first=True,enforce_sorted=False)
        v,h=self.encoder(packed);v,_=nn.utils.rnn.pad_packed_sequence(v,batch_first=True,total_length=x.shape[1])
        mask=torch.arange(x.shape[1])[None,:]<lengths[:,None]
        return v,mask,torch.tanh(self.init(torch.cat([h[0],h[1]],dim=-1)))
    def step(self,t,h,v,mask):
        score=torch.bmm(v,self.query(h).unsqueeze(-1)).squeeze(-1)/v.shape[-1]**.5
        a=score.masked_fill(~mask,-1e9).softmax(-1);ctx=torch.bmm(a.unsqueeze(1),v).squeeze(1)
        h=self.decoder(torch.cat([self.emb(t),ctx],dim=-1),h)
        return self.output(torch.cat([h,ctx],dim=-1)),h
    def forward(self,x,lengths,y):
        v,mask,h=self.encode(x,lengths);z=[]
        for t in y.unbind(1):
            p,h=self.step(t,h,v,mask);z.append(p)
        return torch.stack(z,dim=1)
    @torch.no_grad()
    def generate(self,s):
        x,l=pack([s]);v,mask,h=self.encode(x,l);t=torch.tensor([BT.BOS]);out=[]
        for _ in range(64):
            z,h=self.step(t,h,v,mask);t=z.argmax(-1);n=int(t.item());out.append(n)
            if n==BT.EOS:break
        return BT.decode(out),out
def edit(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1):cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]
def exam(m,rows,mode):
    m.eval();out=[]
    for r in rows:
        actual,raw=m.generate(source(r,mode));target=r["opposite_target"] if mode=="flip" else r["target"]
        out.append({**r,"mode":mode,"actual":actual,"tokens":raw,"correct":actual==target and raw[-1]==BT.EOS,
                    "char_similarity":1-edit(actual,target)/max(len(actual),len(target),1)})
    return out
def stats(rows):
    groups={}
    for r in rows:groups.setdefault(r["pair"],[]).append(r["correct"])
    return {"total":len(rows),"exact":sum(r["correct"] for r in rows),"pair_both":sum(all(v) and len(v)==2 for v in groups.values()),
       "char_similarity":sum(r["char_similarity"] for r in rows)/len(rows),
       "by_direction":{l:{"total":sum(r["source_lang"]==l for r in rows),"exact":sum(r["correct"] and r["source_lang"]==l for r in rows)} for l in ("en","ru")}}
def main(out):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);out.mkdir(parents=True,exist_ok=True)
    ck=pathlib.Path("janus_model/checkpoints/promoted.pt")
    if sha(ck)!=BASE:raise ValueError("parent SHA mismatch")
    parent,_=load_checkpoint(ck,expected_sha256=BASE);parent.eval()
    initial=parent.token.weight.detach().clone()
    train,test=dataset()
    assert len(train)==96 and len(test)==32
    assert not {source(r) for r in train}&{source(r) for r in test}
    contract={"version":"R1","source":"authored game-style paired context","parent_sha256":BASE,"seed":SEED,"steps":STEPS,
      "scope":"unseen combinations of known contexts and sentences; not unseen vocabulary or general translation",
      "train":train,"test":test,"gate":{"min_exact_gain":4,"min_context_pairs":8,"min_flip_exact":16},
      "inference":"target language and raw source/context only; no retrieval, answer templates, external APIs"}
    write(out/"contract.json",contract)
    report={}
    for mode in ("blank","context"):
        torch.manual_seed(SEED);m=NMT(initial);opt=torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=.003)
        rng=random.Random(SEED);trace=[];started=time.monotonic()
        for step in range(STEPS):
            m.train();rows=rng.sample(train,8);x,l=pack([source(r,mode) for r in rows]);y,yl=pack([r["target"] for r in rows])
            target=y[:,1:].clone();target[torch.arange(target.shape[1])[None,:]>=yl[:,None]-1]=-100
            opt.zero_grad();z=m(x,l,y[:,:-1]);loss=F.cross_entropy(z.reshape(-1,258),target.reshape(-1))
            if not torch.isfinite(loss):raise ValueError("nonfinite")
            loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
            trace.append(float(loss.detach()))
        if not torch.equal(m.emb.weight,initial):raise ValueError("protected embedding changed")
        natural=exam(m,test,mode);flipped=exam(m,test,"flip") if mode=="context" else None
        dest=out/f"{mode}.pt";torch.save({"state":m.state_dict(),"base":BASE,"mode":mode,"seed":SEED,"steps":STEPS},dest)
        # Verify durable reload with same predictions.
        restored=NMT(initial);restored.load_state_dict(torch.load(dest,weights_only=True)["state"])
        if exam(restored,test,mode)!=natural:raise ValueError("reload mismatch")
        result={**stats(natural),"checkpoint_sha256":sha(dest),"seconds":time.monotonic()-started,
          "trainable_parameters":sum(p.numel() for p in m.parameters() if p.requires_grad),"flip":stats(flipped) if flipped else None}
        write(out/f"{mode}.json",{"summary":result,"natural":natural,"flipped":flipped,"loss_trace":trace});report[mode]=result
    if sha(ck)!=BASE or not torch.equal(parent.token.weight,initial):raise ValueError("parent changed")
    c=report["context"];b=report["blank"];passed=c["exact"]-b["exact"]>=4 and c["pair_both"]>=8 and c["flip"]["exact"]>=16
    result={"status":"SHADOW_PASS" if passed else "SHADOW_FAIL","results":report,"independent_custody":False,
      "native_core_changed":False,"production_admission":False,"gs_delta":0,"paid_calls":0,"pc_used":False,
      "memory_cache_used_for_exam":False,"limitations":"One seed, tiny authored corpus, no OCR/game process integration, no proven transfer to native speech."}
    write(out/"result.json",result);print(json.dumps(result,ensure_ascii=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=pathlib.Path,required=True);main(p.parse_args().out)
