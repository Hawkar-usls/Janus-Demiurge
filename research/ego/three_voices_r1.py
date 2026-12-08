"""Three Voices R1: verified R2 inheritance, neural role differentiation.
Synthetic semantic binding only; no open-ended native speech claim.
"""
import argparse,hashlib,json,pathlib,random,collections,concurrent.futures,threading,time
import torch
from torch import nn
import torch.nn.functional as F
from lingua_anima_train import Translator,write,sha
from lingua_triforce_r2 import dataset,LANG
PARENTS={83:"9f2f94353c5b5d2b43fd89c87d8fe0525da716ab0d32c2ad49e4353d7465bfaf",84:"6dbc9d428834ed0fffce3851efd9912c65aa907ef7ccbfac8c3f4388251c9ca0"}
ROLES=("father","son","spirit")
EXTRA=["<father>","<son>","<spirit>","<sep>","<ask>"]
def rows(pool,count,seed):
    rng=random.Random(seed);out=[];used=set()
    while len(out)<count:
        a,b=rng.sample(pool,2)
        if a["key"][0]==b["key"][0] or a["key"][1]==5 or b["key"][1]==5:continue
        key=(tuple(a["key"]),tuple(b["key"]))
        if key in used:continue
        used.add(key)
        out.append((a,b))
    return out
def role_rows(pairs):
    out=[]
    for a,b in pairs:
        for selected in (a,b):
            phrase=selected["texts"]["jla"];parts=phrase.split()
            alternate=" ".join([parts[0]]+(parts[2:] if parts[1]=="nare" else ["nare"]+parts[1:]))
            for lang in LANG:
                src=a["texts"][lang]+" <sep> "+b["texts"][lang]+" <ask> "+selected["texts"][lang].split()[0]
                for role,target in zip(ROLES,(phrase,alternate,"elo toravi "+parts[-1])):
                    out.append({"source":"<"+role+"> "+src,"target":target,"role":role,"language":lang,
                                "pair":[a["key"],b["key"]],"selected":selected["key"]})
    return out
class Model(Translator):
    def __init__(self,n):
        super().__init__(n);self.qrole=nn.Linear(192,192,bias=False);nn.init.zeros_(self.qrole.weight)
        self.mix=nn.Linear(288,1);nn.init.zeros_(self.mix.weight);nn.init.constant_(self.mix.bias,3.)
    def prep(self,x,l,ask):
        v,m,h=self.encode(x,l);query=(x==ask).cumsum(1)>0
        query=query&m&(x!=2)&(x!=ask)
        qp=(v*query[:,:,None]).sum(1)/query.sum(1,keepdim=True).clamp_min(1)
        role=query.any(1)[:,None]
        cm=m&(x>6)&(x<self.out.out_features-5)
        return v,m,h,qp,role,cm
    def step2(self,t,h,v,m,qp,role,cm,x):
        logits=(v@(self.q(h)+self.qrole(qp))[:,:,None]).squeeze(-1)
        att=logits.masked_fill(~m,-1e4).softmax(-1)
        c=(att[:,None,:]@v).squeeze(1);h=self.dec(torch.cat([self.emb(t),c],-1),h)
        z=torch.cat([h,c],-1);p=self.out(z).softmax(-1)
        ca=att*cm;ca=ca/ca.sum(1,keepdim=True).clamp_min(1e-9);copy=torch.zeros_like(p).scatter_add(1,x,ca)
        gate=self.mix(z).sigmoid()
        return torch.where(role,gate*p+(1-gate)*copy,p),h
    def forward2(self,x,l,d,ask):
        v,m,h,qp,role,cm=self.prep(x,l,ask);out=[]
        for t in d.unbind(1):
            p,h=self.step2(t,h,v,m,qp,role,cm,x);out.append(p)
        return torch.stack(out,1)
    @torch.no_grad()
    def generate2(self,x,l,ask):
        v,m,h,qp,role,cm=self.prep(x,l,ask);t=torch.tensor([1]);out=[]
        for _ in range(12):
            p,h=self.step2(t,h,v,m,qp,role,cm,x);t=p.argmax(-1);out.append(int(t.item()))
            if out[-1]==2:break
        return out
def main(archive,out):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True,exist_ok=True)
    spec=json.loads(pathlib.Path(__file__).with_name("lingua_anima_r1.json").read_text(encoding="utf8"))
    train,test=dataset(spec);tr=role_rows(rows(train,240,9001));te=role_rows(rows(test,24,9002))
    assert not {r["source"] for r in tr}&{r["source"] for r in te}
    replay=[{"source":"<"+t+"> "+r["texts"][s],"target":r["texts"][t]} for r in train for s in LANG for t in LANG if s!=t]
    retention=[{"source":"<"+t+"> "+r["texts"][s],"target":r["texts"][t]} for r in test for s in LANG for t in LANG if s!=t]
    write(out/"contract.json",{"parents":PARENTS,"train":tr,"test":te,"retention":retention,
         "roles":{"father":"report selected clause","son":"counterfactual negation, not factual assertion","spirit":"propose verification of object"},
         "steps_per_role":300,"shared_control_steps":900,"seeds":[83,84],"gate":"each role >=90% heldout; shared matched compute reported; no retention loss >2pp per role; two seeds; role diversity per scenario >=90%",
         "scope":"closed grammar, new two-clause context combinations; not general language or independent exam"})
    reports=[];contact=[]
    for seed,digest in PARENTS.items():
        matches=list(archive.rglob(f"{seed}-triforce.pt"))
        if len(matches)!=1:raise ValueError("artifact parent missing")
        path=matches[0]
        if sha(path)!=digest:raise ValueError("R2 parent SHA mismatch")
        p=torch.load(path,map_location="cpu",weights_only=True)
        old=p["vocab"];vocab=old+EXTRA;idx={w:i for i,w in enumerate(vocab)}
        def enc(s):return [idx.get(w,3) for w in s.split()]
        def pack(batch):
            xx=[[1]+enc(r["source"])+[2] for r in batch];yy=[enc(r["target"])+[2] for r in batch]
            l=torch.tensor([len(v) for v in xx]);w=max(map(len,xx));n=max(map(len,yy))
            x=torch.tensor([v+[0]*(w-len(v)) for v in xx]);d=torch.tensor([[1]+v[:-1]+[0]*(n-len(v)) for v in yy]);y=torch.tensor([v+[-100]*(n-len(v)) for v in yy])
            return x,l,d,y
        assert all(3 not in enc(r[f]) for r in tr+te+retention for f in ("source","target"))
        def init():
            torch.manual_seed(seed+700);m=Model(len(vocab));s=m.state_dict()
            for k,v in p["state"].items():
                if s[k].shape==v.shape:s[k]=v.clone()
                elif k in ("emb.weight","out.weight","out.bias"):s[k][:len(old)]=v
                else:raise ValueError(k)
            m.load_state_dict(s)
            for k,v in p["state"].items():
                a=m.state_dict()[k];assert torch.equal(a if a.shape==v.shape else a[:len(old)],v)
            return m
        @torch.no_grad()
        def answer(m,source):
            x=torch.tensor([[1]+enc(source)+[2]]);a=m.generate2(x,torch.tensor([x.shape[1]]),idx["<ask>"])
            return " ".join(vocab[t] for t in a if t!=2),a[-1]==2,a
        @torch.no_grad()
        def exam(m,examples):
            m.eval();raw=[]
            for r in examples:
                a,e,t=answer(m,r["source"]);raw.append({**r,"actual":a,"eos":e,"tokens":t,"correct":e and a==r["target"]})
            return {"correct":sum(r["correct"] for r in raw),"total":len(raw)},raw
        baseline,_=exam(init(),retention)
        trained={}
        for arm in ("shared",)+ROLES:
            m=init();opt=torch.optim.AdamW(m.parameters(),lr=.0015);rng=random.Random(seed+701)
            pool=tr if arm=="shared" else [r for r in tr if r["role"]==arm]
            steps=900 if arm=="shared" else 300
            for step in range(steps):
                m.train();x,l,d,y=pack(rng.sample(pool,18)+rng.sample(replay,6))
                opt.zero_grad();z=m.forward2(x,l,d,idx["<ask>"])
                loss=F.nll_loss(z.clamp_min(1e-9).log().flatten(0,1),y.flatten())
                if not torch.isfinite(loss):raise ValueError("nonfinite")
                loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
                if (step+1)%100==0:print("TRAIN",seed,arm,step+1,float(loss.detach()),flush=True)
            ck=out/f"{seed}-{arm}.pt";torch.save({"state":m.state_dict(),"vocab":vocab,"parent_sha256":digest,"role":arm},ck)
            re=init();re.load_state_dict(torch.load(ck,weights_only=True)["state"]);re.eval();trained[arm]=re
            scores={};raw={}
            for role in ROLES if arm=="shared" else (arm,):
                scores[role],raw[role]=exam(re,[r for r in te if r["role"]==role])
            ret,_=exam(re,retention)
            row={"seed":seed,"arm":arm,"role_scores":scores,"retention":ret,"retention_before":baseline,"sha256":sha(ck)}
            reports.append(row);write(out/f"{seed}-{arm}.json",{"summary":row,"raw":raw});print("ARM "+json.dumps(row),flush=True)
        # Actual concurrent inference of three separately trained checkpoints.
        # Render Russian through the immutable R2 parent only; unknown free-text
        # question is not represented by this closed vocabulary and must abstain.
        translator=Translator(len(old));translator.load_state_dict(p["state"]);translator.eval()
        def russian(s):
            ids={w:i for i,w in enumerate(old)}
            x=torch.tensor([[1]+[ids.get(w,3) for w in ("<ru> "+s).split()]+[2]])
            a=translator.generate(x,torch.tensor([x.shape[1]]))
            return " ".join(old[i] for i in a if i!=2),a[-1]==2
        sample=te[:3];barrier=threading.Barrier(3)
        def speak(r):
            barrier.wait();start=time.time_ns();a,e,t=answer(trained[r["role"]],r["source"]);end=time.time_ns()
            return {"role":r["role"],"source":r["source"],"raw_jla":a,"tokens":t,"eos":e,"target":r["target"],
                    "correct":e and a==r["target"],"start_ns":start,"end_ns":end}
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex: rr=list(ex.map(speak,sample))
        for r in rr:r["ru_translation"],r["translation_eos"]=russian(r["raw_jla"])
        contact.append({"seed":seed,"responses":rr,"overlap_ns":max(0,min(r["end_ns"] for r in rr)-max(r["start_ns"] for r in rr)),
                        "free_question":{"text":"Чем твой собственный ответ отличается от ответа двух других голосов?","status":"HOLD_OUT_OF_VOCABULARY","raw_generated":False}})
        assert sha(path)==digest
    gates=[]
    for seed in PARENTS:
        rr=[r for r in reports if r["seed"]==seed and r["arm"]!="shared"]
        ok=all(r["role_scores"][r["arm"]]["correct"]/r["role_scores"][r["arm"]]["total"]>=.9 and r["retention"]["correct"]>=r["retention_before"]["correct"]-.02*r["retention"]["total"] for r in rr)
        # Distinct intended role outputs on identical selected context.
        rows_by_role={}
        for role in ROLES:
            raw=json.loads((out/f"{seed}-{role}.json").read_text(encoding="utf8"))["raw"][role]
            rows_by_role[role]=raw
        n=len(rows_by_role["father"]);distinct=sum(len({rows_by_role[r][i]["actual"] for r in ROLES})==3 for i in range(n))
        gates.append({"seed":seed,"pass":ok and distinct/n>=.9,"three_distinct":distinct,"total":n})
    result={"status":"SHADOW_PASS" if all(g["pass"] for g in gates) else "SHADOW_FAIL","reports":reports,"gates":gates,"contact":contact,
            "parents_exact":True,"r14m_weight_transfer":False,"r14m_architecture_inspired":True,"native_core_changed":False,
            "independent_custody":False,"production_admission":False,"paid_calls":0,"pc_used":False,"gs_delta":0}
    write(out/"result.json",result);print("THREE_VOICES_RESULT "+json.dumps(result,ensure_ascii=True),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archive",type=pathlib.Path,required=True);p.add_argument("--out",type=pathlib.Path,required=True);a=p.parse_args();main(a.archive,a.out)
