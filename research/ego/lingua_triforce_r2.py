"""TRIFORCE × LINGUA ANIMA R2: three-language representation invariance.
Original structural specification motivates role/context binding, not a fourth agent.
Matched CE vs CE+alignment vs shuffled alignment. No answer metadata at inference.
"""
import argparse, pathlib, json, random, hashlib, urllib.request
import torch
import torch.nn.functional as F
from lingua_anima_train import Translator, write, sha
QATAR_SHA="7af5d55214b16be542f82c7f57cba838a1790c16284edbcb2f5bee9f8d98bec3"
QATAR_URL="https://huggingface.co/helboukkouri/character-bert/resolve/main/mlm_vocab.txt"
EN_P=("i","you","we");EN_V=("observe","remember","study","hear","understand","verify")
EN_O=("light","memory","world","music","meaning","signal","question","answer")
LANG=("ru","en","jla")
def atlas():
    # Read public source; no vocabulary payload is published. Fail closed on mismatch.
    try:
        with urllib.request.urlopen(QATAR_URL,timeout=20) as f:b=f.read(2000000)
        digest=hashlib.sha256(b).hexdigest();words=b.decode("utf8").splitlines()
        valid=digest==QATAR_SHA and len(words)==100000 and len(set(words))==100000
        if not valid:return {"status":"HOLD_SOURCE_MISMATCH","observed_sha256":digest,"count":len(words)},set()
        return {"status":"VERIFIED","sha256":digest,"count":len(words)},set(words)
    except Exception as ex:return {"status":"HOLD_SOURCE_UNAVAILABLE","reason":str(ex)},set()
def dataset(spec):
    train=[];test=[];gr=spec["grammar"]
    for i,(p,rp) in enumerate(gr["pronouns"].items()):
        for j,(v,rv) in enumerate(gr["verbs"].items()):
            for k,(o,ro) in enumerate(gr["objects"].items()):
                for neg in (False,True):
                    key=(i,j,k,int(neg))
                    a=" ".join([p]+(["nare"] if neg else [])+[v,o])
                    r=" ".join([rp]+(["не"] if neg else [])+[rv[i],ro])
                    en=" ".join([EN_P[i]]+(["do","not"] if neg else [])+[EN_V[j],EN_O[k]])
                    row={"key":key,"texts":{"ru":r,"en":en,"jla":a}}
                    (test if (i+2*j+3*k)%5==0 else train).append(row)
    return train,test
def main(out):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);out.mkdir(parents=True,exist_ok=True)
    sp=pathlib.Path(__file__).with_name("lingua_anima_r1.json");spec=json.loads(sp.read_text(encoding="utf8"))
    train,test=dataset(spec);assert not {r["key"] for r in train}&{r["key"] for r in test}
    atlas_receipt,words=atlas()
    atlas_receipt["known_english_training_lexemes_present"]=sum(w in words for w in EN_V+EN_O)
    atlas_receipt["known_english_training_lexemes_total"]=len(EN_V+EN_O)
    atlas_receipt["use"]="provenance and coverage only; no external token dump, not semantic labels"
    write(out/"atlas-receipt.json",atlas_receipt)
    vocab=["<pad>","<bos>","<eos>","<unk>"]+["<"+l+">" for l in LANG]+sorted({w for r in train for s in r["texts"].values() for w in s.split()})
    ids={w:i for i,w in enumerate(vocab)}
    def enc(s):return [ids.get(w,3) for w in s.split()]
    def inp(ss):
        xx=[[1]+enc(s)+[2] for s in ss];l=torch.tensor([len(x) for x in xx]);w=int(l.max())
        return torch.tensor([x+[0]*(w-len(x)) for x in xx]),l
    def batch(rows,rng):
        sources=[];targets=[]
        for row in rows:
            s,t=rng.sample(LANG,2);sources.append("<"+t+"> "+row["texts"][s]);targets.append(row["texts"][t])
        x,l=inp(sources);yy=[enc(s)+[2] for s in targets];n=max(map(len,yy))
        y=torch.tensor([v+[-100]*(n-len(v)) for v in yy]);d=torch.tensor([[1]+v[:-1]+[0]*(n-len(v)) for v in yy])
        return x,l,d,y
    def reps(m,rows,lang):
        x,l=inp([r["texts"][lang] for r in rows]);v,mask,h=m.encode(x,l)
        return F.normalize((v*mask[:,:,None]).sum(1)/l[:,None],dim=-1)
    def energy(z):
        return sum((z[i]-z[j]).square().sum(-1).mean() for i,j in ((0,1),(0,2),(1,2)))/3
    @torch.no_grad()
    def exam(m):
        m.eval();raw=[]
        for r in test:
            for s in LANG:
                for t in LANG:
                    if s==t:continue
                    x,l=inp(["<"+t+"> "+r["texts"][s]]);a=m.generate(x,l)
                    actual=" ".join(vocab[i] for i in a if i!=2)
                    raw.append({"key":r["key"],"direction":s+"_"+t,"source":r["texts"][s],"target":r["texts"][t],"actual":actual,"correct":a[-1]==2 and actual==r["texts"][t]})
        z=[reps(m,test,l) for l in LANG];matched=float(energy(z));corrupt=float(energy([z[0],z[1].roll(1,0),z[2]]))
        # Cross-language retrieval is tested against ALL held-out meanings, not training examples.
        retrieval={}
        for i,j in ((0,1),(0,2),(1,2)):
            retrieval[LANG[i]+"_"+LANG[j]]=int(((z[i]@z[j].T).argmax(1)==torch.arange(len(test))).sum())
        return {"correct":sum(r["correct"] for r in raw),"total":len(raw),"by_direction":{s+"_"+t:sum(r["correct"] and r["direction"]==s+"_"+t for r in raw) for s in LANG for t in LANG if s!=t},
                "matched_energy":matched,"corrupted_energy":corrupt,"retrieval":retrieval,"retrieval_total":len(test)},raw
    write(out/"contract.json",{"spec_sha256":sha(sp),"train":train,"test":test,"vocab":vocab,"seeds":[83,84],"steps":500,
       "arms":["ce","triforce","shuffled"],"loss":"CE + 0.3*three-pair InfoNCE for aligned or deliberately permuted views; energy diagnostic",
       "gate":"both seeds >=95% translation, no loss vs CE greater than 1 percentage point, retrieval improvement >=5/58 per aggregate direction average, aligned better than shuffled",
       "scope":"authored three-language grammar; no open vocab, no runtime organ integration or donor inference"})
    results=[]
    for seed in (83,84):
        for arm in ("ce","triforce","shuffled"):
            torch.manual_seed(seed);m=Translator(len(vocab));opt=torch.optim.AdamW(m.parameters(),lr=.003)
            rng=random.Random(seed);trace=[]
            for step in range(500):
                m.train();rows=rng.sample(train,24);x,l,d,y=batch(rows,rng);opt.zero_grad();z=m(x,l,d)
                ce=F.cross_entropy(z.flatten(0,1),y.flatten())
                views=[reps(m,rows,l) for l in LANG]
                if arm=="shuffled":views[1]=views[1].roll(1,0);views[2]=views[2].roll(2,0)
                idx=torch.arange(len(rows));cl=0
                for i,j in ((0,1),(0,2),(1,2)):
                    logits=views[i]@views[j].T/.1
                    cl=cl+(F.cross_entropy(logits,idx)+F.cross_entropy(logits.T,idx))/6
                loss=ce+(.3*cl if arm!="ce" else 0*cl)
                if not torch.isfinite(loss):raise ValueError("nonfinite")
                loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
                if (step+1)%100==0:trace.append({"step":step+1,"ce":float(ce.detach()),"contrast":float(cl.detach())})
            score,raw=exam(m);path=out/f"{seed}-{arm}.pt";torch.save({"state":m.state_dict(),"vocab":vocab,"seed":seed,"arm":arm},path)
            restored=Translator(len(vocab));restored.load_state_dict(torch.load(path,weights_only=True)["state"])
            if exam(restored)!=(score,raw):raise ValueError("reload")
            row={"seed":seed,"arm":arm,"score":score,"checkpoint_sha256":sha(path),"trace":trace};results.append(row)
            write(out/f"{seed}-{arm}.json",{"summary":row,"raw":raw})
            print("ARM "+json.dumps(row),flush=True)
    gates=[]
    for seed in (83,84):
        a,b,c=[r["score"] for r in results if r["seed"]==seed];rt=lambda z:sum(z["retrieval"].values())
        passed=b["correct"]/b["total"]>=.95 and b["correct"]>=a["correct"]-.01*b["total"] and rt(b)-rt(a)>=15 and rt(b)>rt(c)
        gates.append({"seed":seed,"pass":passed,"retrieval_gain":rt(b)-rt(a),"translation_gain":b["correct"]-a["correct"]})
    result={"status":"SHADOW_PASS" if all(g["pass"] for g in gates) else "SHADOW_FAIL","atlas":atlas_receipt,"runs":results,"gates":gates,
        "native_core_changed":False,"independent_custody":False,"home":False,"paid_calls":0,"pc_used":False,"gs_delta":0}
    write(out/"result.json",result);print("TRIFORCE_RESULT "+json.dumps(result),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=pathlib.Path,required=True);main(p.parse_args().out)
