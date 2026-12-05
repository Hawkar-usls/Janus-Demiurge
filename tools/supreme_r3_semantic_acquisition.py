"""SUPREME R3: train an original compact lexical-interaction neural expert.
No foreign weights, no paid inference, no test supervision, no production writes.
Separate frozen native language path; independent fresh public monitoring cohort.
"""
import copy,hashlib,json,math,random,re,sys,time,collections
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from flanders_house_r1 import sha,native_ll
from janus_model.model import ByteTokenizer as T
from janus_model.train_registry import load_checkpoint
from janus_model.checkpoint_admission import PROMOTED,preflight,sha256_file
from nimb_r2 import Journal
PIN="958618fe7c3e4ded8bdafe427137addec168f0ae391a97729182e049391e3dbd"
B=8192;D=64;L=96
def words(s):return re.findall(r"[a-z0-9]+",s.lower())
def canon(s):return " ".join(words(s))
def h(s):return 1+int.from_bytes(hashlib.blake2s(s.encode(),digest_size=4).digest(),"big")%(B-1)
def encode(s):
    w=words(s);t=[h("w:"+x) for x in w]+[h("b:"+a+" "+b) for a,b in zip(w,w[1:])]
    return (t[:L]+[0]*L)[:L]
def order(rows,salt):return sorted(rows,key=lambda r:hashlib.sha256((salt+":"+r["id"]).encode()).hexdigest())
def convert(name,ds):
    rows=[]
    for i,x in enumerate(ds):
        if name.startswith("ARC"):
            r={"id":x["id"],"ctx":"Question: "+x["question"]+"\nAnswer:","question":x["question"],"answers":[" "+a for a in x["choices"]["text"]],"gold":x["choices"]["label"].index(x["answerKey"])}
        elif name=="WinoGrande":
            left,sep,right=x["sentence"].partition("_")
            if not sep:continue
            r={"id":str(i),"ctx":left.rstrip(),"answers":[" "+a+right for a in (x["option1"],x["option2"])],"gold":int(x["answer"])-1}
        else:r={"id":str(i),"ctx":x["ctx"].rstrip(),"answers":[" "+a for a in x["endings"]],"gold":int(x["label"])}
        rows.append(r)
    return rows
def eligible(r):return 2<=len(r["answers"])<=5 and len(set(r["answers"]))==len(r["answers"]) and 0<=r["gold"]<len(r["answers"]) and all(0<len(a.encode())<=128 for a in r["answers"])
def batch(rows,drop_context=False):
    q=[];a=[];mask=[];gold=[];lens=[]
    for r in rows:
        q.append(encode("") if drop_context else encode(r["ctx"]));opts=[encode(x) for x in r["answers"]];n=len(opts)
        a.append(opts+[[0]*L]*(5-n));mask.append([True]*n+[False]*(5-n));gold.append(r["gold"])
        lens.append([math.log1p(len(x))/5 for x in r["answers"]]+[0]*(5-n))
    return torch.tensor(q),torch.tensor(a),torch.tensor(mask),torch.tensor(gold),torch.tensor(lens,dtype=torch.float32)
class Expert(nn.Module):
    def __init__(self):
        super().__init__();self.emb=nn.Embedding(B,D,padding_idx=0);self.proj=nn.Linear(D,D);self.head=nn.Sequential(nn.Linear(D*4+1,96),nn.GELU(),nn.Dropout(.1),nn.Linear(96,1))
    def pool(self,x):
        z=self.emb(x);m=x.ne(0).unsqueeze(-1);return torch.tanh(self.proj((z*m).sum(-2)/m.sum(-2).clamp_min(1)))
    def forward(self,q,a,mask,lens):
        q=self.pool(q)[:,None,:].expand(-1,5,-1);a=self.pool(a);x=torch.cat([q,a,q*a,(q-a).abs(),lens.unsqueeze(-1)],dim=-1)
        return self.head(x).squeeze(-1).masked_fill(~mask,-1e9)
def neural(m,rows,drop=False):
    m.eval();scores=[]
    with torch.no_grad():
        for i in range(0,len(rows),32):
            rr=rows[i:i+32];q,a,mask,y,l=batch(rr,drop);z=m(q,a,mask,l).tolist()
            scores.extend(v[:len(r["answers"])] for v,r in zip(z,rr))
    return scores
def zs(v):
    t=torch.tensor(v,dtype=torch.float64);return ((t-t.mean())/t.std(unbiased=False).clamp_min(1e-8)).tolist()
def pick(v):return max(range(len(v)),key=lambda i:v[i])
def measure(rows,scores):
    pred=[pick(x) for x in scores];ok=[p==r["gold"] for p,r in zip(pred,rows)]
    return {"correct":sum(ok),"n":len(rows),"predictions":pred,"by_task":{k:{"correct":sum(v and r["task"]==k for v,r in zip(ok,rows)),"n":sum(r["task"]==k for r in rows)} for k in sorted({r["task"] for r in rows})}}
def mix(a,b,w):return [[x+w*y for x,y in zip(zs(u),zs(v))] for u,v in zip(a,b)]
def main(prior,flanders,out):
    from datasets import load_dataset
    torch.set_num_threads(2);torch.manual_seed(200);torch.use_deterministic_algorithms(True)
    out=Path(out);out.mkdir(parents=True,exist_ok=True);d=json.loads(Path(prior).read_text())
    assert d["receipt_sha256"]==PIN==sha({k:v for k,v in d.items() if k!="receipt_sha256"})
    pin=preflight(PROMOTED);assert pin==d["checkpoint"];base,_=load_checkpoint(PROMOTED,pin);base.eval().requires_grad_(False)
    f=json.loads(Path(flanders).read_text());assert f["receipt_sha256"]=="acb5f01d9363a8b6d9da9ee027c2c6015e681f435564b3819f8cae1ab10f2fce"==sha({k:v for k,v in f.items() if k!="receipt_sha256"})
    c=d["contract"];train=[];dev=[];monitor=[];fresh=[];raw_monitor={}
    for name,spec in c["tasks"].items():
        def load(split):
            args=[spec["dataset"]]+([spec["config"]] if spec["config"] else [])
            return convert(name,load_dataset(*args,split=split,revision=spec["revision"]))
        ev=load(spec["split"]);by={r["id"]:r for r in ev};mm=[by[i] for i in c["ids"][name]];raw_monitor[name]=mm
        ff=order([r for r in ev if eligible(r) and r["id"] not in (set(c["ids"][name]) | (set(f["contract"]["sample_ids"]) if name.startswith("ARC") else set()))],"SUPREME-R3-FRESH-"+name)[:48];assert len(ff)==48
        # Use only public train split for learning and model selection.
        # Exclude exact normalized prompts matching either assessment cohort.
        banned={canon(r["ctx"]) for r in mm+ff};seen=set();pool=[]
        for r in order(load("train"),"SUPREME-R3-TRAIN-"+name):
            q=canon(r["ctx"])
            if eligible(r) and q not in banned and q not in seen:pool.append(r);seen.add(q)
            if len(pool)>=1152:break
        assert len(pool)>=256
        tt=pool[128:];dd=pool[:128]
        for dest,rr in ((train,tt),(dev,dd),(monitor,mm),(fresh,ff)):
            dest.extend({**r,"task":name} for r in rr)
    # Ensure original monitor identity exactly matches the prior report.
    assert sha(raw_monitor)==c["data_sha256"]
    # Cross-task ARC duplicates cannot leak from train into any assessment/dev.
    forbidden={canon(r["ctx"]) for r in dev+monitor+fresh}
    seen=set();unique=[]
    for r in train:
        q=canon(r["ctx"])
        if q not in forbidden and q not in seen:unique.append(r);seen.add(q)
    train=unique
    assert len(train)>1000 and len(dev)==512 and len(monitor)==96 and len(fresh)==192
    # No selection uses the two assessment cohorts. Keep exact content digests.
    split={"train":len(train),"dev":len(dev),"monitor":len(monitor),"fresh":len(fresh),"sha256":{k:sha(v) for k,v in (("train",train),("dev",dev),("monitor",monitor),("fresh",fresh))}}
    j=Journal(out/"experience.sqlite");s=j.state({"checkpoint":pin});b=j.fork(0,s);j.record(b,"plan","SUCCESS",split)
    def native(rows):
        with torch.no_grad():return [[native_ll(base,r["ctx"],a)/max(1,len(a.lstrip(" "))) for a in r["answers"]] for r in rows]
    nd=native(dev);baseline_dev=measure(dev,nd)
    selected={};hist={}
    for name,drop in (("semantic_expert",False),("answer_only_control",True)):
        torch.manual_seed(200);rng=random.Random(200);m=Expert();opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01)
        history=[];best=None;state=None;start=time.process_time()
        for step in range(1,601):
            m.train();rr=rng.sample(train,24);q,a,mask,y,l=batch(rr,drop)
            z=m(q,a,mask,l);loss=F.cross_entropy(z,y);assert bool(loss.isfinite());opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
            if step%100==0:
                score=measure(dev,neural(m,dev,drop))["correct"];history.append({"step":step,"dev_correct":score,"train_loss":float(loss.detach())})
                if best is None or score>best:best=score;state=copy.deepcopy(m.state_dict());beststep=step
        m.load_state_dict(state);m.eval().requires_grad_(False);path=out/(name+".pt");torch.save({"schema":"supreme.r3.expert","state":m.state_dict(),"parent":pin,"selected_step":beststep,"answer_only":drop},path)
        selected[name]=m;hist[name]={"steps":600,"selected_step":beststep,"history":history,"parameters":sum(v.numel() for v in m.parameters()),"sha256":sha256_file(path),"cpu_seconds":time.process_time()-start};j.record(b,name,"SUCCESS",hist[name])
    # Fixed dev-only selection of fusion, including native alone.
    sd=neural(selected["semantic_expert"],dev)
    grid=[{"weight":w,"dev_correct":measure(dev,mix(nd,sd,w))["correct"]} for w in (0,.25,.5,1,2,4,8)]
    w=max(grid,key=lambda r:(r["dev_correct"],-r["weight"]))["weight"]
    forecast={"source":"dev proportion, not TACHYON calibrated forecast","weight":w,"estimated_accuracy":max(x["dev_correct"] for x in grid)/len(dev),"tachyon":None,"reason":"different measurement contract; no comparable longitudinal trajectory"};(out/"forecast_before_exam.json").write_text(json.dumps(forecast,indent=2));j.record(b,"forecast","DEFERRED",forecast)
    results={}
    for cohort,rows in (("monitor",monitor),("fresh",fresh)):
        n=native(rows);s=neural(selected["semantic_expert"],rows);a=neural(selected["answer_only_control"],rows,True);f=mix(n,s,w)
        # Counterfactual question mismatch: within-task cyclic swap, same answers.
        scrambled=[]
        for task in c["tasks"]:
            ids=[i for i,r in enumerate(rows) if r["task"]==task]
            for i,k in enumerate(ids):scrambled.append((k,{**rows[k],"ctx":rows[ids[(i+1)%len(ids)]]["ctx"]}))
        wrongctx=[r for _,r in sorted(scrambled)];cf=neural(selected["semantic_expert"],wrongctx)
        # Reorder choices, preserve semantic gold; compare decoded chosen indices.
        rev=[{**r,"answers":r["answers"][::-1],"gold":len(r["answers"])-1-r["gold"]} for r in rows]
        revscores=neural(selected["semantic_expert"],rev);permutation=sum(pick(x)==len(y)-1-pick(y) for x,y in zip(s,revscores))
        rr={k:measure(rows,x) for k,x in (("native",n),("semantic",s),("answer_only",a),("fusion",f),("wrong_context",cf))}
        old=rr["native"]["predictions"];new=rr["fusion"]["predictions"]
        rr["retention"]={"lost":sum(x==r["gold"] and y!=r["gold"] for x,y,r in zip(old,new,rows)),"gained":sum(x!=r["gold"] and y==r["gold"] for x,y,r in zip(old,new,rows)),"permutation_consistent":permutation,"n":len(rows)}
        results[cohort]=rr;j.record(b,cohort,"SUCCESS",{k:{a:v for a,v in x.items() if a!="predictions"} for k,x in rr.items()})
    # Report prior benchmark without reusing its labels as training targets.
    prior_native=next(x for x in d["results"] if x["name"]=="JANUS Native")
    assert results["monitor"]["native"]["correct"]==prior_native["correct_norm"]
    assert sha256_file(PROMOTED)==pin
    # Actual free generation unchanged by design; specialist does not claim speech.
    prompts=["What is two plus two?","Explain why ice melts.","Янус, что такое память?"]
    samples=[]
    with torch.no_grad():
        for i,p in enumerate(prompts):
            torch.manual_seed(200+i);ids=T.encode("Q: "+p+"\nJANUS:",bos=True);o=base.generate(torch.tensor([ids]),max_new_tokens=40,temperature=.65,top_k=20)[0].tolist()
            samples.append({"prompt":p,"native_generated":T.decode(o[len(ids):])})
    report={"schema":"janus.supreme.r3","checkpoint":pin,"prior_receipt":PIN,"split":split,"training":hist,"baseline_dev":baseline_dev["correct"],"dev_grid":grid,"selected_weight":w,"forecast":forecast,"results":results,"native_speech_samples":samples,"native_weights_unchanged":True,"gear_credit":None,"production_changed":False,"research_gate":all(v["retention"]["lost"]==0 and v["fusion"]["correct"]>v["native"]["correct"] for v in results.values()),"limits":"Original trained lexical neural ranker, not free generation or general intelligence. Public train/validation/test subsets, exact prompt overlap screened, no semantic contamination guarantee. Answer-only and mismatched-context controls distinguish shortcuts but cannot prove reasoning. AI Queen monitor previously observed, fresh cohort newly sampled not blind. Native speech unchanged. Different architecture and training budgets; no automatic admission or Gear increase."}
    report["receipt_sha256"]=sha(report);(out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("SUPREME_R3 "+json.dumps({**report,"results":{k:{a:{i:z for i,z in v.items() if i!="predictions"} for a,v in r.items()} for k,r in results.items()}},ensure_ascii=False,sort_keys=True),flush=True)
if __name__=="__main__":main(*sys.argv[1:])
