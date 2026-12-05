"""R2.7 real QA instruction tuning, learned copy distribution and rehearsal.
The original native path is immutable. The protected candidate is a separate
research checkpoint; no native speech/production claim based on extractive QA."""
import copy,hashlib,json,math,random,re,sys,time,collections
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer
from datasets import load_dataset
from huggingface_hub import HfApi
from janus_language_foundation_r26 import BPE,Bytes,bpb,sha,free as old_free
from janus_model.model import JanusTinyTransformer,JanusModelConfig
from janus_model.train_registry import load_checkpoint
from janus_model.checkpoint_admission import PROMOTED,preflight,sha256_file
from nimb_r2 import Journal
PARENT="54b520b9b556508491773fcd089498806f4e10719faf2047332d6054af89680f"
BPE_SHA="90f6fc10b33f71c0464fbe807d688e703eb02a5ae921e4ceec60d24e0699bb7b"
TOK_SHA="a7e85aef4f702d7eedb9303f9f39a1b749af4a8ea932b831285e7d2809b838b6"
SEED=570;CTX=128;STEPS=600;BS=8
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def norm(s):return " ".join(re.findall(r"[^\W_]+",s.casefold()))
def f1(a,b):
    x,y=norm(a).split(),norm(b).split();n=sum((collections.Counter(x)&collections.Counter(y)).values());return 2*n/(len(x)+len(y)) if x and y else float(x==y)
def exact(a,b):return norm(a)==norm(b)
def collect(tok):
    tr=[];dev=[];exam=[];prov={};api=HfApi()
    for lang,name,config in (("en","rajpurkar/squad",None),("ru","google-research-datasets/tydiqa","secondary_task")):
        rev=api.dataset_info(name).sha;assert len(rev)==40
        pools={}
        for split in ("train","validation"):
            ds=load_dataset(name,config,split=split,revision=rev) if config else load_dataset(name,split=split,revision=rev)
            pool=[];seen=set()
            for r in ds:
                if lang=="ru" and not str(r["id"]).lower().startswith("russian"):continue
                c=" ".join(r["context"].split());q=" ".join(r["question"].split())
                answers=list(dict.fromkeys(" ".join(a.split()) for a in r["answers"]["text"] if a.strip()))
                if not answers or not q or not c:continue
                group=digest(c);qid=str(r["id"])
                if qid in seen:continue
                seen.add(qid)
                # Fixed prefix crop based ONLY on question length and context.
                # No answer-guided crop or evaluation filtering by answer coverage.
                pre=tok.enc(("Question: " if lang=="en" else "Вопрос: ")+q+("\nContext: " if lang=="en" else "\nТекст: "))
                suffix=tok.enc("\nJANUS:")
                budget=CTX-24-1-len(pre)-len(suffix)
                if budget<32:continue
                context=tok.enc(c)[:budget]
                if len(context)<12:continue
                prompt=[tok.bos]+pre+context+suffix
                mask=[False]*(1+len(pre))+[True]*len(context)+[False]*len(suffix)
                ans=answers[0];aid=tok.enc(" "+ans)+[tok.eos]
                covered=any(norm(a) and norm(a) in norm(tok.dec(context)) for a in answers)
                pool.append({"id":qid,"group":group,"lang":lang,"question":q,"context":tok.dec(context),"p":prompt,"mask":mask,"answer":ans,"answers":answers,"a":aid,"covered":covered})
            pools[split]=pool
        exam_groups={r["group"] for r in pools["validation"]}
        trainpool=[r for r in pools["train"] if r["group"] not in exam_groups]
        trainpool.sort(key=lambda r:digest("R27-TRAIN:"+r["id"]))
        # Development groups chosen independently of labels; training excludes them.
        d=[];dg=set()
        for r in trainpool:
            if r["group"] not in dg:d.append(r);dg.add(r["group"])
            if len(d)==48:break
        tt=[r for r in trainpool if r["group"] not in dg and r["covered"] and len(r["a"])<=24][:1024]
        ee=sorted(pools["validation"],key=lambda r:digest("R27-EXAM:"+r["id"]))[:64]
        assert len(tt)>=512 and len(d)==48 and len(ee)==64
        assert not ({r["group"] for r in tt}&({r["group"] for r in d+ee}))
        tr+=tt;dev+=d;exam+=ee
        prov[lang]={"dataset":name,"config":config,"revision":rev,"train_n":len(tt),"dev_n":len(d),"exam_n":len(ee),"exam_covered":sum(r["covered"] for r in ee),"validation_eligible":len(pools["validation"]),"split_rule":"no exact context overlap; dev groups from train, exam fixed validation hash sample, context prefix only"}
    return tr,dev,exam,prov
class QA(nn.Module):
    def __init__(self,base,copy_enabled):
        super().__init__();self.base=base;self.copy_enabled=copy_enabled
        d=base.config.d_model;self.q=nn.Linear(d,d,bias=False);self.k=nn.Linear(d,d,bias=False);self.gate=nn.Linear(d,1)
    def forward(self,x,source):
        t=x.shape[1];h=self.base.token(x)+self.base.pos(torch.arange(t))[None]
        h=self.base.norm(self.base.blocks(h,mask=torch.triu(torch.full((t,t),float("-inf")),diagonal=1)))
        logit=self.base.lm_head(h)
        if not self.copy_enabled:return logit.log_softmax(-1)
        a=self.q(h)@self.k(h).transpose(-1,-2)/math.sqrt(h.shape[-1])
        causal=torch.arange(t)[None,:]<=torch.arange(t)[:,None]
        allowed=source[:,None,:]&causal[None]
        a=a.masked_fill(~allowed,-1e9).softmax(-1)*allowed
        cp=torch.zeros_like(logit).scatter_add(2,x[:,None,:].expand(-1,t,-1),a)
        g=self.gate(h).sigmoid()*allowed.any(-1,keepdim=True)
        return ((1-g)*logit.softmax(-1)+g*cp).clamp_min(1e-10).log()
def batch(rows):
    x=[];y=[];m=[]
    for r in rows:
        s=r["p"]+r["a"];xx=s[:-1];yy=[-100]*(len(r["p"])-1)+r["a"]
        assert len(xx)==len(yy)<=CTX
        x.append(xx);y.append(yy);m.append(r["mask"]+[False]*(len(xx)-len(r["mask"])))
    n=max(map(len,x))
    return torch.tensor([v+[0]*(n-len(v)) for v in x]),torch.tensor([v+[-100]*(n-len(v)) for v in y]),torch.tensor([v+[False]*(n-len(v)) for v in m])
@torch.no_grad()
def gen(m,tok,r):
    m.eval();s=list(r["p"]);mask=list(r["mask"]);new=[]
    for _ in range(24):
        p=m(torch.tensor([s[-CTX:]]),torch.tensor([mask[-CTX:]]))
        k=int(p[0,-1].argmax())
        if k in (tok.bos,tok.eos):break
        new.append(k);s.append(k);mask.append(False)
    return tok.dec(new).strip()
def evalqa(m,tok,rows):
    ret=[]
    for r in rows:
        a=gen(m,tok,r);ret.append({"id":r["id"],"lang":r["lang"],"question":r["question"],"generated":a,"expected":r["answers"],"exact":any(exact(a,b) for b in r["answers"]),"f1":max(f1(a,b) for b in r["answers"]),"covered":r["covered"],"grounded":bool(norm(a)) and norm(a) in norm(r["context"])})
    return {"n":len(ret),"exact":sum(r["exact"] for r in ret),"f1":sum(r["f1"] for r in ret)/len(ret),"by_lang":{l:{"n":sum(r["lang"]==l for r in ret),"exact":sum(r["lang"]==l and r["exact"] for r in ret),"f1":sum(r["f1"] for r in ret if r["lang"]==l)/sum(r["lang"]==l for r in ret)} for l in ("en","ru")},"grounded":sum(r["grounded"] for r in ret),"rows":ret}
def short(z):return {k:v for k,v in z.items() if k!="rows"}
def replay(tok,rows,rng):
    # Only training contexts: no anchor and no development/assessment text.
    rr=rng.sample(rows,BS);v=[]
    for r in rr:
        a=tok.enc(r["context"]);j=rng.randrange(max(1,len(a)-33));s=([tok.bos]+a[j:j+63]+[tok.eos])[:64];v.append(s+[tok.eos]*(64-len(s)))
    a=torch.tensor(v);return a[:,:-1],a[:,1:]
def main(prior,out):
    prior=Path(prior);out=Path(out);out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(SEED)
    d=json.loads((prior/"report.json").read_text());assert d["receipt_sha256"]==PARENT==sha({k:v for k,v in d.items() if k!="receipt_sha256"})
    assert sha256_file(prior/"bpe_foundation_pretrain.pt")==BPE_SHA and sha256_file(prior/"tokenizer.json")==TOK_SHA
    tok=BPE(Tokenizer.from_file(str(prior/"tokenizer.json")));p=torch.load(prior/"bpe_foundation_pretrain.pt",weights_only=True)
    base=JanusTinyTransformer(JanusModelConfig.from_dict(p["config"]));base.load_state_dict(p["state_dict"]);base.eval().requires_grad_(False)
    pin=preflight(PROMOTED);assert pin==d["parent_checkpoint"];native,_=load_checkpoint(PROMOTED,pin);native.eval()
    anchor=Path("janus_model/eval/JANUS_ANCHOR_EVAL-v1.txt").read_text()
    ad={"anchor":{"exam":[{"text":anchor[i:i+600]} for i in range(0,len(anchor),600)]}}
    oldanchor=bpb(native,Bytes(),ad,"exam")["anchor"]["bits_per_byte"]
    baseanchor=bpb(base,tok,ad,"exam")["anchor"]["bits_per_byte"]
    tr,dev,exam,prov=collect(tok)
    split={k:{"n":len(v),"sha256":sha(v),"ids":[r["id"] for r in v]} for k,v in (("train",tr),("dev",dev),("exam",exam))}
    (out/"split.json").write_text(json.dumps({"provenance":prov,"split":split},indent=2))
    j=Journal(out/"experience.sqlite");st=j.state({"checkpoint":pin});b=j.fork(0,st);j.record(b,"plan","SUCCESS",prov)
    results={};hist={};weights={};mods={}
    baseline=QA(copy.deepcopy(base),False);results["parent"]=evalqa(baseline,tok,exam)
    # Separate plain SFT and copy+rehearsal; third matched copy-only arm isolates replay.
    for name,cp,reg in (("plain_sft",False,0.),("copy_sft",True,0.),("copy_replay",True,1.)):
        torch.manual_seed(SEED);rng=random.Random(SEED);m=QA(copy.deepcopy(base).requires_grad_(True),cp);opt=torch.optim.AdamW(m.parameters(),lr=.0007);best=None;state=None;hh=[];t=time.process_time()
        for step in range(1,STEPS+1):
            m.train();x,y,src=batch(rng.sample(tr,BS));lp=m(x,src);loss=F.nll_loss(lp.flatten(0,1),y.flatten(),ignore_index=-100)
            # Same RNG draws for each arm, irrespective of replay.
            rx,ry=replay(tok,tr,rng)
            if reg:
                with torch.no_grad():teacher=base(rx)[0].softmax(-1)
                z=m.base(rx)[0].log_softmax(-1)
                loss=loss+reg*(F.kl_div(z,teacher,reduction="batchmean")/rx.shape[1]+.25*F.nll_loss(z.flatten(0,1),ry.flatten()))
            assert bool(loss.isfinite());opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
            if step%150==0:
                ev=evalqa(m,tok,dev);key=(ev["exact"],ev["f1"]);hh.append({"step":step,"dev":short(ev),"loss":float(loss.detach())})
                print("R27_DEV "+json.dumps({"model":name,**hh[-1]}),flush=True)
                if best is None or key>best:best=key;state=copy.deepcopy(m.state_dict());beststep=step
        m.load_state_dict(state);m.eval();file=out/(name+".pt");torch.save({"schema":"janus.r27.qa","state":m.state_dict(),"config":base.config.to_dict(),"copy":cp,"tokenizer_sha256":TOK_SHA},file);weights[name]=sha256_file(file)
        mods[name]=m;hist[name]={"selected_step":beststep,"steps":STEPS,"cpu_seconds":time.process_time()-t,"dev_history":hh};j.record(b,name,"SUCCESS",hist[name])
    for name,m in mods.items():
        results[name]=evalqa(m,tok,exam)
    # Negative control: same questions with within-language shuffled passages; no gold injected.
    chosen=max(hist,key=lambda k:max((r["dev"]["exact"],r["dev"]["f1"]) for r in hist[k]["dev_history"]))
    # Use same question prefix and suffix, replacing only context tokens.
    wrong=[]
    for l in ("en","ru"):
        rr=[r for r in exam if r["lang"]==l]
        for i,r in enumerate(rr):
            v=rr[(i+1)%len(rr)];ix=[j for j,q in enumerate(r["mask"]) if q];other=[q for q,k in zip(v["p"],v["mask"]) if k];a,z=ix[0],ix[-1]+1
            other=other[:len(ix)];newp=r["p"][:a]+other+r["p"][z:]
            wrong.append({**r,"p":newp,"mask":[False]*a+[True]*len(other)+[False]*(len(r["p"])-z),"context":tok.dec(other)})
    wrongres=evalqa(mods[chosen],tok,wrong)
    anchor_results={"native_before":oldanchor,"parent_bpe":baseanchor}
    for name,m in mods.items():anchor_results[name]=bpb(m.base,tok,ad,"exam")["anchor"]["bits_per_byte"]
    anchor_results["native_after"]=bpb(native,Bytes(),ad,"exam")["anchor"]["bits_per_byte"]
    assert anchor_results["native_after"]==oldanchor and sha256_file(PROMOTED)==pin
    # Previous general free questions are monitoring only. Same actual generation algorithm;
    # copy path disabled because no provided context.
    general=[]
    for r in d["results"]["native"]["general"]["rows"]:
        general.append({"id":digest(r["prompt"]),"lang":r["lang"],"question":r["prompt"],"p":[tok.bos]+tok.enc(r["prompt"]),"mask":[False]*(1+len(tok.enc(r["prompt"]))),"answers":[r["expected"]],"context":"","covered":False})
    freecheck={name:evalqa(m,tok,general) for name,m in {"parent":baseline,**mods}.items()}
    z=results[chosen];prev=results["parent"];lost=sum(a["exact"] and not c["exact"] for a,c in zip(prev["rows"],z["rows"]))
    gate=z["exact"]>prev["exact"] and lost==0 and z["exact"]>wrongres["exact"] and anchor_results[chosen]<=baseanchor*1.0005
    report={"schema":"janus.language.r27","parent_receipt":PARENT,"checkpoint":pin,"provenance":prov,"split_sha256":sha(split),"training":hist,"weights":weights,"chosen":chosen,"results":results,"mismatched_context":wrongres,"anchor_bpb":anchor_results,"general_monitor":freecheck,"lost_vs_parent":lost,"research_gate":gate,"production_changed":False,"gear_credit":None,"limits":"Real SQuAD and TyDiQA GoldP short-context prefix pilot; answers may be outside prefix, retained in assessment. Public data, no near-duplicate or pretraining contamination proof. Copy distribution is learned autoregressive token generation with source attention, not an oracle span or deterministic answer template, but extractive task not broad speech. Plain vs copy+replay differs in two mechanisms; matched copy-only arm isolates rehearsal approximately. Native immutable path retained, candidate anchor separately evaluated. No official benchmark score, production or unrestricted language claim."}
    report["receipt_sha256"]=sha(report);(out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2));j.record(b,"assessment","SUCCESS" if gate else "FAILURE",{"receipt":report["receipt_sha256"],"chosen":chosen})
    compact={**report,"results":{k:{**short(v),"samples":[{"question":r["question"],"generated":r["generated"],"expected":r["expected"],"exact":r["exact"],"lang":r["lang"]} for r in (v["rows"][:1]+[x for x in v["rows"] if x["lang"]=="ru"][:1])]} for k,v in results.items()},"mismatched_context":short(wrongres),"general_monitor":{k:short(v) for k,v in freecheck.items()}}
    print("R27_REPORT "+json.dumps(compact,ensure_ascii=False,sort_keys=True),flush=True)
if __name__=="__main__":main(*sys.argv[1:])
