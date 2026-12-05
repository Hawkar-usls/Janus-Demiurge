"""R2.6 actual bilingual causal-LM pretraining and instruction tuning.
Train-only BPE, document-held-out evaluation in bits/UTF8 byte, native continuation
control, real free generated answers. Research artifacts; no production write."""
import copy,hashlib,json,math,random,re,sys,time
from pathlib import Path
import torch
from torch.nn import functional as F
from janus_model.model import JanusTinyTransformer,JanusModelConfig,ByteTokenizer
from janus_model.train_registry import load_checkpoint
from janus_model.checkpoint_admission import PROMOTED,preflight,sha256_file
from nimb_r2 import Journal
from tokenizers import Tokenizer,models,trainers,pre_tokenizers,decoders
from datasets import load_dataset
from huggingface_hub import HfApi
SEED=560;N=512;CTX=128;BLOCK=96;BATCH=8;PRE=800;SFT=300
def sha(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def clean(s):return " ".join(s.split())
def corpus(out):
    name="wikimedia/wikipedia";rev=HfApi().dataset_info(name).sha;assert len(rev)==40
    result={};manifest=[]
    for lang in ("en","ru"):
        stream=load_dataset(name,"20231101."+lang,split="train",streaming=True,revision=rev)
        rows=[];seen=set()
        for r in stream:
            t=clean(r["text"])[:6000];title=clean(r["title"])
            if len(t)<600 or len(title)<2 or len(title)>90 or not r["url"].startswith("https://"):continue
            if lang=="ru" and sum("а"<=x.lower()<="я" or x.lower()=="ё" for x in t)<len(t)*.35:continue
            k=hashlib.sha256(t.encode()).hexdigest()
            if k in seen:continue
            seen.add(k);rows.append({"id":str(r["id"]),"title":title,"url":r["url"],"text":t})
            if len(rows)==N:break
        assert len(rows)==N
        rows.sort(key=lambda r:hashlib.sha256(("R26:"+lang+":"+r["id"]).encode()).hexdigest())
        result[lang]={"train":rows[64:],"dev":rows[:32],"exam":rows[32:64]}
        for split,rr in result[lang].items():
            for r in rr:manifest.append({"lang":lang,"split":split,"id":r["id"],"title":r["title"],"url":r["url"],"text_sha256":hashlib.sha256(r["text"].encode()).hexdigest(),"utf8_bytes":len(r["text"].encode())})
    (out/"corpus_manifest.json").write_text(json.dumps({"dataset":name,"revision":rev,"license":"CC BY-SA 3.0 / GFDL as listed by dataset; attribution via article URL; source text not redistributed here","selection":"first 512 qualifying docs per language; deterministic ID hash split; truncated to 6000 Unicode characters; exact text dedup per language, not semantic dedup","documents":manifest},ensure_ascii=False,indent=2))
    return result,{"dataset":name,"revision":rev,"manifest_sha256":sha256_file(out/"corpus_manifest.json"),"counts":{l:{s:{"docs":len(rr),"bytes":sum(len(r["text"].encode()) for r in rr)} for s,rr in d.items()} for l,d in result.items()}}
class Bytes:
    bos=256;eos=257;size=258
    def enc(self,s):return ByteTokenizer.encode(s)
    def dec(self,x):return ByteTokenizer.decode(x)
class BPE:
    def __init__(self,t):self.t=t;self.bos=t.token_to_id("<BOS>");self.eos=t.token_to_id("<EOS>");self.size=t.get_vocab_size()
    def enc(self,s):return self.t.encode(s,add_special_tokens=False).ids
    def dec(self,x):return self.t.decode(x,skip_special_tokens=True)
def train_bpe(data,out):
    t=Tokenizer(models.BPE());t.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False);t.decoder=decoders.ByteLevel()
    t.train_from_iterator((r["text"] for lang in data.values() for r in lang["train"]),trainers.BpeTrainer(vocab_size=1536,min_frequency=2,special_tokens=["<BOS>","<EOS>"],initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=False))
    t.save(str(out/"tokenizer.json"));b=BPE(t)
    for lang in data.values():
        for r in lang["exam"]:assert b.dec(b.enc(r["text"]))==r["text"]
    return b
def ids(tok,text):return [tok.bos]+tok.enc(text)+[tok.eos]
def packed(data,tok,split):
    return {l:torch.tensor([i for r in d[split] for i in ids(tok,r["text"])],dtype=torch.long) for l,d in data.items()}
@torch.no_grad()
def bpb(m,tok,data,split):
    m.eval();ret={}
    for lang,d in data.items():
        nll=0.;nb=0;nt=0;examples=0
        for r in d[split]:
            # Fixed 600-character document prefix in all tokenizations.
            txt=r["text"][:600];t=tok.enc(txt);nb+=len(txt.encode());nt+=len(t);examples+=1
            for j in range(0,len(t),BLOCK):
                target=t[j:j+BLOCK];prefix=([tok.bos]+t[max(0,j-(CTX-BLOCK)):j])[-(CTX-len(target)+1):]
                xx=prefix+target[:-1];z,_=m(torch.tensor([xx]));z=z[0,-len(target):]
                nll+=float(F.cross_entropy(z,torch.tensor(target),reduction="sum"))
        ret[lang]={"bits_per_byte":nll/(math.log(2)*nb),"bytes":nb,"tokens":nt,"docs":examples}
    return ret
def batch(stream,rng):
    x=[];y=[]
    for k in range(BATCH):
        v=stream["en" if k%2==0 else "ru"];j=rng.randrange(len(v)-BLOCK-1);s=v[j:j+BLOCK+1];x.append(s[:-1]);y.append(s[1:])
    return torch.stack(x),torch.stack(y)
def qa(data,split):
    out=[]
    for lang,d in data.items():
        for r in d[split]:
            # Controlled grounded title copying. Target present in context, not an oracle at inference.
            title=r["title"];lead=r["text"][:70]
            q=(f"Title: {title}. Text: {lead}. What is the title?" if lang=="en" else f"Заголовок: {title}. Текст: {lead}. Какой заголовок?")
            out.append({"prompt":"Q: "+q+"\nJANUS:","answer":" "+title,"lang":lang,"id":r["id"]})
    return out
def basic_train():
    # Original authored educational examples, deliberately not the fixed native competency questions.
    pairs={"en":[("What color is grass usually?","green"),("What do bees make?","honey"),("What gas do humans need to breathe?","oxygen"),("What is frozen water called?","ice"),("How many days are in a week?","7"),("What is the opposite of hot?","cold"),("What organ pumps blood?","heart"),("What is the capital of France?","Paris"),("Which star lights Earth?","the Sun"),("What does a thermometer measure?","temperature"),("What is the largest ocean?","Pacific"),("What is the opposite of night?","day"),("What is 5 plus 6?","11"),("What is 8 minus 3?","5")],"ru":[("Какого цвета обычно трава?","зелёная"),("Что производят пчёлы?","мёд"),("Какой газ нужен для дыхания?","кислород"),("Как называется замёрзшая вода?","лёд"),("Сколько дней в неделе?","7"),("Что противоположно слову горячий?","холодный"),("Какой орган качает кровь?","сердце"),("Столица Франции?","Париж"),("Какая звезда освещает Землю?","Солнце"),("Что измеряет термометр?","температуру"),("Какой океан самый большой?","Тихий"),("Что противоположно ночи?","день"),("Сколько будет 5 плюс 6?","11"),("Сколько будет 8 минус 3?","5")]}
    return [{"prompt":"Q: "+p+"\nJANUS:","answer":" "+a,"lang":l,"id":"authored"} for l,ps in pairs.items() for p,a in ps]
def exam_questions():
    pairs={"en":[("What is the capital of Italy?","Rome"),("How many months are in a year?","12"),("What animal says meow?","cat"),("What is the opposite of up?","down"),("What do plants absorb from sunlight?","energy"),("Which planet do humans live on?","Earth")],"ru":[("Столица Италии?","Рим"),("Сколько месяцев в году?","12"),("Какое животное мяукает?","кошка"),("Что противоположно слову вверх?","вниз"),("Что растения получают от солнечного света?","энергию"),("На какой планете живут люди?","Земля")]}
    return [{"prompt":"Q: "+p+"\nJANUS:","answer":" "+a,"lang":l,"id":"authored_exam"} for l,ps in pairs.items() for p,a in ps]
def sft_examples(tok,rows):
    out=[]
    for r in rows:
        p=[tok.bos]+tok.enc(r["prompt"]);a=tok.enc(r["answer"])+[tok.eos]
        if len(a)>CTX//2:continue
        p=p[-(CTX+1-len(a)):]
        s=p+a;target=[-100]*(len(p)-1)+a
        assert len(s)-1==len(target) and len(target)<=CTX
        out.append((s[:-1],target))
    return out
def sft_batch(ex,rng):
    rr=rng.sample(ex,BATCH);n=max(len(x) for x,y in rr)
    return torch.tensor([x+[0]*(n-len(x)) for x,y in rr]),torch.tensor([y+[-100]*(n-len(y)) for x,y in rr])
@torch.no_grad()
def generate(m,tok,prompt,max_tokens=48):
    m.eval();p=([tok.bos]+tok.enc(prompt))[-CTX:];s=list(p);new=[]
    for _ in range(max_tokens):
        z,_=m(torch.tensor([s[-CTX:]]));v=int(z[0,-1].argmax())
        if v==tok.eos:break
        if v==tok.bos:break
        new.append(v);s.append(v)
    return tok.dec(new)
def free(m,tok,rows):
    results=[]
    for r in rows:
        v=generate(m,tok,r["prompt"]);results.append({"lang":r["lang"],"prompt":r["prompt"],"expected":r["answer"].strip(),"generated":v,"exact":v.strip().casefold()==r["answer"].strip().casefold()})
    return {"n":len(results),"correct":sum(x["exact"] for x in results),"by_lang":{l:{"n":sum(x["lang"]==l for x in results),"correct":sum(x["lang"]==l and x["exact"] for x in results)} for l in ("en","ru")},"rows":results}
def save(m,out,name,tokenizer):
    p=out/(name+".pt");torch.save({"schema":"janus.language.r26","config":m.config.to_dict(),"tokenizer":tokenizer,"state_dict":m.state_dict()},p);return sha256_file(p)
def main(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);torch.manual_seed(SEED);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    pin=preflight(PROMOTED);native,_=load_checkpoint(PROMOTED,pin);native.eval()
    j=Journal(out/"experience.sqlite");st=j.state({"checkpoint":pin});b=j.fork(0,st)
    data,prov=corpus(out);j.record(b,"corpus","SUCCESS",prov);print("R26_CORPUS "+json.dumps(prov),flush=True)
    byte=Bytes();bpe=train_bpe(data,out)
    trainqa=qa(data,"train")+basic_train();devqa=qa(data,"dev")[::4];examqa=qa(data,"exam")[::2];basic=exam_questions()
    assert not {r["prompt"] for r in trainqa}&{r["prompt"] for r in devqa+examqa+basic}
    results={};models={};weights={};trainlog={}
    # Frozen native baseline and same-budget byte continuation vs learned BPE scratch.
    results["native"]={"parameters":sum(p.numel() for p in native.parameters()),"dev_bpb":bpb(native,byte,data,"dev"),"exam_bpb":bpb(native,byte,data,"exam"),"grounded":free(native,byte,examqa),"general":free(native,byte,basic)}
    for name,tok,mod in (("native_continued",byte,copy.deepcopy(native)),("bpe_foundation",bpe,JanusTinyTransformer(JanusModelConfig(vocab_size=bpe.size,context_length=CTX,d_model=128,n_heads=4,n_layers=3)))):
        torch.manual_seed(SEED);rng=random.Random(SEED);stream=packed(data,tok,"train");opt=torch.optim.AdamW(mod.parameters(),lr=.0006,weight_decay=.01);hist=[];best=float("inf");state=None;start=time.process_time()
        for step in range(1,PRE+1):
            mod.train();x,y=batch(stream,rng);z,loss=mod(x,y);assert bool(loss.isfinite());opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(mod.parameters(),1.);opt.step()
            if step%200==0:
                v=bpb(mod,tok,data,"dev");score=sum(x["bits_per_byte"] for x in v.values())/2;hist.append({"step":step,"dev_bpb":v,"loss":float(loss.detach())});print("R26_PRE "+json.dumps({"model":name,**hist[-1]}),flush=True)
                if score<best:best=score;state=copy.deepcopy(mod.state_dict());beststep=step
        mod.load_state_dict(state);weights[name+"_pretrain"]=save(mod,out,name+"_pretrain",name);models[name+"_pretrain"]=(copy.deepcopy(mod),tok)
        ex=sft_examples(tok,trainqa);assert len(ex)>=100;opt=torch.optim.AdamW(mod.parameters(),lr=.0004);best=-1;state=None;sh=[]
        for step in range(1,SFT+1):
            mod.train();x,y=sft_batch(ex,rng);z,loss=mod(x,y);assert bool(loss.isfinite());opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(mod.parameters(),1.);opt.step()
            if step%100==0:
                v=free(mod,tok,devqa);p=bpb(mod,tok,data,"dev");score=(v["correct"],-sum(x["bits_per_byte"] for x in p.values()));sh.append({"step":step,"dev_exact":v["correct"],"dev_n":v["n"],"dev_bpb":p});print("R26_SFT "+json.dumps({"model":name,**sh[-1]}),flush=True)
                if state is None or score>best:best=score;state=copy.deepcopy(mod.state_dict());sftstep=step
        mod.load_state_dict(state);weights[name+"_sft"]=save(mod,out,name+"_sft",name);models[name+"_sft"]=(mod,tok)
        trainlog[name]={"pre_steps":PRE,"pre_selected":beststep,"sft_steps":SFT,"sft_selected":sftstep,"sft_examples":len(ex),"stream_tokens":{l:len(t) for l,t in stream.items()},"cpu_seconds":time.process_time()-start,"pre_history":hist,"sft_history":sh}
        j.record(b,name,"SUCCESS",trainlog[name])
    for name,(m,tok) in models.items():
        results[name]={"parameters":sum(p.numel() for p in m.parameters()),"dev_bpb":bpb(m,tok,data,"dev"),"exam_bpb":bpb(m,tok,data,"exam"),"grounded":free(m,tok,examqa),"general":free(m,tok,basic)}
        print("R26_RESULT "+json.dumps({"name":name,"parameters":results[name]["parameters"],"exam_bpb":results[name]["exam_bpb"],"grounded":{k:v for k,v in results[name]["grounded"].items() if k!="rows"},"general":{k:v for k,v in results[name]["general"].items() if k!="rows"}},ensure_ascii=False),flush=True)
    # The old native checkpoint remains byte-exact. New tokenization needs separate admission,
    # not a comparison of raw token NLL. Fixed anchor measured in normalized bits/byte.
    anchor=Path("janus_model/eval/JANUS_ANCHOR_EVAL-v1.txt").read_text()
    ad={"anchor":{"exam":[{"text":anchor[i:i+600]} for i in range(0,len(anchor),600)]}}
    retention={"native":bpb(native,byte,ad,"exam")["anchor"]}
    for name,(m,tok) in models.items():retention[name]=bpb(m,tok,ad,"exam")["anchor"]
    assert sha256_file(PROMOTED)==pin
    report={"schema":"janus.language.foundation.r26","parent_checkpoint":pin,"corpus":prov,"tokenizer":{"vocab":bpe.size,"sha256":sha256_file(out/"tokenizer.json"),"exact_exam_roundtrip":64},"training":trainlog,"weights":weights,"results":results,"anchor_bpb":retention,"production_changed":False,"gear_credit":None,"limits":"CPU pilot; real Wikipedia text, first qualifying docs not representative, possible near-duplicates or pretraining overlap. BPE scratch model has 3 layers vs 2 byte native; different vocab/context coverage; same step budget not matched FLOPs. Grounded title copying is bounded, 12 authored free questions not general intelligence. Greedy generation, no templates at inference. No external full benchmark or admission; old checkpoint untouched, no live deployment. Candidate weight distribution subject to corpus-license review."}
    report["receipt_sha256"]=sha(report);(out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2));j.record(b,"exam","SUCCESS",{"receipt":report["receipt_sha256"]})
    compact={**report,"results":{k:{**v,"grounded":{a:z for a,z in v["grounded"].items() if a!="rows"},"general":{a:z for a,z in v["general"].items() if a!="rows"},"sample":v["general"]["rows"][:2]+v["general"]["rows"][-2:]} for k,v in results.items()}}
    print("R26_REPORT "+json.dumps(compact,ensure_ascii=False,sort_keys=True),flush=True)
if __name__=="__main__":main(*sys.argv[1:])
