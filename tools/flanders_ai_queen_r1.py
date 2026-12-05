"""AI QUEEN R1: common 0-shot pilot, 4 public task sets, no training.
Fixed 24 items per task, raw and character-normalized choice likelihood.
Native / ARC retrieval hybrid and compact external models. No Gear credit."""
import gc,hashlib,json,math,random,re,sys,time,collections
from pathlib import Path
import torch
from torch.nn import functional as F
from flanders_house_r1 import DATA,DATA_REV,REF,REF_REV,sha,native_ll
from janus_model.model import ByteTokenizer as T
from janus_model.train_registry import load_checkpoint
from janus_model.checkpoint_admission import PROMOTED,preflight,sha256_file
from nimb_r2 import Journal
N=24
F1="acb5f01d9363a8b6d9da9ee027c2c6015e681f435564b3819f8cae1ab10f2fce"
R2="ef2fdfc504785a246ca67b74e583447fa4aa0db33d77c637c2a20fbc2166fbb6"
def verify(path,expected):
    d=json.loads(Path(path).read_text());assert d["receipt_sha256"]==expected==sha({k:v for k,v in d.items() if k!="receipt_sha256"});return d
def words(s):return re.findall(r"[a-z0-9]+",s.lower())
def argmax(x):return max(range(len(x)),key=lambda i:x[i])
def norm(x):
    x=torch.tensor(x,dtype=torch.float64);return ((x-x.mean())/x.std(unbiased=False).clamp_min(1e-8)).tolist()
def main(prior,r2,out):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer,AutoModelForCausalLM
    torch.set_num_threads(2);torch.manual_seed(199);torch.use_deterministic_algorithms(True)
    out=Path(out);out.mkdir(parents=True,exist_ok=True);api=HfApi()
    f=verify(prior,F1);r=verify(r2,R2);assert r["selected"]["mode"]=="base_fusion" and r["selected"]["weight"]==2
    pin=preflight(PROMOTED);assert pin==f["checkpoint"]==r["checkpoint"]
    base,_=load_checkpoint(PROMOTED,pin);base.eval()
    tasks={};revs={};excluded=set(f["contract"]["sample_ids"])
    def pick(name,rows):
        eligible=[x for x in rows if len(x["answers"])>=2 and len(set(x["answers"]))==len(x["answers"]) and 0<=x["gold"]<len(x["answers"]) and all(0<len(a.encode())<=base.config.context_length for a in x["answers"])]
        chosen=sorted(eligible,key=lambda x:hashlib.sha256(("AIQUEEN-R1:"+name+":"+x["id"]).encode()).hexdigest())[:N]
        assert len(chosen)==N and len({x["id"] for x in chosen})==N
        tasks[name]=chosen
    for config in ("ARC-Easy","ARC-Challenge"):
        ds=load_dataset(DATA,config,split="test",revision=DATA_REV)
        pick(config,[{"id":x["id"],"ctx":"Question: "+x["question"]+"\nAnswer:","question":x["question"],"answers":[" "+a for a in x["choices"]["text"]],"gold":x["choices"]["label"].index(x["answerKey"])} for x in ds if x["id"] not in excluded])
        revs[config]={"dataset":DATA,"revision":DATA_REV,"config":config,"split":"test","population":len(ds)}
    # WinoGrande and HellaSwag use validation because test labels are hidden.
    for name,dsid,config in (("WinoGrande","allenai/winogrande","winogrande_xl"),("HellaSwag","Rowan/hellaswag",None)):
        revision=api.dataset_info(dsid).sha;assert len(revision)==40
        ds=load_dataset(dsid,config,split="validation",revision=revision) if config else load_dataset(dsid,split="validation",revision=revision)
        rows=[]
        for i,x in enumerate(ds):
            if name=="WinoGrande":
                left,sep,right=x["sentence"].partition("_")
                if not sep:continue
                ctx=left.rstrip();answers=[" "+a+right for a in (x["option1"],x["option2"])];gold=int(x["answer"])-1
            else:
                ctx=x["ctx"].rstrip();answers=[" "+a for a in x["endings"]];gold=int(x["label"])
            rows.append({"id":str(i),"ctx":ctx,"answers":answers,"gold":gold})
        pick(name,rows);revs[name]={"dataset":dsid,"revision":revision,"config":config,"split":"validation","population":len(ds)}
    contract={"schema":"janus.ai_queen.r1","tasks":revs,"ids":{k:[x["id"] for x in v] for k,v in tasks.items()},"data_sha256":sha(tasks),"n_per_task":N,"normalization":"sum conditional log probability / continuation Unicode chars excluding initial separator space","score":"1000 * correct_norm / total","precision":"float32 CPU 2 torch threads","fewshot":0,"native_context":base.config.context_length,"scope":"deterministic answer-length-eligible public subset, not official full harness"}
    cs=sha(contract);(out/"contract.json").write_text(json.dumps(contract,indent=2))
    j=Journal(out/"experience.sqlite");s=j.state({"checkpoint":pin});b=j.fork(0,s);j.record(b,"contract","SUCCESS",{"sha256":cs})
    def evaluate(name,fn,parameters,revision,hybrid=False):
        reports={};cpu=time.process_time();wall=time.monotonic()
        for task,rows in tasks.items():
            results=[]
            for x in rows:
                raw=fn(x);scores=[a/max(1,len(t.lstrip(" "))) for a,t in zip(raw,x["answers"])]
                assert all(math.isfinite(a) for a in raw)
                pn=argmax(scores);pr=argmax(raw)
                results.append({"id":x["id"],"gold":x["gold"],"pred":pr,"pred_norm":pn,"scores":raw,"scores_norm":scores})
            reports[task]={"n":len(rows),"correct":sum(x["pred"]==x["gold"] for x in results),"correct_norm":sum(x["pred_norm"]==x["gold"] for x in results),"rows":results}
        total=sum(x["n"] for x in reports.values());ok=sum(x["correct_norm"] for x in reports.values())
        return {"name":name,"parameters":parameters,"revision":revision,"tasks":reports,"correct_norm":ok,"correct":sum(x["correct"] for x in reports.values()),"n":total,"score":1000*ok/total,"cpu_seconds":time.process_time()-cpu,"wall_seconds":time.monotonic()-wall,"hybrid":hybrid}
    results=[];failures={}
    def record(d):
        results.append(d);j.record(b,d["name"],"SUCCESS",{k:v for k,v in d.items() if k!="tasks"})
        (out/"partial.json").write_text(json.dumps({"contract_sha256":cs,"results":results,"failures":failures},indent=2));print("AIQUEEN_ROW "+json.dumps({**{k:v for k,v in d.items() if k!="tasks"},"tasks":{k:{a:v for a,v in x.items() if a!="rows"} for k,x in d["tasks"].items()}},sort_keys=True),flush=True)
    with torch.no_grad():
        record(evaluate("JANUS Native",lambda x:[native_ll(base,x["ctx"],a) for a in x["answers"]],sum(p.numel() for p in base.parameters()),pin))
        # R2 lexical retrieval fusion fixed on prior dev; only applied to ARC.
        bank=list(load_dataset(DATA,"ARC-Easy",split="train",revision=DATA_REV));eq={" ".join(words(x["question"])) for k in ("ARC-Easy","ARC-Challenge") for x in tasks[k]}
        bank=sorted([x for x in bank if " ".join(words(x["question"])) not in eq],key=lambda x:x["id"])
        docs=[collections.Counter(words(x["question"])) for x in bank];df=collections.Counter(w for d in docs for w in d)
        def weight(d):return {w:(1+math.log(n))*math.log(1+len(docs)/(1+df[w])) for w,n in d.items()}
        vec=[weight(x) for x in docs];ns=[math.sqrt(sum(v*v for v in x.values())) or 1 for x in vec]
        evidence=[set(words(x["choices"]["text"][x["choices"]["label"].index(x["answerKey"])])) for x in bank]
        def hybrid(x):
            raw=[native_ll(base,x["ctx"],a) for a in x["answers"]]
            if "question" not in x:return raw
            q=weight(collections.Counter(words(x["question"])));qn=math.sqrt(sum(v*v for v in q.values())) or 1
            sim=[sum(v*u.get(k,0) for k,v in q.items())/(qn*n) for u,n in zip(vec,ns)]
            ii=sorted(range(len(sim)),key=lambda i:(-sim[i],bank[i]["id"]))[:5]
            rets=[]
            for a in x["answers"]:
                aw=set(words(a));rets.append(sum(sim[i]*len(aw&evidence[i])/max(1,len(aw|evidence[i])) for i in ii))
            lens=[max(1,len(a.lstrip(" "))) for a in x["answers"]]
            return [(a+2*c)*l for a,c,l in zip(norm([v/l for v,l in zip(raw,lens)]),norm(rets),lens)]
        record(evaluate("JANUS ARC Fusion",hybrid,sum(p.numel() for p in base.parameters()),pin,True))
        # A reproducible random baseline, not a model. Uniform normalized ranking.
        rng=random.Random(199);record(evaluate("Random baseline",lambda x:[float(rng.random())*max(1,len(a.lstrip(" "))) for a in x["answers"]],0,"seed199"))
    models=[("DistilGPT2","distilbert/distilgpt2",None),("SmolLM2-135M",REF,REF_REV),("Qwen2.5-0.5B","Qwen/Qwen2.5-0.5B",None)]
    for name,modelid,revision in models:
        try:
            revision=revision or api.model_info(modelid).sha;assert len(revision)==40
            t=AutoTokenizer.from_pretrained(modelid,revision=revision,trust_remote_code=False)
            m=AutoModelForCausalLM.from_pretrained(modelid,revision=revision,trust_remote_code=False,use_safetensors=True,torch_dtype=torch.float32).eval()
            def ll(x):
                c=t.encode(x["ctx"],add_special_tokens=False);ss=[]
                for answer in x["answers"]:
                    a=t.encode(answer,add_special_tokens=False);assert a
                    ids=([t.bos_token_id] if t.bos_token_id is not None else [])+c+a;z=m(torch.tensor([ids[:-1]])).logits[0,-len(a):]
                    ss.append(float(F.log_softmax(z,dim=-1).gather(1,torch.tensor(a)[:,None]).sum()))
                return ss
            with torch.no_grad():record(evaluate(name,ll,sum(p.numel() for p in m.parameters()),revision))
            del m,t;gc.collect()
        except Exception as e:
            failures[name]={"error_type":type(e).__name__,"reason":str(e)[:300]};print("AIQUEEN_MODEL_HOLD "+json.dumps({name:failures[name]}),flush=True)
    assert sha256_file(PROMOTED)==pin
    report={"schema":"janus.ai_queen.report.r1","contract":contract,"contract_sha256":cs,"checkpoint":pin,"results":sorted(results,key=lambda x:-x["score"]),"failures":failures,"production_changed":False,"gear_credit":None,"limits":"24 per task, 96 total. Fixed answer-length eligibility biases subset. Public tasks; possible contamination. Different context and parameter budgets, not official harness. Native byte context truncated; reference uses separate continuation tokenization. Fusion uses train-only lexical retrieval on ARC, not a standalone neural model; raw fusion scores not likelihood, raw metric only for native/external. Random baseline normalized ranking uniform; raw metric not meaningful. No live whole-organism score or external frontier results. CPU wall excludes model download/load and retrieval index construction."}
    report["receipt_sha256"]=sha(report);(out/"report.json").write_text(json.dumps(report,indent=2))
    print("AIQUEEN_R1 "+json.dumps({**{k:v for k,v in report.items() if k!="results"},"results":[{**{k:v for k,v in d.items() if k!="tasks"},"tasks":{k:{a:v for a,v in x.items() if a!="rows"} for k,x in d["tasks"].items()}} for d in report["results"]]},sort_keys=True),flush=True)
if __name__=="__main__":main(*sys.argv[1:])
