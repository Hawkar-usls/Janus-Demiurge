"""Semantic Paradox R1. Authored bilingual controlled evidence task, NOT causal discovery.
Hypotheses stipulated mutually exclusive, evidence treated as verified by experiment.
No socioeconomic inference. No production writes."""
import hashlib,json,random,sys,copy,itertools
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from nimb_r2 import Journal
CLASSES=["A","B","UNKNOWN","CONFLICT"]
DOMAINS={
"train":[("lamp is dark","лампа не горит"),("pump stopped","насос остановился"),("file missing","файл отсутствует"),("room is cold","в комнате холодно")],
"dev":[("sensor is silent","датчик молчит"),("motor is slow","мотор вращается медленно")],
"exam":[("server unavailable","сервер недоступен"),("plant wilted","растение увяло"),("signal delayed","сигнал запаздывает"),("water level fell","уровень воды упал")]}
FORMS={
"train":[["Evidence supports {h}.","Evidence refutes {h}.","Unrelated record {n}."],["Свидетельство подтверждает {h}.","Свидетельство опровергает {h}.","Посторонняя запись {n}."]],
"dev":[["The finding supports {h}.","The finding rules out {h}.","Unrelated note {n}."],["Данные подтверждают {h}.","Данные исключают {h}.","Посторонняя заметка {n}."]],
"exam":[["The inspection confirms {h}.","The inspection contradicts {h}.","A separate log entry {n}."],["Проверка подтверждает {h}.","Проверка противоречит {h}.","Отдельная запись журнала {n}."]]}
def sha(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()
def truth(flags):
    ap,an,bp,bn=map(bool,flags)
    if (ap and an) or (bp and bn) or (ap and bp):return 3
    if ap:return 0
    if bp:return 1
    return 2
def make(split,seed,repeats):
    rng=random.Random(seed);rows=[]
    for i,obs in enumerate(DOMAINS[split]):
      for lang in (0,1):
       for rep in range(repeats):
        group=f"{split}:{i}:{lang}:{rep}"
        for flags in itertools.product((0,1),repeat=4):
         evidence=[]
         for k,on in enumerate(flags):
          if on:
           for _ in range(rng.randint(1,3)):
            evidence.append({"hypothesis":"AB"[k//2],"polarity":"support" if k%2==0 else "refute"})
         for _ in range(rng.randint(1,4)):evidence.append({"hypothesis":None,"polarity":"irrelevant","number":rng.randrange(1000,9999)})
         rng.shuffle(evidence)
         forms=FORMS[split][lang]
         lines=[forms[2].format(n=e["number"]) if e["hypothesis"] is None else forms[int(e["polarity"]=="refute")].format(h=e["hypothesis"]) for e in evidence]
         prefix=("Observation: " if lang==0 else "Наблюдение: ")+obs[lang]+"."
         rows.append({"group":group,"domain":i,"language":lang,"observation":prefix,"evidence":evidence,"text":prefix+" "+" ".join(lines),"flags":list(flags),"gold":truth(flags)})
    rng.shuffle(rows);return rows
def structured(rows):
    result=[]
    for r in rows:
        counts=[0]*5
        for e in r["evidence"]:
            k=4 if e["hypothesis"] is None else 2*"AB".index(e["hypothesis"])+int(e["polarity"]=="refute")
            counts[k]+=1
        result.append([float(v) for v in counts])
    return torch.tensor(result)
DIM=1024
def encode(text):
    z=torch.zeros(DIM);s=" ".join(text.casefold().split())
    for k in (2,3,4):
      for i in range(len(s)-k+1):
        h=int.from_bytes(hashlib.blake2s(s[i:i+k].encode(),digest_size=4).digest(),"big")%DIM;z[h]+=1
    return z/z.norm().clamp_min(1)
def text_tensor(rows,field="text"):return torch.stack([encode(r[field]) for r in rows])
def labels(rows):return torch.tensor([r["gold"] for r in rows])
def assess(p,rows):
    y=labels(rows);pred=p.argmax(1);ok=pred==y;by={}
    for k,c in enumerate(CLASSES):
        mask=y==k;by[c]={"correct":int((ok&mask).sum()),"n":int(mask.sum())}
    return {"n":len(rows),"correct":int(ok.sum()),"by_class":by,"brier":float(((p-F.one_hot(y,4))**2).sum(1).mean()),"false_certainty":int(((y>=2)&(pred<2)).sum()),"predictions":pred.tolist()}
def fit(x,y,dx,dy,seed):
    torch.manual_seed(seed);rng=random.Random(seed)
    model=nn.Sequential(nn.Linear(x.shape[1],64),nn.GELU(),nn.Linear(64,4))
    init=copy.deepcopy(model);opt=torch.optim.AdamW(model.parameters(),lr=.004);best=-1;state=None;history=[]
    for i in range(1,401):
        ix=rng.sample(range(len(x)),64)
        loss=F.cross_entropy(model(x[ix]),y[ix]);opt.zero_grad();loss.backward();opt.step()
        if i%50==0:
            with torch.no_grad():n=int((model(dx).argmax(1)==dy).sum())
            history.append({"step":i,"dev_correct":n,"loss":float(loss.detach())})
            if n>best:best=n;state=copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    # Fit temperature only on dev, never exam. Brier on exam is a calibration probe.
    with torch.no_grad():
        z=model(dx);temps=[.5,.75,1.,1.5,2.,3.];t=min(temps,key=lambda v:float(F.cross_entropy(z/v,dy)))
    return model.eval(),init.eval(),t,history
def swaps(rows):
    # Actual label invariant across hypothesis names, and evidence-free abstention.
    rr=[]
    for r in rows:
        e=[{**v,"hypothesis":None if v["hypothesis"] is None else {"A":"B","B":"A"}[v["hypothesis"]]} for v in r["evidence"]]
        f=r["flags"][2:]+r["flags"][:2]
        rr.append({**r,"evidence":e,"flags":f,"gold":truth(f)})
    return rr
def main(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    tr=make("train",801,8);dev=make("dev",802,4);exam=make("exam",803,5)
    assert not ({r["observation"] for r in tr}&{r["observation"] for r in dev+exam})
    split={k:{"n":len(v),"sha256":sha(v)} for k,v in (("train",tr),("dev",dev),("exam",exam))}
    (out/"corpus.json").write_text(json.dumps({"train":tr,"dev":dev,"exam":exam},ensure_ascii=False,indent=2))
    journal=Journal(out/"experience.sqlite");s=journal.state({"experiment":"semantic-paradox-r1"});b=journal.fork(0,s)
    journal.record(b,"contract","SUCCESS",split)
    results={};models={};forecasts={}
    prior=F.one_hot(labels(tr),4).float().mean(0);results["class_prior"]=assess(prior.repeat(len(exam),1),exam)
    results["unknown_only"]=assess(F.one_hot(torch.full((len(exam),),2),4).float(),exam)
    for name,fn in (("structured",structured),("text",text_tensor),("observation_only",lambda rows:text_tensor(rows,"observation"))):
        x,dx,ex=map(fn,(tr,dev,exam));m,initial,t,h=fit(x,labels(tr),dx,labels(dev),804)
        with torch.no_grad():
            forecasts[name]={"temperature":t,"dev":{k:v for k,v in assess((m(dx)/t).softmax(1),dev).items() if k!="predictions"}}
        (out/"forecast_before_exam.json").write_text(json.dumps(forecasts,indent=2))
        with torch.no_grad():
            results[name]=assess((m(ex)/t).softmax(1),exam);results[name+"_untrained"]=assess(initial(ex).softmax(1),exam)
        p=out/(name+".pt");torch.save({"state":m.state_dict(),"temperature":t,"input_dim":x.shape[1],"classes":CLASSES},p)
        models[name]={"history":h,"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"parameters":sum(v.numel() for v in m.parameters())}
        if name=="structured":
            with torch.no_grad():
                sw=swaps(exam);p=(m(structured(sw))/t).softmax(1);results["hypothesis_swap"]=assess(p,sw)
                orig=results[name]["predictions"];results["hypothesis_swap"]["equivariant"]=sum(({0:1,1:0,2:2,3:3}[a])==z for a,z in zip(orig,p.argmax(1).tolist()))
                empty=[{**r,"evidence":[],"gold":2,"flags":[0]*4} for r in exam];results["evidence_removed"]=assess((m(structured(empty))/t).softmax(1),empty)
    # Explicit independent executable control uses evidence counts, not original labels.
    counts=structured(exam)
    symbolic=[]
    for ap,an,bp,bn,noise in counts.tolist():
        symbolic.append(3 if (ap>0 and (an>0 or bp>0)) or (bp>0 and bn>0) else 0 if ap>0 else 1 if bp>0 else 2)
    results["symbolic"]=assess(F.one_hot(torch.tensor(symbolic),4).float(),exam)
    for name,r in results.items():
        journal.record(b,name,"SUCCESS" if r["correct"]==r["n"] else "FAILURE",{k:v for k,v in r.items() if k!="predictions"})
    before=journal.memory();journal.restore(b,s,"rollback");assert journal.memory()==before
    # Preserve all predictions, including errors, and alternatives.
    report={"schema":"janus.semantic_paradox.r1","split":split,"models":models,"forecasts":forecasts,"results":results,"production_changed":False,"gear_credit":None,"limits":"Synthetic stipulated exclusive hypotheses and explicit evidence polarity. All 16 primitive flag patterns occur in training. New domains, repetitions and text frames; not independently blinded. Structured input supplies evidence roles; not causal extraction from arbitrary text. Text arm learns from raw strings. Calibration dev-only, not live TACHYON integration. NIMB original isolated research journal; no native model update or free speech."}
    report["receipt_sha256"]=sha(report);(out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("SEMANTIC_PARADOX_R1 "+json.dumps({**report,"results":{k:{a:v for a,v in r.items() if a!="predictions"} for k,r in results.items()}},ensure_ascii=False),flush=True)
if __name__=="__main__":main(sys.argv[1])
