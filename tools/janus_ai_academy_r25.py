"""R2.5: learned token roles + event relation classifier + verified world state.
Synthetic bilingual grammar and new names/frames, with separate oracle/lexical controls.
No external model weights, no production writes or test training."""
import copy,hashlib,json,random,re,sys,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from janus_ai_academy_r2 import DigitCell,compose,make_pairs,metric,sha
from janus_ai_academy_r22 import subcompose
from janus_ai_academy_r24 import plan
from janus_model.checkpoint_admission import PROMOTED,preflight,sha256_file
from nimb_r2 import Journal
R2="6c0a111c0320582e1799c23b7ce2aed2aff6be4dee9b487dc09ea2f5e866bae6"
R22="296ce64bfc3f0f14f7573c1560007f5ac034bf7d2af223218beaa11a782af5df"
R23="32fbb2b3bfbfd748cad4792b3e0e48ab47742a58ed9a1817f2b3266e94866049"
R24="4735cf0a5b7ddcd2d64ff0f1be2bfe45b6618360702f24d130c6986078b65687"
ADD="135c569830392ab1c0a12ddc5db13171c1b3b174ae4e865d6a62837e87995ce2"
SUB="f3b0ae7023a1ce815738b30bc7c6d3bb0cd612c0067cb2b8d60a16d9b704c98f"
K=["INIT","ADD","SUB","TRANSFER","QUERY","HOLD"]
ROLES=["O","SUBJECT","RECIPIENT","AMOUNT","UNIT"]
# Slot labels are supervision in training only. The held-out adapter sees text alone.
# Names and templates differ between splits; entities and anaphora have bounded semantics.
TEMPLATES={
"train":[
[["{s} owns {n} {u}.","{s} begins with {n} {u}."],["{s} имеет {n} {u}.","{s} хранит {n} {u}."]],
[["{s} receives {n} {u}.","{s} adds {n} {u}."],["{s} получает {n} {u}.","{s} прибавляет {n} {u}."]],
[["{s} loses {n} {u}.","{s} removes {n} {u}."],["{s} теряет {n} {u}.","{s} убирает {n} {u}."]],
[["{s} gives {n} {u} to {r}.","{r} receives {n} {u} from {s}."],["{s} отдаёт {n} {u} персонажу {r}.","{r} получает {n} {u} от {s}."]],
[["How many {u} does {s} have?","What is the stock of {u} for {s}?"],["Сколько {u} у {s}?","Какой запас {u} у {s}?"]],
[["{s} does not add {n} {u}.","{s} multiplies {n} {u}."],["{s} не получает {n} {u}.","{s} умножает {n} {u}."]]],
"repair":[
[["{s} holds {n} {u} at first."],["{s} сначала имеет {n} {u}."]],
[["{s} gains {n} {u}."],["{s} приобретает {n} {u}."]],
[["{s} spends {n} {u}."],["{s} расходует {n} {u}."]],
[["{s} sends {r} {n} {u}."],["{s} передаёт персонажу {r} {n} {u}."]],
[["What quantity of {u} belongs to {s}?"],["Назови число {u} у {s}?"]],
[["{s} does not lose {n} {u}."],["{s} не отдаёт {n} {u}."]]],
"dev":[
[["Initially {s} owns {n} {u}."],["Изначально {s} имеет {n} {u}."]],
[["{s} gets {n} more {u}."],["{s} получает ещё {n} {u}."]],
[["{s} discards {n} {u}."],["{s} выбрасывает {n} {u}."]],
[["{s} hands {n} {u} to {r}."],["{s} передаёт {n} {u} персонажу {r}."]],
[["Tell me the remaining {u} of {s}?"],["Сколько теперь {u} у {s}?"]],
[["{s} compares {n} {u}."],["{s} сравнивает {n} {u}."]]],
"exam":[
[["At the start {s} has {n} {u}.","{s} initially holds {n} {u}."],["В начале {s} имеет {n} {u}.","{s} первоначально хранит {n} {u}."]],
[["{s} receives another {n} {u}.","{s} collects an extra {n} {u}."],["{s} получает дополнительно {n} {u}.","{s} пополняет запас на {n} {u}."]],
[["{s} uses up {n} {u}.","{s} loses another {n} {u}."],["{s} тратит {n} {u}.","{s} теряет ещё {n} {u}."]],
[["{r} gets {n} {u} from {s}.","{s} gives away {n} {u} to {r}."],["{r} получает ещё {n} {u} от {s}.","{s} отдаёт персонажу {r} {n} {u}."]],
[["How many {u} are held by {s}?","What is the current number of {u} for {s}?"],["Назови текущий запас {u} у {s}?","Каково количество {u} у {s}?"]],
[["{s} does not receive {n} {u}.","{s} merely mentions {n} {u}."],["{s} не теряет {n} {u}.","{s} только упоминает {n} {u}."]]]}
NAMES={"train":[["Alice","Bob","Clara"],["Анна","Борис","Вера"]],"repair":[["Mira","Noah","Dora"],["Ирина","Игорь","Даша"]],"dev":[["Zara","Liam","Ella"],["Лена","Олег","Эмма"]],"exam":[["Nora","Evan","Hugo"],["Маша","Павел","Глеб"]]}
UNITS=[["apples","books","coins"],["яблок","книг","монет"]]
PRON={"they","он","она","они"}
def toks(s):return re.findall(r"[^\W\d_]+|[0-9]+|[^\w\s]",s,re.UNICODE)
def sentence(split,k,l,rng,s,r,n,u):
    template=rng.choice(TEMPLATES[split][k][l]);mapping={"s":s,"r":r,"n":str(n),"u":u}
    text=template.format(**mapping);tokens=[];tags=[]
    for part in re.split(r"(\{[srnu]\})",template):
        if part in ("{s}","{r}","{n}","{u}"):
            v=toks(mapping[part[1]]);assert len(v)==1;tokens+=v;tags.append({"s":1,"r":2,"n":3,"u":4}[part[1]])
        else:
            v=toks(part);tokens+=v;tags += [0]*len(v)
    assert tokens==toks(text)
    return {"text":text,"kind":k,"tags":tags,"template":template}
def samples(split,seed,n):
    rng=random.Random(seed);rows=[]
    for k in range(len(K)):
        for l in (0,1):
            for i in range(n):
                s,r=rng.sample(NAMES[split][l],2)
                if i%5==0 and k in (1,2,3,4):s=("they" if l==0 else "они")
                rows.append(sentence(split,k,l,rng,s,r,rng.randrange(2,999),rng.choice(UNITS[l])))
    rng.shuffle(rows);return rows
def problems(split,seed,n,lengths):
    rng=random.Random(seed);out=[]
    for i in range(n):
        l=i%2;names=NAMES[split][l];u=rng.choice(UNITS[l]);st={s:rng.randrange(50000,90000) for s in names};ev=[];texts=[];last=None
        for s,v in st.items():
            texts.append(sentence(split,0,l,rng,s,names[0],v,u)["text"]);ev.append({"kind":"INIT","entity":s,"unit":u,"amount":v});last=s
        count=rng.choice(lengths);transfer=i%3!=0;coref=i%3!=1
        for j in range(count):
            s,r=rng.sample(names,2);k=3 if transfer and j==0 else rng.choice((1,2,3) if transfer else (1,2))
            if coref and j%2==1:s=last;r=rng.choice([x for x in names if x!=s])
            alias=("they" if l==0 else "они") if coref and j%2==1 else s
            v=rng.randrange(100,2000);texts.append(sentence(split,k,l,rng,alias,r,v,u)["text"])
            if k==1:st[s]+=v;ev.append({"kind":"ADD","entity":s,"unit":u,"amount":v})
            if k==2:st[s]-=v;ev.append({"kind":"SUB","entity":s,"unit":u,"amount":v})
            if k==3:
                st[s]-=v;st[r]+=v;ev.extend([{"kind":"SUB","entity":s,"unit":u,"amount":v},{"kind":"ADD","entity":r,"unit":u,"amount":v}])
            last=s
        target=rng.choice(names);hold=i%5==0
        if hold:texts.append(sentence(split,5,l,rng,target,names[0],101,u)["text"])
        texts.append(sentence(split,4,l,rng,target,names[0],0,u)["text"])
        out.append({"text":" ".join(texts),"graph":{"events":ev,"target":{"entity":target,"unit":u}},"gold":None if hold else st[target],"transfer":transfer,"coref":coref,"lang":l})
    return out
H=512;W=24;MAX=32
def hashed(s):
    s=s.lower();z=[0]*W
    if s.isdigit():s="<number>"
    grams=[s]+[s[i:i+k] for k in (2,3) for i in range(max(0,len(s)-k+1))]
    for i,g in enumerate(grams[:W]):z[i]=1+int.from_bytes(hashlib.blake2s(g.encode(),digest_size=4).digest(),"big")%H
    return z
def pack(texts):
    ids=[];sh=[];lens=[]
    for t in texts:
        ts=toks(t);assert 0<len(ts)<=MAX;lens.append(len(ts));ids.append([hashed(x) for x in ts]+[[0]*W]*(MAX-len(ts)))
        sh.append([[float(x.isdigit()),float(x[0].isupper()),float(x.lower() in PRON),float(bool(re.search("[а-яё]",x.lower()))),float(x in ".?"),float(x.lower() in set(sum(UNITS,[])))] for x in ts]+[[0]*6]*(MAX-len(ts)))
    return torch.tensor(ids),torch.tensor(sh),torch.tensor(lens)
class Cortex(nn.Module):
    def __init__(self):
        super().__init__();self.emb=nn.Embedding(H+1,32,padding_idx=0);self.rnn=nn.GRU(38,48,batch_first=True,bidirectional=True);self.role=nn.Linear(96,5);self.event=nn.Linear(96,6)
    def forward(self,ids,sh,lens):
        mask=ids.ne(0).unsqueeze(-1);z=(self.emb(ids)*mask).sum(2)/mask.sum(2).clamp_min(1)
        h,_=self.rnn(torch.cat((z,sh),-1));valid=torch.arange(MAX)[None,:]<lens[:,None];pool=(h*valid[:,:,None]).sum(1)/lens[:,None]
        return self.event(pool),self.role(h)
def train(m,rows,steps,seed,dev):
    rng=random.Random(seed);x,sh,l=pack([r["text"] for r in rows]);y=torch.tensor([r["kind"] for r in rows]);t=torch.tensor([r["tags"]+[-100]*(MAX-len(r["tags"])) for r in rows])
    opt=torch.optim.AdamW(m.parameters(),lr=.003);best=-1;state=None;history=[]
    for step in range(1,steps+1):
        m.train();ix=rng.sample(range(len(rows)),min(32,len(rows)));e,z=m(x[ix],sh[ix],l[ix]);loss=F.cross_entropy(e,y[ix])+F.cross_entropy(z.flatten(0,1),t[ix].flatten(),ignore_index=-100);opt.zero_grad();loss.backward();opt.step()
        if step%25==0:
            q=local_stats(m,dev);history.append({"step":step,**q})
            if q["joint"]>best:best=q["joint"];state=copy.deepcopy(m.state_dict())
    m.load_state_dict(state);return history
@torch.no_grad()
def predict(m,texts):
    m.eval();x,s,l=pack(texts);a,b=m(x,s,l);p=a.softmax(-1);q=b.softmax(-1)
    return [(int(p[i].argmax()),q[i,:int(l[i])].argmax(-1).tolist(),float(p[i].max()),float(q[i,:int(l[i])].max(-1).values.min())) for i in range(len(texts))]
def local_stats(m,rows):
    pred=predict(m,[r["text"] for r in rows]);e=sum(a==r["kind"] for (a,b,_,_),r in zip(pred,rows));s=sum(b==r["tags"] for (a,b,_,_),r in zip(pred,rows));j=sum(a==r["kind"] and b==r["tags"] for (a,b,_,_),r in zip(pred,rows))
    return {"n":len(rows),"event_correct":e,"roles_exact":s,"joint":j}
def lexical(text):
    ts=toks(text);s=text.lower()
    if re.search(r"\b(?:not|never|multipl\w*|compar\w*|mention\w*|не|умнож\w*|сравни\w*|упомина\w*)\b",s):k=5
    elif text.endswith("?"):k=4
    elif re.search(r"\b(?:gives|hands|sends|from|отдаёт|передаёт|от)\b",s):k=3
    elif re.search(r"\b(?:owns|begins|holds|has|initially|имеет|хранит)\b",s):k=0
    elif re.search(r"\b(?:receiv\w*|adds|gains|gets|collects|получ\w*|прибав\w*|приобрет\w*|пополня\w*)\b",s):k=1
    elif re.search(r"\b(?:los\w*|remov\w*|spends|discards|теря\w*|убира\w*|расход\w*|выбрасыва\w*|тратит)\b",s):k=2
    else:k=5
    names=[i for i,x in enumerate(ts) if (x[0].isupper() or x.lower() in PRON) and x.lower() not in {"at","initially","how","what","tell","в","изначально","сколько","назови","каково","какой"}]
    tags=[0]*len(ts)
    for i,x in enumerate(ts):
        if x.isdigit():tags[i]=3
        if x.lower() in sum(UNITS,[]):tags[i]=4
    if k==3 and len(names)==2:
        rev=bool(re.search(r"\b(?:from|от)\b",s));tags[names[0]]=2 if rev else 1;tags[names[1]]=1 if rev else 2
    elif len(names)==1:tags[names[0]]=1
    return k,tags,1.,1.
def graph(text,dec,th):
    if len(text)>3000 or re.search(r"\d[.,]\d|[-+*/]",text):return None
    ss=re.split(r"(?<=[.!?])\s+",text.strip())
    if len(ss)<2 or any(not x or len(toks(x))>MAX for x in ss):return None
    pp=dec(ss);events=[];known=set();last=None;target=None
    for i,(s,(k,t,ec,rc)) in enumerate(zip(ss,pp)):
        ts=toks(s)
        if k==5 or min(ec,rc)<th or re.search(r"\b(?:not|never|не|нельзя|multipl\w*|умнож\w*|compar\w*|сравни\w*|mention\w*|упомина\w*)\b",s.lower()):return None
        if len(ts)!=len(t):return None
        slots={j:[x for x,y in zip(ts,t) if y==j] for j in range(1,5)}
        required={1,4}|({3} if k!=4 else set())|({2} if k==3 else set())
        if any(len(v)!=(1 if j in required else 0) for j,v in slots.items()):return None
        a=slots[1][0];u=slots[4][0].lower()
        if u not in sum(UNITS,[]):return None
        if a.lower() in PRON:a=last
        if a is None or not a[0].isupper():return None
        if k==4:
            if i!=len(ss)-1 or not s.endswith("?") or (a,u) not in known:return None
            target={"entity":a,"unit":u};continue
        if i==len(ss)-1 or not s.endswith(".") or len(re.findall(r"[0-9]+",s))!=1:return None
        n=slots[3][0]
        if not n.isdigit() or len(n)>9:return None
        n=int(n)
        if k==0:
            if (a,u) in known:return None
            known.add((a,u))
        elif (a,u) not in known:return None
        if k==3:
            r=slots[2][0]
            if r==a or (r,u) not in known:return None
            events.extend([{"kind":"SUB","entity":a,"unit":u,"amount":n},{"kind":"ADD","entity":r,"unit":u,"amount":n}])
        else:events.append({"kind":K[k],"entity":a,"unit":u,"amount":n})
        last=a
    return {"events":events,"target":target} if target is not None else None
def evaluate(rows,add,sub,dec=None,th=0):
    details=[]
    for r in rows:
        g=r["graph"] if dec is None else graph(r["text"],dec,th)
        # Oracle invalid requests represented by HOLD, not silently solved.
        if dec is None and r["gold"] is None:g=None
        v,tr=plan(g,add,sub) if g is not None else (None,[])
        details.append({"text":r["text"],"prediction":v,"gold":r["gold"],"ok":v==r["gold"],"graph_exact":g==r["graph"] if r["gold"] is not None else g is None,"graph":g,"trace":tr,"transfer":r["transfer"],"coref":r["coref"]})
    return {"n":len(details),"correct":sum(d["ok"] for d in details),"positive":sum(d["gold"] is not None for d in details),"positive_correct":sum(d["ok"] and d["gold"] is not None for d in details),"graph_exact_positive":sum(d["graph_exact"] and d["gold"] is not None for d in details),"false_release":sum(d["gold"] is None and d["prediction"] is not None for d in details),"wrong_value":sum(d["gold"] is not None and d["prediction"] is not None and not d["ok"] for d in details),"transfer_correct":sum(d["ok"] and d["gold"] is not None and d["transfer"] for d in details),"transfer_n":sum(d["gold"] is not None and d["transfer"] for d in details),"coref_correct":sum(d["ok"] and d["gold"] is not None and d["coref"] for d in details),"coref_n":sum(d["gold"] is not None and d["coref"] for d in details),"details":details}
def short(d):return {k:v for k,v in d.items() if k!="details"}
def main(p2,p22,p23,p24,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);p2,p22,p23,p24=map(Path,(p2,p22,p23,p24))
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(551)
    def verify(p,w):
        d=json.loads((p/"report.json").read_text());assert d["receipt_sha256"]==w==sha({k:v for k,v in d.items() if k!="receipt_sha256"});return d
    r2,r22,r23,r24=[verify(p,w) for p,w in ((p2,R2),(p22,R22),(p23,R23),(p24,R24))]
    def load(p,w):
        assert sha256_file(p)==w;m=DigitCell();m.load_state_dict(torch.load(p,weights_only=True)["state"]);return m.eval()
    add=load(p2/"learned_digit_cell.pt",ADD);sub=load(p22/"subtraction.pt",SUB)
    pin=preflight(PROMOTED);assert all(r["checkpoint"]==pin for r in (r2,r22,r23,r24))
    j=Journal(out/"experience.sqlite");state=j.state({"checkpoint":pin});branch=j.fork(0,state)
    tr=samples("train",551,32);repair=samples("repair",552,16);dev=samples("dev",553,16);exam=samples("exam",554,24)
    dg=problems("dev",555,48,[2,3]);eg=problems("exam",556,120,[4,5,6,7])
    sets=[{r["template"] for r in z} for z in (tr,repair,dev,exam)]
    assert all(not a&b for i,a in enumerate(sets) for b in sets[i+1:])
    split={k:{"n":len(v),"sha256":sha(v)} for k,v in (("train",tr),("repair",repair),("dev",dev),("exam_sentences",exam),("dev_world",dg),("exam_world",eg))}
    j.record(branch,"prior_failure","FAILURE",{"receipt":R24,"positive_correct":0,"external":0});j.record(branch,"plan","SUCCESS",split)
    m=Cortex();history={"initial":train(m,tr,200,551,dev)}
    rp=predict(m,[r["text"] for r in repair]);errors=[r for r,(a,b,_,_) in zip(repair,rp) if a!=r["kind"] or b!=r["tags"]]
    models={"initial":copy.deepcopy(m),"uniform":copy.deepcopy(m),"error_replay":copy.deepcopy(m)}
    for name,rr in (("uniform",tr+repair),("error_replay",tr+repair+errors*2)):history[name]=train(models[name],rr,100,552,dev)
    grid=[];weights={}
    for name,mod in models.items():
        f=out/(name+".pt");torch.save({"state":mod.state_dict(),"schema":"academy.r25.cortex"},f);weights[name]=sha256_file(f)
        for th in (.0,.4,.6,.8,.95,1.01):
            z=evaluate(dg,add,sub,lambda ss,m=mod:predict(m,ss),th);grid.append({"model":name,"threshold":th,**short(z)})
    chosen=max(grid,key=lambda z:(z["false_release"]==0 and z["wrong_value"]==0,z["positive_correct"],z["graph_exact_positive"],z["correct"],-z["wrong_value"],-z["false_release"]))
    forecast={"method":"development end-to-end rate","estimate":chosen["correct"]/len(dg),"selected":chosen,"tachyon":None,"reason":"new metric, no comparable calibrated history"}
    (out/"forecast_before_exam.json").write_text(json.dumps(forecast,indent=2));j.record(branch,"forecast","DEFERRED",forecast)
    res={"oracle_graph":evaluate(eg,add,sub),"lexical":evaluate(eg,add,sub,lambda ss:[lexical(s) for s in ss])}
    stats={}
    for name,mod in models.items():
        stats[name]=local_stats(mod,exam);res[name]=evaluate(eg,add,sub,lambda ss,m=mod:predict(m,ss))
    selected=models[chosen["model"]];res["selected"]=evaluate(eg,add,sub,lambda ss:predict(selected,ss),chosen["threshold"])
    # Probe actual transfer invariant on accepted positive graph traces.
    conservation=[]
    for d in res["selected"]["details"]:
        if d["prediction"] is None:continue
        t=d["trace"]
        for i in range(len(t)-1):
            a,b=t[i:i+2]
            if a["kind"]=="SUB" and b["kind"]=="ADD" and a["entity"]!=b["entity"] and a["unit"]==b["unit"] and a["amount"]==b["amount"]:
                conservation.append(a["before"]+b["before"]==a["after"]+b["after"])
    examples=[{"question":d["text"],"answer":d["prediction"],"trace":d["trace"]} for d in res["selected"]["details"] if d["ok"] and d["prediction"] is not None][:3]
    oldp=make_pairs(514,512,4,8)+sorted({(10**d-1,k) for d in range(4,10) for k in range(1,17)})
    subp=[tuple(sorted(p,reverse=True)) for p in make_pairs(526,512,4,8)]+[(10**k,i) for k in range(4,10) for i in range(1,17)]
    ar=metric(add,oldp)["correct"];sr=sum(v==a-b for v,(a,b) in zip(subcompose(sub,subp),subp));assert ar==sr==608
    external={}
    try:
        from datasets import load_dataset
        name="openai/gsm8k";rev=r24["external"]["revision"];assert rev==r23["external"]["revision"]
        ds=load_dataset(name,"main",split="test",revision=rev)
        excluded={x["id"] for r in (r23,r24) for x in r["external"]["rows"]};assert len(excluded)==64
        rr=sorted(((i,r) for i,r in enumerate(ds) if i not in excluded),key=lambda z:hashlib.sha256(("ACADEMY-R25:"+str(z[0])).encode()).hexdigest())[:32];records=[]
        for i,r in rr:
            g=graph(r["question"],lambda ss:predict(selected,ss),chosen["threshold"]);v,t=plan(g,add,sub) if g else (None,[])
            gold=r["answer"].split("####")[-1].strip().replace(",","");records.append({"id":i,"prediction":v,"gold":gold,"correct":v is not None and str(v)==gold})
        external={"dataset":name,"revision":rev,"n":len(records),"correct":sum(x["correct"] for x in records),"held":sum(x["prediction"] is None for x in records),"excluded":len(excluded),"rows":records}
    except Exception as e:external={"status":"HOLD","error_type":type(e).__name__,"reason":str(e)[:250]}
    z=res["selected"];base=res["lexical"];lost=sum(a["ok"] and not b["ok"] for a,b in zip(base["details"],z["details"]))
    gate=z["false_release"]==0 and z["wrong_value"]==0 and lost==0 and z["positive_correct"]>base["positive_correct"] and z["graph_exact_positive"]==z["positive_correct"] and res["oracle_graph"]["correct"]==len(eg)
    assert sha256_file(PROMOTED)==pin and sha256_file(p2/"learned_digit_cell.pt")==ADD and sha256_file(p22/"subtraction.pt")==SUB
    j.record(branch,"assessment","SUCCESS" if gate else "FAILURE",short(z));before=j.memory();j.restore(branch,state,"rollback");assert j.memory()==before
    report={"schema":"academy.r25","parents":[R2,R22,R23,R24],"checkpoint":pin,"split":split,"parameters":sum(p.numel() for p in selected.parameters()),"repair_errors":len(errors),"history":history,"weights":weights,"grid":grid,"chosen":chosen,"forecast":forecast,"local":stats,"results":res,"retention":{"addition":ar,"subtraction":sr,"n_each":608},"transfer_conservation":{"correct":sum(conservation),"n":len(conservation),"scope":"adjacent matching SUB/ADD trace pairs, not all semantic transfers"},"aura":{"samples":examples,"scope":"grounded state trace; no free speech"},"external":external,"lost_vs_lexical":lost,"research_gate":gate,"production_changed":False,"gear_credit":None,"limits":"Authored grammar and known unit vocabulary; shape features, pronoun resolution to previous logical subject and typed graph assembly are explicit algorithms. GRU learns event types and token roles jointly, not unrestricted semantics. Different test names/templates and longer sequences, but not independent blind. Oracle structured inputs give true events and unsupported status. External 32-item GSM8K unfiltered sample not official score. No live native organ integration, no new native weights or free generation; no PC or paid API."}
    report["receipt_sha256"]=sha(report);(out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("ACADEMY_R25 "+json.dumps({**report,"results":{k:short(v) for k,v in res.items()},"external":{k:v for k,v in external.items() if k!="rows"}},ensure_ascii=False,sort_keys=True),flush=True)
if __name__=="__main__":main(*sys.argv[1:])
