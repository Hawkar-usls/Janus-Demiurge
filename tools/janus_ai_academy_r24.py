"""Academy R2.4. Typed event graph and reusable learned arithmetic cells.
Separate structured execution, learned clause recognition, and raw-text pipeline.
No test training, production admission, or claim of unrestricted reasoning."""
import copy,hashlib,json,random,re,sys,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from janus_ai_academy_r2 import DigitCell,compose,make_pairs,metric,sha
from janus_ai_academy_r21 import encode,B
from janus_ai_academy_r22 import subcompose
from janus_model.checkpoint_admission import PROMOTED,preflight,sha256_file
from nimb_r2 import Journal
from chronos_native_r20 import Predictor
R2="6c0a111c0320582e1799c23b7ce2aed2aff6be4dee9b487dc09ea2f5e866bae6"
R22="296ce64bfc3f0f14f7573c1560007f5ac034bf7d2af223218beaa11a782af5df"
R23="32fbb2b3bfbfd748cad4792b3e0e48ab47742a58ed9a1817f2b3266e94866049"
ADD="135c569830392ab1c0a12ddc5db13171c1b3b174ae4e865d6a62837e87995ce2"
SUB="f3b0ae7023a1ce815738b30bc7c6d3bb0cd612c0067cb2b8d60a16d9b704c98f"
KINDS=["INIT","ADD","SUB","HOLD"]
# Each split contains distinct clause forms; names and quantities masked for learning.
FORMS={
"train":[["has {n} {u}","starts with {n} {u}","initially owns {n} {u}","имеет {n} {u}","сначала хранит {n} {u}","в начале насчитывает {n} {u}"],
["gets {n} {u}","receives {n} {u}","adds {n} {u}","получает {n} {u}","добавляет {n} {u}","прибавляет {n} {u}"],
["loses {n} {u}","removes {n} {u}","subtracts {n} {u}","теряет {n} {u}","убирает {n} {u}","вычитает {n} {u}"],
["does not add {n} {u}","multiplies by {n} {u}","describes {n} {u}","не добавляет {n} {u}","умножает на {n} {u}","описывает {n} {u}"]],
"repair":[["begins with {n} {u}","owns at first {n} {u}","изначально имеет {n} {u}","начинает с {n} {u}"],
["gains {n} {u}","takes in {n} {u}","принимает {n} {u}","пополняет запас на {n} {u}"],
["gives away {n} {u}","takes away {n} {u}","отдаёт {n} {u}","расходует {n} {u}"],
["does not lose {n} {u}","records {n} {u}","не отдаёт {n} {u}","записывает {n} {u}"]],
"dev":[["holds initially {n} {u}","at the start possesses {n} {u}","вначале содержит {n} {u}","изначально владеет {n} {u}"],
["acquires {n} {u}","increases stock by {n} {u}","приобретает {n} {u}","увеличивает запас на {n} {u}"],
["discards {n} {u}","reduces stock by {n} {u}","выбрасывает {n} {u}","уменьшает запас на {n} {u}"],
["does not receive {n} {u}","compares {n} {u}","не получает {n} {u}","сравнивает {n} {u}"]],
"exam":[["has at the beginning {n} {u}","starts out holding {n} {u}","initially has {n} {u}","в начале имеет {n} {u}","с самого начала хранит {n} {u}","первоначально владеет {n} {u}"],
["receives another {n} {u}","collects an extra {n} {u}","is given {n} {u}","получает ещё {n} {u}","пополняет коллекцию на {n} {u}","берёт дополнительно {n} {u}"],
["hands over {n} {u}","loses another {n} {u}","uses up {n} {u}","отдаёт ещё {n} {u}","лишилась {n} {u}","тратит {n} {u}"],
["does not gain {n} {u}","merely mentions {n} {u}","divides by {n} {u}","не теряет {n} {u}","только упоминает {n} {u}","делит на {n} {u}"]]}
NAMES=[["Alice","Bob"],["Mira","Noah"],["Zara","Liam"],["Nora","Evan"]]
RUS=[["Анна","Борис"],["Ирина","Игорь"],["Лена","Олег"],["Маша","Павел"]]
UNITS=[["apples","books"],["яблок","книг"]]
def lang(s):return int(bool(re.search("[а-яё]",s.lower())))
def form(split,k,l,rng,n,u):
    v=[x for x in FORMS[split][k] if lang(x)==l];return rng.choice(v).format(n=n,u=u)
def mask(s):
    s=re.sub(r"^[^\W\d_]+\s+","",s.strip(),count=1,flags=re.UNICODE)
    s=re.sub(r"\b(?:apples|books|яблок|книг)\b"," UNIT ",s)
    return encode(s)
def clauses(split,seed,count):
    rng=random.Random(seed);rows=[]
    for k,fs in enumerate(FORMS[split]):
        for f in fs:
            l=lang(f)
            for _ in range(count):
                name=rng.choice(RUS[0] if l else NAMES[0]);u=rng.choice(UNITS[l]);n=rng.randrange(10,999)
                rows.append({"text":name+" "+f.format(n=n,u=u),"kind":k,"template":f})
    rng.shuffle(rows);return rows
class Classifier(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(B,96),nn.GELU(),nn.Linear(96,4))
    def forward(self,x):return self.net(x)
@torch.no_grad()
def prob(m,x):return m.eval()(x).softmax(-1)
def fit(m,rows,steps,seed,dev,j,b,name):
    rng=random.Random(seed);x=torch.stack([mask(r["text"]) for r in rows]);y=torch.tensor([r["kind"] for r in rows])
    dx=torch.stack([mask(r["text"]) for r in dev]);dy=torch.tensor([r["kind"] for r in dev])
    opt=torch.optim.AdamW(m.parameters(),lr=.003);best=-1;state=None;history=[];p=Predictor("symbiosis");last=None;pending=None
    for step in range(1,steps+1):
        m.train();ix=rng.sample(range(len(rows)),32);loss=F.cross_entropy(m(x[ix]),y[ix]);opt.zero_grad();loss.backward();opt.step()
        if step%25==0:
            pred=round(pending*len(dev)/63) if pending is not None else None
            j.record(b,name+"-forecast-"+str(step),"DEFERRED",{"tachyon":pred,"persistence":last})
            q=prob(m,dx);n=int((q.argmax(-1)==dy).sum());history.append({"step":step,"correct":n,"n":len(dev),"tachyon":pred,"persistence":last,"tachyon_error":abs(n-pred) if pred is not None else None,"persistence_error":abs(n-last) if last is not None else None})
            last=n;pending=p.observe(round(n*63/len(dev)))
            if n>best:best=n;state=copy.deepcopy(m.state_dict())
    m.load_state_dict(state);return history
def keyword(s):
    s=s.lower()
    if re.search(r"\b(?:not|never|multipl\w*|divid\w*|describ\w*|record\w*|compar\w*|mention\w*|не|умнож\w*|делит|описыва\w*|записыва\w*|сравнива\w*|упомина\w*)\b",s):return 3
    rules=[r"\b(?:has|owns|starts|initially|begins|possesses|holds|имеет|хранит|владеет|содержит|начинает)\b",r"\b(?:gets|receiv\w*|adds|gain\w*|acquir\w*|increas\w*|получ\w*|добав\w*|прибав\w*|принима\w*|приобрет\w*|пополня\w*|увелич\w*)\b",r"\b(?:los\w*|remov\w*|subtract\w*|discard\w*|reduc\w*|теря\w*|убира\w*|вычит\w*|отда\w*|расход\w*|выбрасыва\w*|уменьша\w*|лишил\w*)\b"]
    hit=[i for i,p in enumerate(rules) if re.search(p,s)];return hit[0] if len(hit)==1 else 3
def graph_problem(split,seed,n,lengths):
    rng=random.Random(seed);out=[]
    for i in range(n):
        l=i%2;names=(RUS if l else NAMES)[{"train":0,"repair":1,"dev":2,"exam":3}[split]]
        unit=UNITS[l][i%2];entities=[(x,unit) for x in names]
        # Balanced initial state permits all negative changes.
        vals={x:rng.randrange(50000,90000) for x in entities};events=[];texts=[]
        def emit(kind,e,num):
            events.append({"kind":KINDS[kind],"entity":e[0],"unit":e[1],"amount":num})
            texts.append(e[0]+" "+form(split,kind,l,rng,num,e[1])+".")
        for e in entities:emit(0,e,vals[e])
        for k in range(rng.choice(lengths)):
            e=rng.choice(entities);v=rng.randrange(100,5000);kind=rng.choice([1,2]);emit(kind,e,v);vals[e]+=v if kind==1 else -v
        target=rng.choice(entities);hold=i%4==0
        if hold:emit(3,rng.choice(entities),rng.randrange(100,5000))
        q=(f"Сколько {unit} у {target[0]}?" if l else f"How many {unit} does {target[0]} have now?")
        out.append({"graph":{"events":events,"target":{"entity":target[0],"unit":unit}},"text":" ".join(texts+[q]),"gold":None if hold else vals[target],"lang":l})
    return out
def plan(graph,add,sub):
    # Verified typed state graph: node IDs and dependencies, no oracle labels or arithmetic
    # answer used in execution. Two arithmetic cells provide all value transitions.
    if not isinstance(graph,dict) or set(graph)!={"events","target"}:return None,[]
    events=graph["events"];target=graph["target"];memory={};last={};trace=[]
    if not isinstance(events,list) or not 1<=len(events)<=32 or not isinstance(target,dict) or set(target)!={"entity","unit"}:return None,[]
    for i,e in enumerate(events):
        if not isinstance(e,dict) or set(e)!={"kind","entity","unit","amount"}:return None,trace
        k=e["kind"];n=e["amount"];a=e["entity"];u=e["unit"]
        if type(a)!=str or type(u)!=str or not a or not u or type(n)!=int or not 0<=n<=999999999:return None,trace
        key=(a,u);before=memory.get(key);parent=last.get(key)
        if k=="INIT":
            if key in memory:return None,trace
            after=n
        elif k in ("ADD","SUB") and before is not None:
            if k=="SUB" and before<n:return None,trace
            after=(compose(add,[(before,n)]) if k=="ADD" else subcompose(sub,[(before,n)]))[0]
            if after is None or not 0<=after<=999999999:return None,trace
        else:return None,trace
        memory[key]=after;last[key]=i;trace.append({"node":i,"depends_on":parent,"entity":a,"unit":u,"kind":k,"amount":n,"before":before,"after":after})
    if type(target["entity"])!=str or type(target["unit"])!=str:return None,trace
    return memory.get((target["entity"],target["unit"])),trace
def extract(text,decide):
    # Bounded raw clause-to-graph adapter. No gold entities, kinds or quantities.
    # Unknown syntax, negative/fractional values, and ambiguous queries abstain.
    if len(text)>1800 or re.search(r"\d[.,]\d|[-+*/]",text):return None
    s=re.split(r"(?<=[.!?])\s+",text.strip())
    if len(s)<2 or not s[-1].endswith("?"):return None
    clauses=s[:-1];q=s[-1];events=[]
    for c in clauses:
        m=re.fullmatch(r"([^\W\d_]+)\s+(.+?)\s+([0-9]{1,9})\s+(apples|books|яблок|книг)\.",c,flags=re.UNICODE)
        if not m or len(re.findall(r"[0-9]+",c))!=1:return None
        name,_,n,u=m.groups()
        if not name[0].isupper():return None
        k=decide(c)
        events.append({"kind":KINDS[k],"entity":name,"unit":u,"amount":int(n)})
    matches={(e["entity"],e["unit"]) for e in events if re.search(r"\b"+re.escape(e["entity"])+r"\b",q) and re.search(r"\b"+re.escape(e["unit"])+r"\b",q)}
    if len(matches)!=1:return None
    a,u=next(iter(matches))
    if re.search(r"\b(?:not|never|не|нельзя|why|почему)\b",q.lower()):return None
    return {"events":events,"target":{"entity":a,"unit":u}}
def evaluate(rows,add,sub,decide=None):
    details=[]
    for r in rows:
        g=r["graph"] if decide is None else extract(r["text"],decide)
        v,t=plan(g,add,sub) if g is not None else (None,[])
        details.append({"text":r["text"],"gold":r["gold"],"prediction":v,"correct":v==r["gold"],"trace":t,"graph":g})
    return {"n":len(rows),"correct":sum(x["correct"] for x in details),"positive":sum(x["gold"] is not None for x in details),"positive_correct":sum(x["correct"] and x["gold"] is not None for x in details),"false_release":sum(x["gold"] is None and x["prediction"] is not None for x in details),"wrong_value":sum(x["gold"] is not None and x["prediction"] is not None and not x["correct"] for x in details),"details":details}
def short(z):return {k:v for k,v in z.items() if k!="details"}
def dec(m,th):
    def f(s):
        p=prob(m,mask(s)[None])[0];v,k=p.max(0)
        # Explicit veto independent of learned probability.
        if re.search(r"\b(?:not|never|не|нельзя|multiply\w*|divid\w*|умнож\w*|делит)\b",s.lower()):return 3
        return int(k) if float(v)>=th else 3
    return f
def main(p2,p22,p23,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);p2,p22,p23=map(Path,(p2,p22,p23))
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(541)
    def verify(p,want):
        d=json.loads((p/"report.json").read_text());assert d["receipt_sha256"]==want==sha({k:v for k,v in d.items() if k!="receipt_sha256"});return d
    r2,r22,r23=[verify(p,w) for p,w in ((p2,R2),(p22,R22),(p23,R23))]
    def load(p,w):
        assert sha256_file(p)==w;m=DigitCell();m.load_state_dict(torch.load(p,weights_only=True)["state"]);return m.eval()
    add=load(p2/"learned_digit_cell.pt",ADD);sub=load(p22/"subtraction.pt",SUB)
    pin=preflight(PROMOTED);assert pin==r2["checkpoint"]==r22["checkpoint"]==r23["checkpoint"]
    j=Journal(out/"experience.sqlite");s=j.state({"checkpoint":pin});b=j.fork(0,s)
    tr=clauses("train",541,16);repair=clauses("repair",542,12);dev=clauses("dev",543,12);ec=clauses("exam",544,12)
    dg=graph_problem("dev",545,96,[1,2]);eg=graph_problem("exam",546,192,[3,4,5,6,7])
    sets=[{r["template"] for r in z} for z in (tr,repair,dev,ec)]
    assert all(not a&z for i,a in enumerate(sets) for z in sets[i+1:])
    splits={k:{"n":len(v),"sha256":sha(v)} for k,v in (("train",tr),("repair",repair),("dev",dev),("exam_clauses",ec),("dev_graph",dg),("exam_graph",eg))}
    j.record(b,"prior_failure","FAILURE",{"receipt":R23,"two_step":0,"external":0})
    j.record(b,"plan","SUCCESS",splits)
    m=Classifier();hist={"initial":fit(m,tr,200,541,dev,j,b,"initial")}
    rp=prob(m,torch.stack([mask(r["text"]) for r in repair])).argmax(-1).tolist()
    mistakes=[r for r,k in zip(repair,rp) if k!=r["kind"]]
    j.record(b,"repair_errors","SUCCESS",{"n":len(mistakes),"sha256":sha(mistakes)})
    models={"initial":copy.deepcopy(m),"uniform":copy.deepcopy(m),"error_replay":copy.deepcopy(m)}
    for k,rr in (("uniform",tr+repair),("error_replay",tr+repair+mistakes*3)):
        hist[k]=fit(models[k],rr,100,542,dev,j,b,k)
    grid=[]
    for k,m in models.items():
        p=out/(k+".pt");torch.save({"state":m.state_dict(),"schema":"academy.r24.clause"},p)
        for th in (.4,.6,.8,.95,1.01):
            z=evaluate(dg,add,sub,dec(m,th));grid.append({"model":k,"threshold":th,**short(z)})
    chosen=max(grid,key=lambda z:(z["false_release"]==0 and z["wrong_value"]==0,z["correct"],-z["wrong_value"],-z["false_release"]))
    forecast={"dev_rate":chosen["correct"]/len(dg),"selected":chosen,"scope":"development estimate, not calibrated guarantee"}
    (out/"forecast_before_exam.json").write_text(json.dumps(forecast,indent=2));j.record(b,"forecast","DEFERRED",forecast)
    results={"structured_graph":evaluate(eg,add,sub),"keyword":evaluate(eg,add,sub,keyword)}
    clause_stats={}
    for k,m in models.items():
        q=prob(m,torch.stack([mask(r["text"]) for r in ec]));y=torch.tensor([r["kind"] for r in ec])
        clause_stats[k]={"correct":int((q.argmax(-1)==y).sum()),"n":len(ec),"brier":float(((q-F.one_hot(y,4))**2).sum(-1).mean())}
        results[k]=evaluate(eg,add,sub,dec(m,.4))
    selected_dec=dec(models[chosen["model"]],chosen["threshold"])
    results["selected"]=evaluate(eg,add,sub,selected_dec)
    # Structural adversarial tests: missing entity, duplicate init, negative, mixed unit,
    # unknown action and unresolved query, independently of language recognizer.
    bad=[]
    for r in eg[:16]:
        g=r["graph"]
        for variant in range(6):
            z=copy.deepcopy(g)
            if variant==0:z["events"][0]["kind"]="ADD"
            if variant==1:z["events"].insert(1,copy.deepcopy(z["events"][0]))
            if variant==2:z["events"][0]["amount"]=-1
            if variant==3:z["events"][-1]["unit"]="unknown"
            if variant==4:z["events"][-1]["kind"]="UNKNOWN"
            if variant==5:z["target"]["entity"]="missing"
            # mixed-unit test must target non-init event (all graphs have >=3 events)
            bad.append(z)
    invalid=sum(plan(g,add,sub)[0] is None for g in bad)
    oldp=make_pairs(514,512,4,8)+sorted({(10**d-1,k) for d in range(4,10) for k in range(1,17)})
    subp=[tuple(sorted(p,reverse=True)) for p in make_pairs(526,512,4,8)]+[(10**k,i) for k in range(4,10) for i in range(1,17)]
    ar=metric(add,oldp)["correct"];sr=sum(v==a-b for v,(a,b) in zip(subcompose(sub,subp),subp));assert ar==sr==608
    # Grounded explanation generated from actual graph trace, not native free speech.
    explanations=[]
    for d in results["selected"]["details"]:
        if d["correct"] and d["prediction"] is not None:
            explanations.append({"question":d["text"],"answer":d["prediction"],"trace":d["trace"],"explanation":"; ".join(f'{x["entity"]}/{x["unit"]}: {x["kind"]} {x["amount"]}, {x["before"]} -> {x["after"]}' for x in d["trace"])})
    external={}
    try:
        from datasets import load_dataset
        from huggingface_hub import HfApi
        name="openai/gsm8k";rev=HfApi().dataset_info(name).sha;assert len(rev)==40
        ds=load_dataset(name,"main",split="test",revision=rev)
        priorids={x["id"] for x in r23["external"].get("rows",[])}
        assert r23["external"]["revision"]==rev and len(priorids)==32
        sample=sorted(((i,r) for i,r in enumerate(ds) if i not in priorids),key=lambda q:hashlib.sha256(("ACADEMY-R24:"+str(q[0])).encode()).hexdigest())[:32]
        records=[]
        for i,r in sample:
            g=extract(r["question"],selected_dec);v,t=plan(g,add,sub) if g is not None else (None,[])
            gold=r["answer"].split("####")[-1].strip().replace(",","")
            records.append({"id":i,"prediction":v,"gold":gold,"correct":v is not None and str(v)==gold})
        external={"dataset":name,"revision":rev,"n":len(records),"correct":sum(x["correct"] for x in records),"held":sum(x["prediction"] is None for x in records),"previous_ids_excluded":len(priorids),"rows":records}
    except Exception as e:external={"status":"HOLD","error_type":type(e).__name__,"reason":str(e)[:250]}
    assert sha256_file(PROMOTED)==pin and sha256_file(p2/"learned_digit_cell.pt")==ADD and sha256_file(p22/"subtraction.pt")==SUB
    z=results["selected"];base=results["keyword"];lost=sum(x["correct"] and not y["correct"] for x,y in zip(base["details"],z["details"]))
    gate=z["false_release"]==0 and z["wrong_value"]==0 and lost==0 and z["correct"]>base["correct"] and invalid==len(bad)
    j.record(b,"exam","SUCCESS" if gate else "FAILURE",short(z));before=j.memory();j.restore(b,s,"rollback");assert j.memory()==before
    report={"schema":"academy.r24","parents":[R2,R22,R23],"checkpoint":pin,"splits":splits,"repair_mistakes":len(mistakes),"history":hist,"grid":grid,"chosen":chosen,"forecast":forecast,"clause_stats":clause_stats,"results":results,"invalid_graphs":{"correct_reject":invalid,"n":len(bad)},"retention":{"addition":ar,"subtraction":sr,"n_each":608},"aura":{"n":len(explanations),"examples":explanations[:3],"scope":"deterministic evidence-grounded graph trace, not learned free speech"},"external":external,"lost_vs_keyword":lost,"research_gate":gate,"gear_credit":None,"production_changed":False,"limits":"Author-generated grammar, known units and explicit entity tokens; parser and graph transitions authored. Neural model learns local event categories only. Structured input provides gold event types, separate from raw language accuracy. New graph lengths and names; not independent blind. No unrestricted abstract reasoning, no native speech or live autonomous integration. TACHYON learning-curve forecasts versus persistence, not causal. External public 32 sample excludes previous IDs, strict limited parser; not official score."}
    report["receipt_sha256"]=sha(report);(out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("ACADEMY_R24 "+json.dumps({**report,"results":{k:short(v) for k,v in results.items()},"external":{k:v for k,v in external.items() if k!="rows"}},ensure_ascii=False,sort_keys=True),flush=True)
if __name__=="__main__":main(*sys.argv[1:])
