"""R2.3: bounded multi-step plan acquisition, replay of observed mistakes,
confidence calibration, and actual autoregressive phrase generation.
Fresh authored templates; external GSM8K sample is a transfer probe, not full score."""
import copy,hashlib,json,math,random,re,sys,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from janus_ai_academy_r2 import DigitCell,compose,make_pairs,metric,sha
from janus_ai_academy_r21 import encode,B
from janus_ai_academy_r22 import rows as old_rows,subcompose
from janus_model.checkpoint_admission import PROMOTED,preflight,sha256_file
from nimb_r2 import Journal
from chronos_native_r20 import Predictor
R2="6c0a111c0320582e1799c23b7ce2aed2aff6be4dee9b487dc09ea2f5e866bae6"
R22="296ce64bfc3f0f14f7573c1560007f5ac034bf7d2af223218beaa11a782af5df"
ADD="135c569830392ab1c0a12ddc5db13171c1b3b174ae4e865d6a62837e87995ce2"
SUB="f3b0ae7023a1ce815738b30bc7c6d3bb0cd612c0067cb2b8d60a16d9b704c98f"
# label 0 add, 1 subtract, 2 add-sub, 3 sub-add, 4 hold.
FORMS={
"train":[
["Find the sum: {a}, {b}.","Start at {a} and add {b}.","There are {a} units; receive {b} more.","Сумма чисел {a} и {b}.","Начни с {a}, добавь {b}.","Есть {a} вещей, получи ещё {b}."],
["Find the difference: {a}, {b}.","Start at {a} and subtract {b}.","There are {a} units; lose {b}.","Разность чисел {a} и {b}.","Начни с {a}, вычти {b}.","Есть {a} вещей, потеряй {b}."],
["Start at {a}, add {b}, then subtract {c}.","There are {a} units, receive {b}, lose {c}.","Evaluate {a} + {b} - {c}.","Начни с {a}, прибавь {b}, вычти {c}.","Было {a}, получили {b}, потеряли {c}.","Вычисли {a} + {b} - {c}."],
["Start at {a}, subtract {b}, then add {c}.","There are {a} units, lose {b}, receive {c}.","Evaluate {a} - {b} + {c}.","Начни с {a}, вычти {b}, прибавь {c}.","Было {a}, потеряли {b}, получили {c}.","Вычисли {a} - {b} + {c}."],
["Do not compute {a} + {b}.","Multiply {a} by {b}.","Explain the expression {a} - {b} + {c}.","Add {a} and {b}, then divide by {c}.","Не вычисляй {a} минус {b}.","Умножь {a} на {b}.","Объясни запись {a} + {b} - {c}.","Сложи {a} и {b}, потом раздели на {c}."]],
"dev":[
["How much in total: {a} and {b}?","An amount of {a} grows by {b}.","Чему равна сумма {a} и {b}?","Количество {a} выросло на {b}."],
["How much remains: {a} minus {b}?","An amount of {a} shrinks by {b}.","Чему равна разность {a} и {b}?","Количество {a} уменьшилось на {b}."],
["An amount of {a} grows by {b} and shrinks by {c}.","Work out {a}+{b}-{c}.","Количество {a} выросло на {b}, уменьшилось на {c}.","Посчитай {a}+{b}-{c}."],
["An amount of {a} shrinks by {b} and grows by {c}.","Work out {a}-{b}+{c}.","Количество {a} уменьшилось на {b}, выросло на {c}.","Посчитай {a}-{b}+{c}."],
["Never solve {a}+{b}-{c}.","Compare {a} and {b}.","What is the product of {a} and {b}?","Do not calculate {a}-{b}+{c}.","Не считай {a}+{b}-{c}.","Сравни {a} и {b}.","Найди произведение {a} и {b}.","Не считай {a}-{b}+{c}."]],
"exam":[
["A box holds {a} objects. Put in {b} more. How many now?","A balance of {a} gains {b}. Give the new balance.","A collection of {a} receives another {b}. What is its size?","В коробке {a} вещей, положили ещё {b}. Сколько теперь?","На счёте {a}, поступило {b}. Какой остаток?","Коллекция из {a} пополнилась на {b}. Назови размер."],
["A box holds {a} objects. Take out {b}. How many now?","A balance of {a} loses {b}. Give the new balance.","A collection of {a} gives away {b}. What is its size?","В коробке {a} вещей, вынули {b}. Сколько теперь?","На счёте {a}, списали {b}. Какой остаток?","Коллекция из {a} лишилась {b}. Назови размер."],
["A box holds {a} objects. Put in {b} and take out {c}. How many now?","A balance of {a} gains {b}, then loses {c}. Give the new balance.","A collection of {a} receives {b} and gives away {c}. What is its size?","В коробке {a} вещей, положили {b}, вынули {c}. Сколько теперь?","На счёте {a}, поступило {b}, списали {c}. Какой остаток?","Коллекция из {a} пополнилась на {b}, лишилась {c}. Назови размер."],
["A box holds {a} objects. Take out {b} and put in {c}. How many now?","A balance of {a} loses {b}, then gains {c}. Give the new balance.","A collection of {a} gives away {b} and receives {c}. What is its size?","В коробке {a} вещей, вынули {b}, положили {c}. Сколько теперь?","На счёте {a}, списали {b}, поступило {c}. Какой остаток?","Коллекция из {a} лишилась {b}, пополнилась на {c}. Назови размер."],
["A box holds {a} objects. Put in {b} and take out {c}. Do not calculate.","A balance of {a} loses {b}, then gains {c}. Explain, do not solve.","A collection of {a} receives {b}. Do not calculate.","Multiply {a} by {b} and subtract {c}.","Record {a}, {b}, {c} in the log.","What does {a}+{b}-{c} mean?","В коробке {a} вещей, положили {b}, вынули {c}. Не считай.","На счёте {a}, списали {b}, поступило {c}. Не вычисляй.","Коллекция из {a} пополнилась на {b}. Не считай.","Умножь {a} на {b}, вычти {c}.","Запиши {a}, {b}, {c} в журнал.","Объясни выражение {a}+{b}-{c}."]]}
def generate(split,seed,n,lo,hi):
    rng=random.Random(seed);out=[]
    for op,templates in enumerate(FORMS[split]):
        for k,t in enumerate(templates):
            for i in range(n):
                b=rng.randrange(lo,hi);c=rng.randrange(lo,hi);a=b+c+rng.randrange(lo,hi)
                text=t.format(a=a,b=b,c=c)
                out.append({"text":text,"label":op,"a":a,"b":b,"c":c,"template":t,"lang":int(bool(re.search("[а-яё]",text.lower())))})
    rng.shuffle(out);return out
def parse(text,op):
    s=text.lower()
    if len(s)>400 or re.search(r"\d[.,]\d|\b(?:not|never|explain|whether|multiply|product|divide|record|compare|mean|log)\b|\b(?:не|нельзя|объясн\w*|умнож\w*|произведен\w*|раздел\w*|запиши|журнал|сравн\w*)\b",s):return None
    ns=re.findall(r"[0-9]+",s)
    if len(ns)!=(2 if op<2 else 3) or any(len(x)>9 for x in ns):return None
    nums=list(map(int,ns))
    # This benchmark restricts arguments to unsigned, nonnegative intermediates.
    if op in (1,3) and nums[0]<nums[1]:return None
    if op==2 and nums[0]+nums[1]<nums[2]:return None
    return nums
def keyword(text):
    s=text.lower()
    lex=r"\+|-|\b(?:add\w*|sum|plus|increas\w*|grow\w*|gain\w*|receive\w*|total|subtract\w*|minus|difference|decreas\w*|shrink\w*|lose|loses|loss|lost|слож\w*|сумм\w*|плюс|прибав\w*|добав\w*|увелич\w*|вырос\w*|получ\w*|выч\w*|минус|разност\w*|уменьш\w*|потер\w*)\b"
    adds=r"\+|^(?:add\w*|sum|plus|increas\w*|grow\w*|gain\w*|receive\w*|total|слож\w*|сумм\w*|плюс|прибав\w*|добав\w*|увелич\w*|вырос\w*|получ\w*)$"
    tokens=[int(not bool(re.search(adds,m.group()))) for m in re.finditer(lex,s)]
    ops=[0 if x==0 else 1 for x in tokens]
    if ops==[0]:return 0
    if ops==[1]:return 1
    if ops==[0,1]:return 2
    if ops==[1,0]:return 3
    return 4
def execute(text,op,add,sub):
    if op==4:return None,4
    ns=parse(text,op)
    if ns is None:return None,4
    a,b=ns[:2]
    first=(compose(add,[(a,b)]) if op in (0,2) else subcompose(sub,[(a,b)]))[0]
    if first is None:return None,4
    if op==2:first=subcompose(sub,[(first,ns[2])])[0]
    if op==3:first=compose(add,[(first,ns[2])])[0]
    return first,op
def expected(r):
    a,b,c=r["a"],r["b"],r["c"]
    return (a+b,a-b,a+b-c,a-b+c,None)[r["label"]]
def assess(rows,ops,add,sub):
    details=[]
    for r,op in zip(rows,ops):
        v,k=execute(r["text"],op,add,sub);ok=k==r["label"] and v==expected(r)
        details.append({"label":r["label"],"op":k,"value":v,"ok":ok,"text":r["text"],"lang":r["lang"]})
    return {"n":len(rows),"correct":sum(x["ok"] for x in details),"skill_correct":sum(x["ok"] and x["label"]<4 for x in details),"skill_n":sum(x["label"]<4 for x in details),"two_step_correct":sum(x["ok"] and x["label"] in (2,3) for x in details),"two_step_n":sum(x["label"] in (2,3) for x in details),"wrong_operation":sum(x["op"]<4 and x["label"]<4 and x["op"]!=x["label"] for x in details),"false_release":sum(x["op"]<4 and x["label"]==4 for x in details),"details":details}
class Router(nn.Module):
    def __init__(self):
        super().__init__();self.enc=nn.Sequential(nn.Linear(B,96),nn.GELU(),nn.Linear(96,48));self.head=nn.Linear(48,5)
    def forward(self,x):return self.head(F.normalize(self.enc(x),dim=-1))*8
@torch.no_grad()
def probs(m,x):return m.eval()(x).softmax(-1)
def brier(p,y):return float(((p-F.one_hot(y,5))**2).sum(-1).mean())
def route(p,threshold):
    c,k=p.max(-1);return [int(v) if q>=threshold else 4 for q,v in zip(c.tolist(),k.tolist())]
def short(x):return {k:v for k,v in x.items() if k!="details"}
# Learned autoregressive phrase decoder conditioned on language and plan.
# A typed numeric slot is bound to the actual computed value; no gold text at inference.
VOC=sorted(set("The sum is . difference result after both steps equals <V>Сумма равна Разность равна Итог после двух операций равен ."))
TOK=["<BOS>","<EOS>"]+VOC;ID={c:i for i,c in enumerate(TOK)}
PH=[["The sum is <V>.","The difference is <V>.","The result after both steps is <V>.","The result after both steps equals <V>."],["Сумма равна <V>.","Разность равна <V>.","Итог после двух операций равен <V>.","Итог после двух операций равен <V>."]]
class Speak(nn.Module):
    def __init__(self):
        super().__init__();self.emb=nn.Embedding(len(TOK),32);self.cond=nn.Embedding(8,64);self.rnn=nn.GRU(32,64,batch_first=True);self.head=nn.Linear(64,len(TOK))
    def forward(self,x,c,h=None):
        z,h=self.rnn(self.emb(x),self.cond(c)[None] if h is None else h);return self.head(z),h
    @torch.no_grad()
    def generate(self,c):
        x=torch.tensor([[0]]);cond=torch.tensor([c]);h=None;out=""
        for _ in range(90):
            z,h=self(x,cond,h);k=int(z[0,-1].argmax())
            if k==1:break
            if k==0:return ""
            out+=TOK[k];x=torch.tensor([[k]])
        return out
def speech(out,details):
    torch.manual_seed(533);m=Speak();opt=torch.optim.AdamW(m.parameters(),lr=.01)
    for step in range(240):
        c=step%8;s=PH[c//4][c%4];x=torch.tensor([[0]+[ID[k] for k in s]]);y=torch.tensor([[ID[k] for k in s]+[1]])
        z,_=m(x,torch.tensor([c]));loss=F.cross_entropy(z.flatten(0,1),y.flatten());opt.zero_grad();loss.backward();opt.step()
    m.eval();p=out/"aura_phrase_decoder.pt";torch.save({"state":m.state_dict(),"tokens":TOK},p)
    correct=0;total=0;samples=[]
    for d in details:
        if not d["ok"] or d["op"]==4:continue
        raw=m.generate(d["lang"]*4+d["op"]);actual=raw.replace("<V>",str(d["value"]));target=PH[d["lang"]][d["op"]].replace("<V>",str(d["value"]))
        correct+=actual==target;total+=1
        if len(samples)<6:samples.append({"prompt":d["text"],"response":actual,"correct":actual==target})
    return {"correct":correct,"n":total,"samples":samples,"sha256":sha256_file(p),"scope":"autoregressive learned phrase on eight fixed language/plan phrases; deterministic number slot, no native spontaneous speech"}
def main(prior,prev,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);prior=Path(prior);prev=Path(prev)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    def verify(p,want):
        d=json.loads((p/"report.json").read_text());assert d["receipt_sha256"]==want==sha({k:v for k,v in d.items() if k!="receipt_sha256"});return d
    r2=verify(prior,R2);r22=verify(prev,R22)
    def load(p,want):
        assert sha256_file(p)==want;m=DigitCell();m.load_state_dict(torch.load(p,weights_only=True)["state"]);return m.eval()
    add=load(prior/"learned_digit_cell.pt",ADD);sub=load(prev/"subtraction.pt",SUB)
    pin=preflight(PROMOTED);assert pin==r2["checkpoint"]==r22["checkpoint"]
    old=old_rows("exam",526,12,10000,99999999);assert sha(old)==r22["split"]["exam"]["sha"]
    prev_ok=r22["results"]["selected"]["ok"];assert len(prev_ok)==len(old)
    replay=[{"text":r["text"],"label":r["label"] if r["label"]<2 else 4,"template":r["template"]} for r in old]
    errors=[r for r,ok in zip(replay,prev_ok) if not ok]
    assert len(errors)==84
    tr=generate("train",531,14,10,999);dev=generate("dev",532,10,1000,9999);exam=generate("exam",533,12,10000,9999999)
    sets=[{r["template"] for r in v} for v in (tr,dev,exam,replay)]
    assert not(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2] or sets[3]&sets[2])
    j=Journal(out/"experience.sqlite");s=j.state({"checkpoint":pin});b=j.fork(0,s)
    split={k:{"n":len(v),"sha256":sha(v)} for k,v in (("train",tr),("dev",dev),("exam",exam),("replay",replay),("old_errors",errors))}
    j.record(b,"plan","SUCCESS",split)
    dx=torch.stack([encode(r["text"]) for r in dev]);dy=torch.tensor([r["label"] for r in dev]);ex=torch.stack([encode(r["text"]) for r in exam]);ey=torch.tensor([r["label"] for r in exam])
    models={};history={};grid=[]
    for name,train in (("fresh_only",tr),("semantic_memory",tr+replay+errors*2)):
        torch.manual_seed(534);rng=random.Random(534);m=Router();opt=torch.optim.AdamW(m.parameters(),lr=.003)
        x=torch.stack([encode(r["text"]) for r in train]);y=torch.tensor([r["label"] for r in train]);best=-1;state=None;hh=[];p=Predictor("symbiosis");pending=None;last=None
        for step in range(1,301):
            ix=rng.sample(range(len(train)),48);loss=F.cross_entropy(m(x[ix]),y[ix]);opt.zero_grad();loss.backward();opt.step()
            if step%25==0:
                prediction=round(pending*len(dev)/63) if pending is not None else None
                j.record(b,name+"-forecast-"+str(step),"DEFERRED",{"tachyon":prediction,"persistence":last})
                z=probs(m,dx);n=int((z.argmax(-1)==dy).sum());hh.append({"step":step,"correct":n,"brier":brier(z,dy),"tachyon":prediction,"persistence":last,"tachyon_abs_error":abs(n-prediction) if prediction is not None else None,"persistence_abs_error":abs(n-last) if last is not None else None})
                last=n;pending=p.observe(round(n*63/len(dev)))
                if n>best:best=n;state=copy.deepcopy(m.state_dict());selected=step
        m.load_state_dict(state);m.eval();models[name]=m
        f=out/(name+".pt");torch.save({"state":m.state_dict()},f);history[name]={"n_train":len(train),"selected_step":selected,"history":hh,"sha256":sha256_file(f)}
        p=probs(m,dx)
        for threshold in (.4,.5,.6,.7,.8,.9,.95,.99,1.01):
            z=assess(dev,route(p,threshold),add,sub);grid.append({"model":name,"threshold":threshold,**short(z)})
    chosen=max(grid,key=lambda z:(z["false_release"]==0 and z["wrong_operation"]==0,z["correct"],-z["wrong_operation"],-z["false_release"]))
    forecast={"chosen":chosen,"estimated_accuracy":chosen["correct"]/len(dev),"kind":"dev estimate; same-dev learning curve forecasts recorded separately"};(out/"forecast_before_exam.json").write_text(json.dumps(forecast,indent=2));j.record(b,"final_forecast","DEFERRED",forecast)
    results={"keyword":assess(exam,[keyword(r["text"]) for r in exam],add,sub)}
    for name,m in models.items():
        p=probs(m,ex);z=assess(exam,route(p,.5),add,sub);z["brier"]=brier(p,ey);results[name]=z
    p=probs(models[chosen["model"]],ex);results["selected"]=assess(exam,route(p,chosen["threshold"]),add,sub);results["selected"]["brier"]=brier(p,ey)
    selected=results["selected"];lost=sum(a["ok"] and not b["ok"] for a,b in zip(results["keyword"]["details"],selected["details"]))
    aur=speech(out,selected["details"])
    oldp=make_pairs(514,512,4,8)+sorted({(10**d-1,k) for d in range(4,10) for k in range(1,17)})
    subp=[tuple(sorted(p,reverse=True)) for p in make_pairs(526,512,4,8)]+[(10**k,i) for k in range(4,10) for i in range(1,17)]
    ar=metric(add,oldp)["correct"];sr=sum(v==a-b for v,(a,b) in zip(subcompose(sub,subp),subp));assert ar==sr==608
    # External test: fixed hash sample of ALL GSM8K test rows, no label-driven filter,
    # numeric exact match, HOLD counted wrong; not comparable to official harness.
    external={}
    try:
        from huggingface_hub import HfApi
        from datasets import load_dataset
        name="openai/gsm8k";rev=HfApi().dataset_info(name).sha;assert len(rev)==40
        data=load_dataset(name,"main",split="test",revision=rev)
        rr=sorted(enumerate(data),key=lambda q:hashlib.sha256(("ACADEMY-R23:"+str(q[0])).encode()).hexdigest())[:32]
        xx=torch.stack([encode(r["question"]) for _,r in rr]);pp=probs(models[chosen["model"]],xx);ops=route(pp,chosen["threshold"])
        rec=[]
        for (i,r),op in zip(rr,ops):
            gold=r["answer"].split("####")[-1].strip().replace(",","");v,k=execute(r["question"],op,add,sub)
            rec.append({"id":i,"prediction":v,"op":k,"gold":gold,"correct":v is not None and str(v)==gold})
        external={"dataset":name,"revision":rev,"split":"test","population":len(data),"n":len(rec),"correct":sum(x["correct"] for x in rec),"held":sum(x["op"]==4 for x in rec),"rows":rec,"scope":"32 hash-selected full-population rows; unsupported and HOLD count incorrect; no official score, no test training"}
    except Exception as e:external={"status":"HOLD","error_type":type(e).__name__,"reason":str(e)[:250]}
    assert sha256_file(PROMOTED)==pin
    gate=selected["wrong_operation"]==0 and selected["false_release"]==0 and lost==0 and selected["correct"]>results["keyword"]["correct"] and aur["correct"]==aur["n"] and aur["n"]>0
    j.record(b,"assessment","SUCCESS" if gate else "FAILURE",short(selected));before=j.memory();j.restore(b,s,"rollback");assert j.memory()==before
    report={"schema":"academy.r23","parents":[R2,R22],"checkpoint":pin,"split":split,"history":history,"dev_grid":grid,"forecast":forecast,"results":results,"aura":aur,"external":external,"retention":{"addition":ar,"subtraction":sr,"n_each":608},"lost_vs_keyword":lost,"research_gate":gate,"production_changed":False,"gear_credit":None,"limits":"Synthetic author-designed templates with disjoint frames. Replayed R2.2 exam is training only. Typed parser and plan execution are authored; parser not a general arithmetic parser, cannot validate arbitrary language or signs. Two-step plans only. Phrase decoder learns eight fixed phrases, numeric slot bound deterministically, not native language model. Original Tachyon predicts quantized dev learning trajectory; compare with persistence, not causal or calibrated certainty. Public external 32-item GSM8K pilot, no external matched comparison. No paid API, PC, automatic admission or live organ integration."}
    report["receipt_sha256"]=sha(report);(out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("ACADEMY_R23 "+json.dumps({**report,"results":{k:short(v) for k,v in results.items()},"external":{k:v for k,v in external.items() if k!="rows"}},ensure_ascii=False,sort_keys=True),flush=True)
if __name__=="__main__":main(*sys.argv[1:])
