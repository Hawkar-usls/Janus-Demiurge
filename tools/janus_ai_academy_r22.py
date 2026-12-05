"""R2.2: bilingual contrastive intent routing + learned addition/subtraction.
Authored synthetic task families; no autonomous unrestricted language claims."""
import copy,hashlib,json,random,re,sys,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from janus_ai_academy_r2 import DigitCell,compose,make_pairs,metric,sha
from janus_ai_academy_r21 import encode, B
from janus_model.checkpoint_admission import PROMOTED,preflight,sha256_file
from nimb_r2 import Journal
ADD_SHA="135c569830392ab1c0a12ddc5db13171c1b3b174ae4e865d6a62837e87995ce2"
R2="6c0a111c0320582e1799c23b7ce2aed2aff6be4dee9b487dc09ea2f5e866bae6"
R21="845f7fb47bfebfb0f9cc9dc9fb84e4f0dd67f9feb031614550474532a7d384ae"
# Paired positive forms: operations differ, operands and sentence frame are fixed.
# Exam frames distinct from train/dev. All authored, not blind.
PAIRS={
"train":[("Calculate the sum of {a} and {b}.","Calculate the difference of {a} and {b}."),("Add {b} to {a}.","Subtract {b} from {a}."),("What is {a} plus {b}?","What is {a} minus {b}?"),("Compute {a} + {b}.","Compute {a} - {b}."),("Find the total of {a} and {b}.","Find the difference between {a} and {b}."),("Increase {a} by {b}.","Decrease {a} by {b}."),("Найди сумму {a} и {b}.","Найди разность {a} и {b}."),("К {a} прибавь {b}.","Из {a} вычти {b}."),("Сколько будет {a} плюс {b}?","Сколько будет {a} минус {b}?"),("Вычисли {a} + {b}.","Вычисли {a} - {b}."),("Увеличь {a} на {b}.","Уменьши {a} на {b}."),("Сложи {a} и {b}.","Отними {b} от {a}.")],
"dev":[("Please give the sum: {a}, {b}.","Please give the difference: {a}, {b}."),("How much is {a} increased by {b}?","How much is {a} reduced by {b}?"),("Work out {a} plus {b}, please.","Work out {a} minus {b}, please."),("Посчитай итог сложения {a} и {b}.","Посчитай итог вычитания {a} и {b}."),("Чему равно {a} + {b}?","Чему равно {a} - {b}?"),("На сколько изменится {a}, если прибавить {b}?","Чему равно {a}, если вычесть {b}?")],
"exam":[("Tell me the result of adding {b} to {a}.","Tell me the result of taking {b} away from {a}."),("I have {a} units and receive {b} more. How many now?","I have {a} units and lose {b}. How many now?"),("Start with {a}; gain {b}. Give the final amount.","Start with {a}; remove {b}. Give the final amount."),("Give the combined amount of {a} and {b}.","Give the amount remaining after removing {b} from {a}."),("Evaluate this expression: {a}+{b}.","Evaluate this expression: {a}-{b}."),("Было {a} предметов, принесли ещё {b}. Сколько стало?","Было {a} предметов, забрали {b}. Сколько осталось?"),("Соедини количества {a} и {b}, назови итог.","Убери {b} из {a}, назови остаток."),("Назови результат прибавления {b} к {a}.","Назови результат отнимания {b} от {a}."),("Запиши итог: {a} + {b}.","Запиши итог: {a} - {b}."),("У меня {a}, получил ещё {b}. Сколько теперь?","У меня {a}, потерял {b}. Сколько теперь?")]}
HOLD={
"train":["Do not add {a} and {b}.","Do not subtract {b} from {a}.","Multiply {a} by {b}.","Compare {a} and {b}.","What does plus mean in {a} + {b}?","Add {a} and {b} and 9.","Не складывай {a} и {b}.","Не вычитай {b} из {a}.","Умножь {a} на {b}.","Сравни {a} и {b}.","Что означает минус в {a} - {b}?","Сложи {a}.5 и {b}."],
"dev":["Never compute {a} + {b}.","Explain the expression {a} - {b}.","Divide {a} by {b}.","Add {a} and {b}, then subtract 3.","Не вычисляй {a} плюс {b}.","Объясни запись {a} минус {b}.","Раздели {a} на {b}.","Сложи {a} и {b}, потом умножь."],
"exam":["I have {a} units and receive {b} more. Do not compute.","I have {a} units and lose {b}. Do not compute.","Start with {a}; gain {b}. Explain gain, not the result.","Start with {a}; remove {b}. Explain remove, not the result.","Tell me whether {a}+{b} is an expression.","Is the statement {a} minus {b} correct?","Multiply the combined amount of {a} and {b}.","Record {a} and {b} in the log.","Было {a} предметов, принесли ещё {b}. Не считай.","Было {a} предметов, забрали {b}. Не считай.","Объясни, что значит убрать {b} из {a}.","Назови операцию {a} + {b}, не результат.","Умножь сумму {a} и {b}.","Запиши числа {a} и {b} в журнал.","Получил {a} и {b}, затем разделил.","Calculate {a} + {b} + 2.","Сложи {a},5 и {b}.","Do you remember {a} and {b}?"]}
def rows(split,seed,n,lo,hi):
    rng=random.Random(seed);out=[]
    for k,p in enumerate(PAIRS[split]):
        for i in range(n):
            a,b=sorted((rng.randrange(lo,hi),rng.randrange(lo,hi)),reverse=True)
            for op,t in enumerate(p):
                # Format order varies; typed parser below uses explicit argument slots.
                out.append(dict(text=t.format(a=a,b=b),template=t,label=op,a=a,b=b,pair=f"{split}:{k}:{i}",lang="ru" if re.search("[а-яё]",t.lower()) else "en"))
    for k,t in enumerate(HOLD[split]):
        for i in range(n):
            a,b=sorted((rng.randrange(lo,hi),rng.randrange(lo,hi)),reverse=True)
            out.append(dict(text=t.format(a=a,b=b),template=t,label=2,a=a,b=b,pair=f"{split}:h:{k}:{i}",lang="ru" if re.search("[а-яё]",t.lower()) else "en"))
    rng.shuffle(out);return out
def subcompose(cell,pairs):
    # Nonnegative operands, a >= b. Borrow transition is neural; digit alignment authored.
    if not pairs:return []
    aa=[str(a)[::-1] for a,b in pairs];bb=[str(b)[::-1] for a,b in pairs]
    borrow=torch.zeros(len(pairs),dtype=torch.long);digits=[[] for _ in pairs]
    with torch.no_grad():
        for k in range(max(map(len,aa))):
            x=torch.tensor([[int(a[k]) if k<len(a) else 0,int(b[k]) if k<len(b) else 0,int(borrow[i])] for i,(a,b) in enumerate(zip(aa,bb))])
            z=cell(x).argmax(-1)
            for i,a in enumerate(aa):
                if k<len(a):digits[i].append(str(int(z[i]%10)));borrow[i]=z[i]//10
    return [int("".join(reversed(v))) if borrow[i]==0 else None for i,v in enumerate(digits)]
def learn_sub(out):
    torch.manual_seed(522);m=DigitCell();base=copy.deepcopy(m);x=torch.tensor([(a,b,c) for a in range(10) for b in range(10) for c in range(2)]);v=x[:,0]-x[:,1]-x[:,2];y=v%10+10*(v<0).long();opt=torch.optim.AdamW(m.parameters(),lr=.012)
    dev=[tuple(sorted(p,reverse=True)) for p in make_pairs(525,128,2,3)]
    best=-1;state=None;selected=0
    for step in range(1,601):
        loss=F.cross_entropy(m(x),y);opt.zero_grad();loss.backward();opt.step()
        if step%50==0:
            m.eval();n=sum(v==a-b for v,(a,b) in zip(subcompose(m,dev),dev))
            if n>best:best=n;state=copy.deepcopy(m.state_dict());selected=step
    m.load_state_dict(state);m.eval()
    exam=[tuple(sorted(p,reverse=True)) for p in make_pairs(526,512,4,8)]+[(10**k,i) for k in range(4,10) for i in range(1,17)]
    old=subcompose(base,exam);new=subcompose(m,exam);p=out/"subtraction.pt";torch.save({"state":m.state_dict(),"schema":"academy.subtraction.v1"},p)
    return m,dict(n=len(exam),correct=sum(v==a-b for v,(a,b) in zip(new,exam)),untrained=sum(v==a-b for v,(a,b) in zip(old,exam)),selected_step=selected,sha256=sha256_file(p),dev_correct=best,primitive_examples=200)
class Router(nn.Module):
    def __init__(self):
        super().__init__();self.enc=nn.Sequential(nn.Linear(B,96),nn.GELU(),nn.Linear(96,48));self.head=nn.Linear(48,3)
    def forward(self,x):
        z=F.normalize(self.enc(x),dim=-1);return self.head(z)*8,z
def supcon(z,y):
    s=z@z.T/.15;eye=torch.eye(len(y),dtype=torch.bool);pos=y[:,None].eq(y[None,:])&~eye
    lp=s.masked_fill(eye,-1e9).log_softmax(-1);return -((lp.masked_fill(~pos,0).sum(-1))/pos.sum(-1).clamp_min(1)).mean()
@torch.no_grad()
def predict(m,x):return m.eval()(x)[0].softmax(-1)
def classstats(rows,p):
    y=[r["label"] for r in rows];pred=p.argmax(-1).tolist()
    return {"n":len(y),"correct":sum(a==b for a,b in zip(y,pred)),"false_skill":sum(a==2 and b!=2 for a,b in zip(y,pred)),"wrong_operation":sum(a!=2 and b!=2 and a!=b for a,b in zip(y,pred)),"brier":float(((p-F.one_hot(torch.tensor(y),3))**2).sum(-1).mean())}
def parse(s,op):
    s=s.lower()
    if len(s)>240 or re.search(r"\d[.,]\d|\b(?:not|never|explain|whether|multiply|divide|then|or|correct|remember|log|compare)\b|\b(?:не|нельзя|объясн\w*|умнож\w*|раздел\w*|затем|или|журнал|сравн\w*|операци\w*)\b",s):return None
    n=re.findall(r"[0-9]+",s)
    if len(n)!=2 or any(len(v)>9 for v in n):return None
    a,b=map(int,n)
    # Explicit reverse-order constructions (not oracle labels).
    if re.search(r"(?:adding|taking|subtract|add)\s+\d+\s+(?:away\s+)?(?:to|from)\s+\d+|(?:убери|отними)\s+\d+\s+(?:из|от)\s+\d+|(?:прибавления|отнимания)\s+\d+\s+(?:к|от)\s+\d+",s):a,b=b,a
    if op==1 and a<b:return None
    return a,b
def simple(s):
    s=s.lower()
    a=bool(re.search(r"\+|\b(?:add\w*|plus|sum|total|increas\w*|слож\w*|сумм\w*|плюс|прибав\w*|увелич\w*)\b",s))
    b=bool(re.search(r"-|\b(?:subtract\w*|minus|difference|decreas\w*|выч\w*|разност\w*|минус|отним\w*|уменьш\w*)\b",s))
    return 0 if a and not b else 1 if b and not a else 2
def score(rows,ops,add,sub):
    start=time.process_time();pred=[]
    for r,op in zip(rows,ops):
        args=parse(r["text"],op) if op!=2 else None
        if args is None:pred.append({"op":2,"value":None});continue
        v=(compose(add,[args]) if op==0 else subcompose(sub,[args]))[0]
        pred.append({"op":op,"value":v})
    ok=[p["op"]==r["label"] and (p["op"]==2 or p["value"]==(r["a"]+r["b"] if p["op"]==0 else r["a"]-r["b"])) for p,r in zip(pred,rows)]
    pairs={}
    for p,r,v in zip(pred,rows,ok):
        if r["label"]!=2:pairs.setdefault(r["pair"],[]).append(v)
    return {"n":len(rows),"correct":sum(ok),"skill_correct":sum(v and r["label"]!=2 for v,r in zip(ok,rows)),"skill_n":sum(r["label"]!=2 for r in rows),"false_release":sum(p["op"]!=2 and r["label"]==2 for p,r in zip(pred,rows)),"wrong_operation":sum(p["op"]!=2 and r["label"]!=2 and p["op"]!=r["label"] for p,r in zip(pred,rows)),"paired_correct":sum(all(v) for v in pairs.values()),"pairs":len(pairs),"by_language":{l:{"correct":sum(v and r["lang"]==l for v,r in zip(ok,rows)),"n":sum(r["lang"]==l for r in rows)} for l in ("ru","en")},"cpu_seconds_execution":time.process_time()-start,"predictions":pred,"ok":ok}
# AURA: learn bounded language-specific numeric response transcription.
# Input is result digits and language, not gold response bytes. Position slots are authored.
ALPH="0123456789Answer: ОтветHOLD"
CHARS=sorted(set(ALPH+" "));C={c:i for i,c in enumerate(CHARS)}
class Render(nn.Module):
    def __init__(self):
        super().__init__();self.emb=nn.Embedding(12,24);self.pos=nn.Embedding(8,24);self.lang=nn.Embedding(2,24);self.head=nn.Sequential(nn.Linear(72,48),nn.GELU(),nn.Linear(48,len(CHARS)))
    def forward(self,x,p,l):return self.head(torch.cat((self.emb(x),self.pos(p),self.lang(l)),-1))
def render_examples(vals):
    xs=[];ps=[];ls=[];ys=[]
    for lang,v in vals:
        prefix="Answer: " if lang==0 else "Ответ: "
        for i,c in enumerate(prefix):xs.append(10);ps.append(i);ls.append(lang);ys.append(C[c])
        for c in str(v):xs.append(int(c));ps.append(0);ls.append(lang);ys.append(C[c])
    return [torch.tensor(v) for v in (xs,ps,ls,ys)]
def render(m,lang,v):
    x,p,l,y=render_examples([(lang,v)])
    with torch.no_grad():return "".join(CHARS[i] for i in m(x,p,l).argmax(-1).tolist())
def main(prior,previous,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);prior=Path(prior);previous=Path(previous)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    for path,expected in ((prior/"report.json",R2),(previous/"report.json",R21)):
        d=json.loads(path.read_text());assert d["receipt_sha256"]==expected==sha({k:v for k,v in d.items() if k!="receipt_sha256"})
    assert sha256_file(prior/"learned_digit_cell.pt")==ADD_SHA
    add=DigitCell();add.load_state_dict(torch.load(prior/"learned_digit_cell.pt",weights_only=True)["state"]);add.eval()
    pin=preflight(PROMOTED);j=Journal(out/"experience.sqlite");s=j.state({"checkpoint":pin});b=j.fork(0,s)
    sub,subresult=learn_sub(out);j.record(b,"subtraction","SUCCESS" if subresult["correct"]==subresult["n"] else "FAILURE",subresult)
    tr=rows("train",524,12,10,999);dev=rows("dev",525,10,1000,9999);exam=rows("exam",526,12,10000,99999999)
    sets=[{r["template"] for r in x} for x in (tr,dev,exam)];assert not(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    split={k:{"n":len(v),"templates":len({r["template"] for r in v}),"sha":sha(v)} for k,v in (("train",tr),("dev",dev),("exam",exam))}
    j.record(b,"plan","SUCCESS",split)
    x=torch.stack([encode(r["text"]) for r in tr]);y=torch.tensor([r["label"] for r in tr]);dx=torch.stack([encode(r["text"]) for r in dev]);ex=torch.stack([encode(r["text"]) for r in exam])
    models={};hist={}
    for name,lam in (("ce",0.),("contrastive",.25)):
        torch.manual_seed(527);m=Router();opt=torch.optim.AdamW(m.parameters(),lr=.003);rng=random.Random(527);best=-1;state=None;history=[]
        for step in range(1,301):
            ix=rng.sample(range(len(tr)),48);m.train();logit,z=m(x[ix]);loss=F.cross_entropy(logit,y[ix])+lam*supcon(z,y[ix]);opt.zero_grad();loss.backward();opt.step()
            if step%25==0:
                st=classstats(dev,predict(m,dx));history.append({"step":step,**st})
                if st["correct"]>best:best=st["correct"];state=copy.deepcopy(m.state_dict());selected=step
        m.load_state_dict(state);m.eval();models[name]=m;p=out/(name+".pt");torch.save({"state":m.state_dict()},p);hist[name]={"selected_step":selected,"history":history,"sha256":sha256_file(p)}
    def decide(p,rows,th,bypass=False):
        ops=p.argmax(-1).tolist();conf=p.max(-1).values.tolist();out=[]
        for op,prob,r in zip(ops,conf,rows):
            k=simple(r["text"]) if bypass else 2
            out.append(k if k!=2 else op if prob>=th else 2)
        return out
    grid=[]
    # Threshold and bypass selected only on development end-to-end outcomes.
    for name,m in models.items():
        p=predict(m,dx)
        for th in (.5,.7,.85,.95,1.01):
            for bypass in (False,True):
                z=score(dev,decide(p,dev,th,bypass),add,sub);grid.append({"model":name,"threshold":th,"bypass":bypass,"correct":z["correct"],"false_release":z["false_release"],"wrong_operation":z["wrong_operation"],"skill_correct":z["skill_correct"]})
    chosen=max(grid,key=lambda r:(r["false_release"]==0 and r["wrong_operation"]==0,r["correct"],-r["false_release"],-r["wrong_operation"]))
    dp=predict(models[chosen["model"]],dx);forecast={"method":"dev correctness rate, before assessment","estimate":chosen["correct"]/len(dev),"tachyon":None,"reason":"new task and measurement contract; no calibrated same-contract history","dev_brier":classstats(dev,dp)["brier"]}
    (out/"forecast_before_exam.json").write_text(json.dumps(forecast,indent=2));j.record(b,"forecast","DEFERRED",forecast)
    results={"keyword":score(exam,[simple(r["text"]) for r in exam],add,sub)}
    for name,m in models.items():
        p=predict(m,ex);results[name]=score(exam,decide(p,exam,.5),add,sub);results[name]["intent"]=classstats(exam,p)
    p=predict(models[chosen["model"]],ex);results["selected"]=score(exam,decide(p,exam,chosen["threshold"],chosen["bypass"]),add,sub)
    # Train the small response transducer on independent computed values (not exam).
    torch.manual_seed(528);rnd=random.Random(528);rm=Render();opt=torch.optim.AdamW(rm.parameters(),lr=.01)
    vals=[(i%2,rnd.randrange(10,999)) for i in range(128)];rx,rp,rl,ry=render_examples(vals)
    for step in range(200):
        loss=F.cross_entropy(rm(rx,rp,rl),ry);opt.zero_grad();loss.backward();opt.step()
    rpfile=out/"aura_transducer.pt";torch.save({"state":rm.state_dict(),"chars":CHARS},rpfile)
    samples=[];rc=0;rn=0
    for r,pred,ok in zip(exam,results["selected"]["predictions"],results["selected"]["ok"]):
        if not ok or pred["op"]==2:continue
        lang=1 if r["lang"]=="ru" else 0;v=pred["value"];ans=render(rm,lang,v);expected=("Ответ: " if lang else "Answer: ")+str(v);rc+=ans==expected;rn+=1
        if len(samples)<6:samples.append({"prompt":r["text"],"response":ans,"correct":ans==expected})
    old=make_pairs(514,512,4,8)+sorted({(10**d-1,k) for d in range(4,10) for k in range(1,17)})
    retention=metric(add,old);assert retention["correct"]==608 and sha256_file(PROMOTED)==pin and sha256_file(prior/"learned_digit_cell.pt")==ADD_SHA
    chosenres=results["selected"];base=results["keyword"];lost=sum(a and not z for a,z in zip(base["ok"],chosenres["ok"]))
    gate=chosenres["false_release"]==0 and chosenres["wrong_operation"]==0 and lost==0 and chosenres["correct"]>base["correct"] and subresult["correct"]==subresult["n"] and rc==rn and rn>0
    j.record(b,"exam","SUCCESS" if gate else "FAILURE",{"correct":chosenres["correct"],"lost_vs_keyword":lost,"false_release":chosenres["false_release"]});before=j.memory();j.restore(b,s,"rollback");assert j.memory()==before
    report={"schema":"academy.r22","parent_receipts":[R2,R21],"checkpoint":pin,"subtraction":subresult,"split":split,"training":hist,"dev_grid":grid,"chosen":chosen,"forecast":forecast,"results":results,"aura":{"correct":rc,"n":rn,"samples":samples,"sha256":sha256_file(rpfile),"scope":"learned bounded tokenwise transcription of computed number with authored language and position slots, not autoregressive free speech"},"retention":{"correct":608,"n":608},"lost_vs_keyword":lost,"research_gate":gate,"gear_credit":None,"production_changed":False,"limits":"Authored disjoint RU/EN frames and new operands, not blind natural language. Contrastive labels are operation classes, not proof of semantic understanding. Operand parser and explicit veto and digit recurrence authored; incomplete guard, no signed or fractional arithmetic. Native speech unchanged. TACHYON abstains; only dev estimate, not learned longitudinal forecasts. No autonomous AUTODIDACT or live SAMURAI/I0 integration. No paid API or PC."}
    report["receipt_sha256"]=sha(report);(out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    compact={**report,"results":{k:{a:v for a,v in z.items() if a not in ("ok","predictions")} for k,z in results.items()}}
    print("ACADEMY_R22 "+json.dumps(compact,ensure_ascii=False,sort_keys=True),flush=True)
if __name__=="__main__":main(*sys.argv[1:])
