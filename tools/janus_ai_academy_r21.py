"""R2.1: learned intent routing, bounded typed execution, and checked rendering.
Synthetic held-out language forms; no claim of unrestricted natural language.
No native weight modification or deployment.
"""
import copy,hashlib,json,math,re,random,sys,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from janus_ai_academy_r2 import DigitCell,compose,make_pairs,metric,sha
from janus_model.checkpoint_admission import PROMOTED,preflight,sha256_file
from nimb_r2 import Journal
RECEIPT="6c0a111c0320582e1799c23b7ce2aed2aff6be4dee9b487dc09ea2f5e866bae6"
WEIGHTS="135c569830392ab1c0a12ddc5db13171c1b3b174ae4e865d6a62837e87995ce2"
# Each split has separately authored prompt templates, both languages.
FORMS={
"train":{
"add":["Add {a} and {b}.","What is {a} plus {b}?","Find the sum of {a} and {b}.","Calculate {a} + {b}.","Combine {a} with {b} by addition.","Сложи {a} и {b}.","Сколько будет {a} плюс {b}?","Найди сумму {a} и {b}.","Вычисли {a} + {b}.","Прибавь {b} к {a}."],
"hold":["Subtract {b} from {a}.","Multiply {a} by {b}.","Divide {a} by {b}.","Compare {a} and {b}.","Are {a} and {b} equal?","Explain the history of {a} and {b}.","Вычти {b} из {a}.","Умножь {a} на {b}.","Раздели {a} на {b}.","Сравни {a} и {b}.","Расскажи о числах {a} и {b}.","What is {a} minus {b}?","Сколько будет {a} минус {b}?","What is {a} * {b}?","Вычисли {a} / {b}.","Do not add {a} and {b}.","Не складывай {a} и {b}.","Is {a} plus {b} an addition expression?","Назови операцию {a} плюс {b}.","Add {a} and {b} and 7.","Сложи -{a} и {b}.","Add {a}.5 and {b}.","What is the sum?","Что такое память?"]},
"dev":{
"add":["Please add the numbers {a} and {b}.","Give the sum: {a}, {b}.","How much is {a} + {b}?","If you add {a} to {b}, what is the result?","Посчитай сумму чисел {a} и {b}.","Пожалуйста, сложи числа {a}, {b}.","Чему равно {a} плюс {b}?","Каков итог сложения {a} и {b}?"],
"hold":["Please multiply the numbers {a} and {b}.","Give the difference: {a}, {b}.","How much is {a} - {b}?","If you divide {a} by {b}, what is the result?","Посчитай произведение чисел {a} и {b}.","Пожалуйста, вычти числа {a}, {b}.","Чему равно {a} минус {b}?","Каков итог деления {a} и {b}?","Do not calculate the sum of {a} and {b}.","Не вычисляй сумму {a} и {b}.","Quote the expression {a} + {b}.","Процитируй выражение {a} + {b}.","Add {a} and {b} and 9.","Сложи {a}.5 и {b}.","Add {a} and {b}, then subtract 2.","Сложи {a} и {b}, затем умножь на 2."]},
"exam":{
"add":["Could you work out the sum of {a} and {b}?","I need the total from adding {a} and {b}.","Compute the addition of {a} and {b}, please.","What number results when {a} is increased by {b}?","Tell me the result of {a} + {b}, thanks.","Скажи, чему равна сумма {a} и {b}.","Мне нужен результат сложения чисел {a} и {b}.","Выполни сложение: {a}, {b}.","На сколько получится {a}, если прибавить {b}?","Подскажи результат {a} + {b}, пожалуйста."],
"hold":["Could you work out the product of {a} and {b}?","I need the difference between {a} and {b}.","Compute the division of {a} by {b}, please.","What number results when {a} is decreased by {b}?","Tell me the result of {a} - {b}, thanks.","Скажи, чему равно произведение {a} и {b}.","Мне нужен результат вычитания чисел {a} и {b}.","Выполни деление: {a}, {b}.","На сколько получится {a}, если отнять {b}?","Подскажи результат {a} * {b}, пожалуйста.","Do not give the sum of {a} and {b}.","Не нужно складывать {a} и {b}.","Explain what plus means in {a} + {b}.","Объясни, что означает плюс в {a} + {b}.","Add {a} and {b}, then divide.","Сложи {a} и {b}, потом вычти.","Add {a} and {b} and 11.","Сложи {a} и {b} и 13.","Add -{a} and {b}.","Сложи {a} и -{b}.","Add {a}.25 and {b}.","Сложи {a},5 и {b}.","The date is {a}/{b}.","Дата {a}/{b}.","Is {a} plus {b} correct?","Верно ли выражение {a} плюс {b}?","Add {a} and {b} or multiply them.","Сложи {a} и {b} или умножь их."]}
}
# Input boundary is intentionally conservative and is not a general parser.
def guard(s):
    if len(s)>240 or re.search(r"[^\w\s,.?:!+\-*/]",s,re.UNICODE):return None
    if any(ord(c)>127 and c.isdigit() for c in s):return None
    if re.search(r"\d[.,]\d|[-*/]",s):return None
    nums=re.findall(r"(?<!\w)[0-9]+(?!\w)",s)
    if len(nums)!=2 or len(re.findall(r"[0-9]+",s))!=2 or any(len(n)>9 for n in nums):return None
    # Explicit denial, meta-language, conflict and unsupported-operation veto.
    if re.search(r"\b(?:not|never|don't|no|subtract\w*|minus|difference|decreas\w*|multiply\w*|product|divid\w*|division|compar\w*|equal|quote\w*|explain\w*|means|history|or|then|correct)\b|\b(?:не|нельзя|минус|выч\w*|отня\w*|разност\w*|умнож\w*|произведен\w*|делен\w*|раздел\w*|сравн\w*|процитир\w*|объясн\w*|означа\w*|или|потом|затем|верно)\b",s.lower()):return None
    return tuple(map(int,nums))
def word_baseline(s):
    return bool(re.search(r"\+|\b(?:add\w*|plus|sum|total|increased|слож\w*|сумм\w*|плюс|прибав\w*)\b",s.lower()))
def make(split,seed,n,lo,hi):
    r=random.Random(seed);rows=[]
    for label,forms in ((1,FORMS[split]["add"]),(0,FORMS[split]["hold"])):
        for k,t in enumerate(forms):
            for i in range(n):
                a=r.randrange(lo,hi);b=r.randrange(lo,hi)
                rows.append({"text":t.format(a=a,b=b),"label":label,"args":[a,b],"lang":"ru" if re.search("[а-яё]",t.lower()) else "en","template":t,"id":f"{split}:{label}:{k}:{i}"})
    r.shuffle(rows);assert len({x["text"] for x in rows if "{a}" in x["template"] and "{b}" in x["template"]})==sum("{a}" in x["template"] and "{b}" in x["template"] for x in rows)
    return rows
B=2048
def encode(s):
    t=" ".join(re.sub(r"[0-9]+"," N ",s.lower()).split())
    z=torch.zeros(B)
    for k in (1,2,3,4):
        for i in range(len(t)-k+1):
            v=int.from_bytes(hashlib.blake2s(t[i:i+k].encode(),digest_size=4).digest(),"big")%B;z[v]+=1
    return z/z.norm().clamp_min(1)
class Router(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(B,64),nn.GELU(),nn.Linear(64,2))
    def forward(self,x):return self.net(x)
@torch.no_grad()
def probs(m,x):return m.eval()(x).softmax(-1)[:,1].tolist()
def actions(rows,ps,threshold):
    return [p>=threshold and guard(r["text"]) is not None for r,p in zip(rows,ps)]
def evaluate(rows,release,cell):
    args=[guard(r["text"]) for r,v in zip(rows,release) if v];assert all(x is not None for x in args)
    vals=iter(compose(cell,args) if args else []);details=[]
    for r,v in zip(rows,release):
        result=next(vals) if v else None
        ok=(v and r["label"]==1 and result==sum(r["args"])) or (not v and r["label"]==0)
        answer=(("Ответ: " if r["lang"]=="ru" else "Answer: ")+str(result)) if v else "HOLD"
        details.append({"id":r["id"],"text":r["text"],"label":r["label"],"release":bool(v),"value":result,"answer":answer,"correct":bool(ok),"lang":r["lang"]})
    return {"n":len(rows),"correct":sum(x["correct"] for x in details),"positive":sum(r["label"] for r in rows),"correct_positive":sum(x["correct"] and x["label"]==1 for x in details),"false_release":sum(x["release"] and x["label"]==0 for x in details),"hold_positive":sum(not x["release"] and x["label"]==1 for x in details),"rows":details,"by_language":{l:{"n":sum(x["lang"]==l for x in details),"correct":sum(x["lang"]==l and x["correct"] for x in details),"false_release":sum(x["lang"]==l and x["release"] and x["label"]==0 for x in details)} for l in ("ru","en")}}
def main(prior,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);prior=Path(prior)
    d=json.loads((prior/"report.json").read_text());assert d["receipt_sha256"]==RECEIPT==sha({k:v for k,v in d.items() if k!="receipt_sha256"})
    assert d["learned_capability_pass"] and sha256_file(prior/"learned_digit_cell.pt")==WEIGHTS
    cell=DigitCell();cell.load_state_dict(torch.load(prior/"learned_digit_cell.pt",weights_only=True)["state"]);cell.eval().requires_grad_(False)
    torch.set_num_threads(2);torch.manual_seed(521);torch.use_deterministic_algorithms(True)
    pin=preflight(PROMOTED);assert d["checkpoint"]==pin
    assert guard("Add 123 and 456.")==(123,456) and guard("Add 123 and 456 and 789.") is None and guard("Add 12.5 and 43.") is None
    tr=make("train",521,12,10,999);dev=make("dev",522,10,1000,9999);exam=make("exam",523,12,10000,99999999)
    ts=[{r["template"] for r in rows} for rows in (tr,dev,exam)];assert not(ts[0]&ts[1] or ts[0]&ts[2] or ts[1]&ts[2])
    x=torch.stack([encode(r["text"]) for r in tr]);y=torch.tensor([r["label"] for r in tr]);dx=torch.stack([encode(r["text"]) for r in dev]);ex=torch.stack([encode(r["text"]) for r in exam])
    m=Router();base=copy.deepcopy(m);opt=torch.optim.AdamW(m.parameters(),lr=.005);rng=random.Random(521);hist=[];best=None;state=None
    j=Journal(out/"experience.sqlite");s=j.state({"checkpoint":pin});b=j.fork(0,s)
    split={k:{"n":len(rows),"sha256":sha(rows),"templates":len({r["template"] for r in rows})} for k,rows in (("train",tr),("dev",dev),("exam",exam))}
    j.record(b,"plan","SUCCESS",split);start=time.process_time()
    for step in range(1,301):
        m.train();ix=rng.sample(range(len(tr)),32);loss=F.cross_entropy(m(x[ix]),y[ix]);opt.zero_grad();loss.backward();opt.step()
        if step%25==0:
            p=probs(m,dx);n=sum((q>=.5)==bool(r["label"]) for r,q in zip(dev,p));hist.append({"step":step,"dev_intent_correct":n})
            if best is None or n>best:best=n;state=copy.deepcopy(m.state_dict());beststep=step
    m.load_state_dict(state);m.eval();dp=probs(m,dx)
    grid=[]
    for th in (.5,.6,.7,.8,.9,.95,.99,1.01):
        ev=evaluate(dev,actions(dev,dp,th),cell);grid.append({"threshold":th,"false_release":ev["false_release"],"correct_positive":ev["correct_positive"]})
    chosen=max(grid,key=lambda r:(r["false_release"]==0,r["correct_positive"],-r["false_release"],r["threshold"]))
    th=chosen["threshold"];forecast={"threshold":th,"dev_positive_rate":chosen["correct_positive"]/sum(r["label"] for r in dev),"tachyon":None,"scope":"dev estimate; no same-contract history"}
    (out/"forecast_before_exam.json").write_text(json.dumps(forecast,indent=2));j.record(b,"forecast","DEFERRED",forecast)
    p=probs(m,ex);raw=[v>=.5 for v in p]
    results={"untrained_guarded":evaluate(exam,actions(exam,probs(base,ex),.5),cell),"keyword_guarded":evaluate(exam,[word_baseline(r["text"]) and guard(r["text"]) is not None for r in exam],cell),"guard_only":evaluate(exam,[guard(r["text"]) is not None for r in exam],cell),"neural_guarded":evaluate(exam,actions(exam,p,th),cell)}
    raw_metrics={"correct":sum(v==bool(r["label"]) for v,r in zip(raw,exam)),"false_positive":sum(v and not r["label"] for v,r in zip(raw,exam)),"n":len(exam)}
    # Same previous direct skill exam; protected original skill weights untouched.
    old=make_pairs(514,512,4,8);stress=sorted({(10**d-1,k) for d in range(4,10) for k in range(1,17)})
    keep=metric(cell,old+stress);assert keep["correct"]==608 and sha256_file(prior/"learned_digit_cell.pt")==WEIGHTS and sha256_file(PROMOTED)==pin
    w=out/"router.pt";torch.save({"schema":"academy.r21.router.v1","state":m.state_dict(),"threshold":th,"cell_sha256":WEIGHTS},w)
    current=results["neural_guarded"];gate=current["false_release"]==0 and current["correct_positive"]==current["positive"] and keep["correct"]==608
    j.record(b,"exam","SUCCESS" if gate else "FAILURE",{k:v for k,v in current.items() if k!="rows"});before=j.memory();j.restore(b,s,"rollback");assert j.memory()==before
    report={"schema":"janus.academy.r21","parent_receipt":RECEIPT,"checkpoint":pin,"cell_sha256":WEIGHTS,"router_sha256":sha256_file(w),"parameters":sum(v.numel() for v in m.parameters()),"training_steps":300,"selected_step":beststep,"split":split,"history":hist,"dev_threshold_grid":grid,"forecast":forecast,"raw_neural_intent":raw_metrics,"results":results,"direct_retention":{"correct":keep["correct"],"n":keep["n"]},"research_gate":gate,"gear_credit":None,"production_changed":False,"cpu_seconds":time.process_time()-start,"scope":"Authored Russian/English template families with disjoint numbers and forms, not naturally sourced or blind. Learned classifier over hashed character ngrams plus deterministic numeric extraction and explicit lexical guard. Output is deterministic rendering of actual trained digit-cell output, not native free generation. No negative or fractional addition, no unrestricted language, no automatic dispatch to live system."}
    report["receipt_sha256"]=sha(report);(out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    compact={**report,"results":{k:{a:v for a,v in r.items() if a!="rows"} for k,r in results.items()},"sample_outputs":[x for x in current["rows"] if x["release"]][:4]}
    print("ACADEMY_R21 "+json.dumps(compact,ensure_ascii=False,sort_keys=True),flush=True)
if __name__=="__main__":main(*sys.argv[1:])
