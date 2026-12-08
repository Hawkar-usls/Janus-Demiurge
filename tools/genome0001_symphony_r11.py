"""GENOME R1.1: inherited musical conductor, protected specialist adapters,
learned semantic embeddings, numeric channels, recursive prequential Tachyon.
Bounded pilot; no claim of language understanding or native admission."""
import copy,hashlib,json,math,random,re,statistics
from pathlib import Path
from genome0001_symphony_r1 import GENOME_BLOB,build,features,distribution,entropy,argmax
from swarm_prime_r35 import predict,init,train
from swarm_beatmaker_r37 import pick,clip
from swarm_tachyon_conductor_r38 import PredictiveConductor
from swarm_key_prime_evolution import digest
SEED=84118
D=12
B=384
OPS=("magnitude","delta","ratio","unit","uncertainty")
ROLES=("semantic",)+OPS
UNITS={"m":1,"cm":.01,"mm":.001,"km":1000}
ARMS=("round","random","beat","predictive","adaptive","no_numeric","no_embedding","fresh_parent","frozen_self")
def restore():
    raw=Path("genome0001.json").read_bytes()
    assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==GENOME_BLOB
    doc=json.loads(raw)
    cp=json.loads(Path("inherited/genome0001-candidates.json").read_text())["adaptive"]
    report=json.loads(Path("inherited/genome0001-report.json").read_text())
    assert report["source_blob"]==GENOME_BLOB and report["source_preserved"]
    cp["pool"]={int(k):v for k,v in cp["pool"].items()}
    x=cp["conductor"]
    for k in ("weights","updates","confidence","lr"):x[k]={int(h):v for h,v in x[k].items()}
    x["brain"]["memory"]={int(k):v for k,v in x["brain"]["memory"].items()}
    assert digest(cp)==report["arms"]["adaptive"]["after_sha256"]
    assert set(cp["pool"])==set(range(1,38))
    return doc,cp
def conductor(cp):
    c=PredictiveConductor();x=cp["conductor"]
    for k in ("weights","updates","confidence","lr"):setattr(c.tachyon,"w" if k=="weights" else k,copy.deepcopy(x[k]))
    for k in ("step","pattern","theta"):setattr(c.brain,k,x["brain"][k])
    c.brain.memory={k:tuple(v) for k,v in x["brain"]["memory"].items()}
    c.credit={tuple(k):tuple(v) for k,v in x["credit"]};c.credit_updates=x["credit_updates"]
    return c
def buckets(s):
    ts=re.findall(r"[^\W_]+",s.lower())
    keys=set(ts)
    for t in ts:
        if len(t)>4:keys.update(t[j:j+3] for j in range(len(t)-2))
    return sorted({int.from_bytes(hashlib.sha256(k.encode()).digest()[:4],"big")%B for k in keys}) or [0]
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def avg(t,ids):return [sum(t[k][j] for k in ids)/len(ids) for j in range(D)]
def emb(t,q,cs):return [20*dot(avg(t,q),avg(t,c)) for c in cs]
def embtrain(t,q,cs,y):
    u=avg(t,q);vs=[avg(t,c) for c in cs];p=distribution([20*dot(u,v) for v in vs])
    err=[float(k==y)-v for k,v in enumerate(p)]
    g=[sum(e*v[j] for e,v in zip(err,vs)) for j in range(D)]
    for i in q:
        for j in range(D):t[i][j]=clip(t[i][j]+.35*g[j]/len(q),-2,2)
    for ids,e in zip(cs,err):
        for i in ids:
            for j in range(D):t[i][j]=clip(t[i][j]+.35*e*u[j]/len(ids),-2,2)
def source_numbers(doc):
    s={x["n"]:x for x in doc["sections"]};obs=s[2]["example"]["observation"]
    return [obs["resource_usage"],obs["prediction_accuracy"]]+[x["accuracy"] for x in s[9]["example"]["history"]]+[x["agents"] for x in s[9]["example"]["history"]]+[x["logit"] for x in s[10]["simulation"]["candidates"]]
def numeric_value(c,op):
    a,b=c["a"],c["b"]
    return {"magnitude":b,"delta":b-a,"ratio":b/a,"unit":b*UNITS[c["unit"]],"uncertainty":-c["error"]}[op]
def numbers(doc,split):
    rng=random.Random(SEED+(0 if split=="train" else 991));source=source_numbers(doc);rows=[]
    queries={"magnitude":("наибольшее значение","где итоговая величина максимальна"),"delta":("максимальный прирост","где разность нового и старого больше всего"),"ratio":("наибольшее отношение","где кратность увеличения максимальна"),"unit":("самая большая длина в метрах","какой размер больше после приведения единиц"),"uncertainty":("минимальная ошибка","какое измерение имеет наименьшую погрешность")}
    for op in OPS:
        for j in range(32 if split=="train" else 24):
            cs=[]
            for k in range(4):
                a=abs(source[(j+k)%len(source)])+rng.uniform(.2,4) if split=="train" else rng.uniform(.05,100)
                b=max(.001,a+rng.uniform(-.8*a,1.5*a))
                c={"a":round(a,6),"b":round(b,6),"unit":rng.choice(list(UNITS)),"error":round(rng.uniform(.001,2),6)}
                cs.append(c)
            y=argmax([numeric_value(c,op) for c in cs])
            rows.append({"q":queries[op][split!="train"],"op":op,"c":[{"title":"measurement","text":json.dumps(c),"num":c} for c in cs],"y":y})
    rng.shuffle(rows);return rows
def semantic(rows):
    return [dict(r,op="semantic") for r in rows]
def signed(v):return math.copysign(math.log1p(abs(v)),v)
def norm(xs):
    m=max(1e-9,max(abs(v) for v in xs));return [v/m for v in xs]
def prep(row):
    q=buckets(row["q"]);cs=[buckets(c["title"]+" "+c["text"][:1600]) for c in row["c"]]
    lex=[features(row["q"],c) for c in row["c"]]
    nums={op:norm([signed(numeric_value(c["num"],op)) for c in row["c"]]) if "num" in row["c"][0] else [0.]*4 for op in OPS}
    return q,cs,lex,nums
def xfeatures(role,base,e,nums,k,arm):
    # Role-specific channels; numerical feature is not a target label.
    if role=="semantic":return [base[0],base[1],base[2],e if arm!="no_embedding" else 0.]
    if arm=="no_numeric":return [base[0],base[1],base[2],e if arm!="no_embedding" else 0.]
    return [nums[role][k],nums[role][k]**2,base[2],e if arm!="no_embedding" else 0.]
def ce(scores,y):return -math.log(max(distribution(scores)[y],1e-12))
class SelfTachyon:
    """Prequential meta-model: predict training loss, gain, own forecast error,
    and its own error forecast error. All four targets settled after forecast."""
    def __init__(self):
        self.w=[[0.]*9 for _ in range(4)];self.last=[1.386,0.,0.,0.];self.updates=0
    def issue(self,unc,step,n,kind,previous_entropy):
        x=[1.,unc/12,min(step/300,1),n/37,kind/5,previous_entropy/12]+[clip(v,-2,2) for v in self.last[:3]]
        return x,[clip(self.last[k]+dot(self.w[k],x),-3,4) for k in range(4)],self.last[:]
    def settle(self,x,p,actual,learn):
        targets=[actual[0],actual[1],abs(actual[0]-p[0]),0.]
        targets[3]=abs(targets[2]-p[2])
        if learn:
            for k in range(4):
                e=clip(targets[k]-p[k],-1,1)
                self.w[k]=[clip(v+.035*e*f,-3,3) for v,f in zip(self.w[k],x)]
            self.last=targets;self.updates+=1
        return targets
def newstate(cp,arm):
    rng=random.Random(SEED);p=copy.deepcopy(cp["pool"]);shared=copy.deepcopy(cp["shared"])
    if arm=="fresh_parent":
        for i,a in p.items():
            a["model"]=init(SEED+i);a["settlements"]=0;a["advantage_sum"]=0.;a["observations"]=0
        shared=init(SEED);c=PredictiveConductor()
    else:c=conductor(cp)
    adapters={i:init(SEED+100+i) for i in p};table=[[rng.uniform(-.15,.15) for _ in range(D)] for _ in range(B)]
    return p,shared,c,adapters,table,SelfTachyon()
def run(state,rows,arm,learn,seed):
    p,shared,c,adapters,t,meta=state;rng=random.Random(seed);counts={};trace=[]
    prev_e=6.;prev_loss=1.386;c.begin();c.tachyon.observe(prev_e,learn=False);future=c.tachyon.issue()
    for step,row in enumerate(rows):
        q,cs,lex,nums=prep(row);ee=emb(t,q,cs);op=row["op"];kind=ROLES.index(op)
        # Adaptive pairs maintain mean budget 23, no duplicated agents per question.
        n=(29 if prev_e>6 else 17) if arm=="adaptive" and step%2==0 else (46-trace[-1]["n"] if arm=="adaptive" else 23)
        if arm=="adaptive" and step%2==1:n=46-trace[-1]["n"]
        elig=set(p);chosen=[];scores=[0.]*4
        # Precommit meta forecast before agent selection or any target access.
        mx,mp,baseline=meta.issue(prev_e,step,n,kind,prev_e)
        for slot in range(n):
            predicted=arm in ("predictive","adaptive","no_numeric","no_embedding","fresh_parent","frozen_self")
            c.brain.state(entropy=future["2"]["entropy"] if predicted and future else prev_e,loss=prev_loss,fit=1/(1+prev_loss),sync=1-prev_e/12,activity=slot/n,attention=prev_e/12,drift=clip(abs(mp[2])))
            note=c.brain.note()
            # Every role remains eligible; musical pitch and observed task kind bias selection.
            if arm=="round":i=pick(p,elig,note,slot,counts,"round_robin")
            elif arm=="random":i=rng.choice(sorted(elig))
            else:
                preferred={i for i in elig if ROLES[(i-1)%6]==op}
                candidates=preferred if preferred and (slot%3!=2) else elig
                i=c.choose(p,candidates,counts,note,future,True) if predicted else pick(p,candidates,note,slot,counts)
            elig.remove(i);counts[i]=counts.get(i,0)+1;role=ROLES[(i-1)%6]
            xf=[xfeatures(role,lex[k],ee[k],nums,k,arm) for k in range(4)]
            old=[s/max(1,slot) for s in scores]
            vals=[predict(adapters[i],x)[0]+.10*predict(p[i]["model"],lex[k])[0] for k,x in enumerate(xf)]
            # Sequence matters: update working state after each specialist.
            weight=1.+.3*float(role==op)+.15*math.tanh(prev_e/12+slot/n)
            scores=[s+weight*v for s,v in zip(scores,vals)]
            chosen.append((i,note,role,xf,old,[s/(slot+1) for s in scores],weight))
        def aggregate():
            e2=emb(t,q,cs);out=[0.]*4
            for i,note,role,xf,old,new,w in chosen:
                for k in range(4):out[k]+=w*(predict(adapters[i],xfeatures(role,lex[k],e2[k],nums,k,arm))[0]+.10*predict(p[i]["model"],lex[k])[0])
            return [v/n+.1*predict(shared,lex[k])[0] for k,v in enumerate(out)]
        final=[v/n+.1*predict(shared,lex[k])[0] for k,v in enumerate(scores)]
        pre={"q":row["q"],"c_sha":digest(row["c"]),"scores":final,"agents":[i for i,*_ in chosen],"notes":[note for _,note,*_ in chosen],"meta_forecasts":mp,"meta_persistence":baseline,"future":future,"state_before":digest({"adapters":adapters,"embeddings":t,"meta":meta.w})}
        receipt=digest(pre)
        y=row["y"];l=ce(final,y);e=entropy(distribution(final));gain=0.
        if learn:
            for i,note,role,xf,old,new,w in chosen:
                for k,x in enumerate(xf):train(adapters[i],x,float(k==y))
                reward=clip(ce(old,y)-ce(new,y),-1,1)
                c.brain.remember(note["semi"],clip(.5+.5*reward))
                if predicted:
                    regime=min(3,int(future["2"]["entropy"]/3)) if future else 0
                    c.settle((i,regime,note["kind"]),reward)
            if arm!="no_embedding":embtrain(t,q,cs,y)
            gain=l-ce(aggregate(),y)
        actual=meta.settle(mx,mp,[l,gain],learn and arm!="frozen_self")
        c.tachyon.observe(e,learn=learn and predicted and arm!="frozen_self");future=c.tachyon.issue()
        prev_e=e;prev_loss=l if learn else 1.386
        trace.append({"n":n,"op":op,"correct":argmax(final)==y,"loss":l,"target":y,"pre":pre,"receipt":receipt,"meta_actual":actual,"same_example_gain":gain})
    metrics={}
    for k in ROLES:
        a=[r for r in trace if r["op"]==k]
        if a:metrics[k]={"n":len(a),"accuracy":sum(r["correct"] for r in a)/len(a)}
    errors=[statistics.mean(abs(r["meta_actual"][k]-r["pre"]["meta_forecasts"][k]) for r in trace) for k in range(4)]
    bases=[statistics.mean(abs(r["meta_actual"][k]-r["pre"]["meta_persistence"][k]) for r in trace) for k in range(4)]
    return {"n":len(trace),"accuracy":sum(r["correct"] for r in trace)/len(trace),"loss":statistics.mean(r["loss"] for r in trace),"calls":sum(r["n"] for r in trace),"by_role":metrics,"meta_mae":errors,"meta_persistence_mae":bases,"trace":trace}
def snap(s):
    p,shared,c,a,t,m=s
    return {"protected_pool":p,"protected_shared":shared,"conductor":c.snapshot(),"adapters":a,"embeddings":t,"meta":{"weights":m.w,"last":m.last,"updates":m.updates}}
def main():
    doc,cp=restore();tr,rr,te=build(doc)
    train_rows=semantic(tr)+numbers(doc,"train");random.Random(SEED).shuffle(train_rows)
    test_rows=semantic(rr+te)+numbers(doc,"test");random.Random(SEED+2).shuffle(test_rows)
    result={"schema":"janus.genome0001.r11.recursive_tachyon.v1","parent":digest(cp),"source_blob":GENOME_BLOB,"status":"PILOT_ONLY","native_admission":"HOLD","gs_changed":False,"external_provider_calls":0,"meta_targets":["preupdate loss","same-example loss improvement","own loss forecast absolute error","own error forecast absolute error"],"arms":{}}
    states={};parent_hash=digest(cp)
    for arm in ARMS:
        s=newstate(cp,arm);before=copy.deepcopy(snap(s));protected=digest([s[0],s[1]])
        pre=run(copy.deepcopy(s),test_rows,arm,False,SEED)
        training=run(s,train_rows,arm,True,SEED+1)
        post=run(copy.deepcopy(s),test_rows,arm,False,SEED)
        after=snap(s);assert digest([s[0],s[1]])==protected
        assert digest(before["adapters"])!=digest(after["adapters"])
        if arm!="frozen_self":assert after["meta"]["updates"]==len(train_rows)
        else:assert after["meta"]["updates"]==0
        result["arms"][arm]={"before_sha256":digest(before),"after_sha256":digest(after),"baseline":pre,"training":training,"test":post,"meta_updates":after["meta"]["updates"],"protected_sha256":protected}
        states[arm]=after
        print("R11_ARM",json.dumps({"arm":arm,"before":pre["accuracy"],"after":post["accuracy"],"roles":post["by_role"],"train_meta_mae":training["meta_mae"],"train_meta_persistence":training["meta_persistence_mae"],"calls":training["calls"],"meta_updates":after["meta"]["updates"]},separators=(",",":")),flush=True)
    assert digest(cp)==parent_hash
    result["limitations"]=["evidence selection, not free text comprehension","numeric tasks generated with known symbolic answers; learned adapter uses explicit numeric transforms","same-example gain not generalization; blind test no learning","forecasting at whole training-example granularity, not each individual gradient","no native retention exam; protected parent unchanged","meta predictor bounded online linear model; finite recursive depth two"]
    Path("r11-report.json").write_text(json.dumps(result,ensure_ascii=False,allow_nan=False)+"\n")
    Path("r11-candidates.json").write_text(json.dumps(states,ensure_ascii=False,allow_nan=False)+"\n")
    print("R11_COMPLETE_NATIVE_HOLD",flush=True)
if __name__=="__main__":main()
