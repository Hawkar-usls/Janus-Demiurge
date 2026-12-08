"""GENOME 0001 R1: inherited BrainWave/Tachyon + 37 neural agents.
Restricted pilot: evidence-section retrieval, not general comprehension.
No provider, trading, token credits or native admission.
"""
import copy, hashlib, json, math, random, re, statistics
from pathlib import Path
from collections import Counter
from swarm_prime_r35 import init, predict, train
from swarm_beatmaker_r37 import pick, clip
from swarm_tachyon_conductor_r38 import PredictiveConductor
from swarm_key_prime_evolution import digest

GENOME_BLOB="2b128f383bd0b095bb7e1c043caf505b3c6c350f"
SEED=84117
# Training paraphrases and separate re-read questions; section IDs are labels only.
TRAIN=[
(1,"чтение осмысление усвоение"),(2,"парсер структура типы ключи"),(3,"токен идентификатор словарь"),
(4,"эмбеддинг вектор матрица"),(5,"семантическое пространство смысловая близость"),
(6,"внимание query key value"),(7,"нейросетевые слои нормализация"),
(8,"граф отношения модель мира"),(9,"гипотеза закономерность точность агентов"),
(10,"логиты вероятность генерация"),(11,"память контекст веса"),
(12,"обратное распространение градиент потеря"),(13,"органы обучение дирижирование"),
(14,"уровни зрелости L0 L9"),(15,"геном хеши assimilation"),(16,"интеллектуальный перенос способность")]
REREAD=[
(1,"разница между получением информации и долговременным приобретением"),
(2,"декодирование объекта и определение логического значения"),
(3,"деление текста на числовые идентификаторы"),
(4,"начальное многомерное представление символов"),
(5,"распределённая смысловая близость понятий"),
(6,"сопоставление запроса с ключами и значениями"),
(7,"остаточные соединения и абстракции"),
(8,"реконструкция неявных связей между сущностями"),
(9,"почему четырёх наблюдений недостаточно для причинности"),
(10,"как выбирается следующий элемент ответа"),
(11,"что хранится в KV cache и внешней базе"),
(12,"как ошибка меняет параметры нейросети"),
(13,"кто проверяет происхождение и допускает способность"),
(14,"стадии освоения от RAW до TRANSFER"),
(15,"поля наблюдений гипотез и контрольных хешей"),
(16,"применение приобретённого принципа за пределами области")]
# Unseen document families, with independently written queries; no training on these.
FAMILIES=[
("astronomy", [("astrometry","координаты положение объекта угловая ошибка","где находится источник и насколько точно"),("photometry","яркость поток фильтр величина","измерение светового потока"),("provenance","каталог источник наблюдатель квитанция","происхождение записи и каталог"),("hypothesis","кандидат предположение не подтверждено","проверяемая гипотеза не доказанный факт")]),
("garden", [("irrigation","полив вода влажность грунта","влажность почвы и полив"),("soil","кислотность pH состав почвы","кислотность и грунт"),("weather","дождь температура ветер прогноз","прогноз осадков и ветра"),("harvest","урожай масса число плодов","масса собранных плодов")]),
("library", [("catalog","автор название идентификатор книги","идентификатор и автор произведения"),("loan","выдача возврат срок читатель","когда читатель должен вернуть книгу"),("conservation","реставрация повреждение бумаги","восстановление повреждённой бумаги"),("audit","проверка квитанция происхождение запись","подтверждение происхождения записи")]),
("laboratory", [("control","контрольная группа базовый уровень","базовый контроль сравнения"),("treatment","эксперимент воздействие вмешательство","вмешательство в эксперименте"),("measurement","измерение температура точность","точность измерения температуры"),("uncertainty","погрешность интервал неопределённость","интервал неопределённости")])]
def words(s):return set(re.findall(r"[\w]+",s.lower()))
def grams(s):
    s=" ".join(sorted(words(s)))
    return {s[i:i+3] for i in range(max(0,len(s)-2))}
def overlap(a,b):return len(a&b)/max(1,len(a))
def features(q,c):
    title=c["title"];body=c["text"]
    return [overlap(words(q),words(title)),overlap(words(q),words(body)),overlap(grams(q),grams(title+" "+body)),min(1,math.log1p(len(body))/10)]
def load():
    raw=Path("genome0001.json").read_bytes()
    assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==GENOME_BLOB,"GENOME blob mismatch"
    doc=json.loads(raw);assert [s["n"] for s in doc["sections"]]==list(range(1,17))
    cp=json.loads(Path("inherited/r391-checkpoint.json").read_text())
    report=json.loads(Path("inherited/r391-report.json").read_text())
    cp["pool"]={int(k):v for k,v in cp["pool"].items()}
    x=cp["conductor"]
    for k in ("weights","updates","confidence","lr"):x[k]={int(h):v for h,v in x[k].items()}
    x["brain"]["memory"]={int(k):v for k,v in x["brain"]["memory"].items()}
    assert digest(cp)==report["checkpoint_sha256"],"R391 digest mismatch"
    assert set(cp["pool"])==set(range(1,38))
    assert all(a["model"]["updates"]>0 for a in cp["pool"].values())
    assert sum(a["model"]["updates"] for a in cp["pool"].values())==report["personal_updates"]
    return doc,cp,report
def restore(cp):
    c=PredictiveConductor();x=cp["conductor"]
    for k in ("weights","updates","confidence","lr"):
        setattr(c.tachyon,"w" if k=="weights" else k,copy.deepcopy(x[k]))
    for k in ("step","pattern","theta"):setattr(c.brain,k,x["brain"][k])
    c.brain.memory={k:tuple(v) for k,v in x["brain"]["memory"].items()}
    c.credit={tuple(k):tuple(v) for k,v in x["credit"]};c.credit_updates=x["credit_updates"]
    return c
def build(doc):
    rng=random.Random(SEED)
    sections={s["n"]:{"title":s["title"],"text":json.dumps({k:v for k,v in s.items() if k not in ("n","title")},ensure_ascii=False)} for s in doc["sections"]}
    def examples(qs,reps):
        out=[]
        for j in range(reps):
            for target,q in qs:
                ids=[target]+rng.sample([i for i in sections if i!=target],3);rng.shuffle(ids)
                out.append({"q":q,"c":[sections[i] for i in ids],"y":ids.index(target),"target_section":target})
        rng.shuffle(out);return out
    tr=examples(TRAIN,6);rr=examples(REREAD,1);transfer=[]
    for domain,rows in FAMILIES:
        for repeat in range(3):
            for label,body,q in rows:
                items=[{"title":k,"text":v+"; "+domain+" record"} for k,v,_ in rows]
                rng.shuffle(items);transfer.append({"q":q,"c":items,"y":next(i for i,c in enumerate(items) if c["title"]==label),"domain":domain})
    rng.shuffle(transfer);return tr,rr,transfer
def distribution(scores):
    m=max(scores);p=[math.exp(clip(v-m,-20,0)) for v in scores];return [v/sum(p) for v in p]
def entropy(p):return -sum(v*math.log(max(v,1e-12)) for v in p)/math.log(len(p))*12
def argmax(xs):return max(range(len(xs)),key=lambda i:(xs[i],-i))
def loss(scores,y):return -math.log(max(distribution(scores)[y],1e-12))
def fresh(cp):
    pool=copy.deepcopy(cp["pool"])
    for i,a in pool.items():
        a["model"]=init(SEED+i);a["settlements"]=0;a["advantage_sum"]=0.;a["observations"]=0;a["novelty"]=0
    return pool,init(SEED),PredictiveConductor()
def exercise(pool,shared,c,rows,policy,learn,seed):
    rng=random.Random(seed);counts={};trace=[];prev_entropy=6.;prev_loss=1.386;c.begin()
    c.tachyon.observe(prev_entropy,learn=False);forecast=c.tachyon.issue()
    for row in rows:
        fs=[features(row["q"],a) for a in row["c"]]
        eligible=set(pool);sums=[0.]*len(fs);slots=[]
        # For fixed-budget controls all use 23. Adaptive balances alternating
        # 17/29 at exactly 23 mean over each pair; allocation based on prior entropy.
        if policy=="adaptive":
            if len(trace)%2==0:n=29 if prev_entropy>6 else 17
            else:n=46-trace[-1]["n"]
        else:n=23
        order=list(sorted(pool));rng.shuffle(order)
        konami=[1,1,2,2,3,4,3,4,5,6]
        for j in range(n):
            c.brain.state(entropy=forecast["2"]["entropy"] if forecast and policy in ("predictive","adaptive","fresh") else prev_entropy,
                          loss=prev_loss,fit=1/(1+prev_loss),sync=1-prev_entropy/12,activity=j/n,attention=prev_entropy/12,drift=0)
            note=c.brain.note()
            if policy=="random":i=next(k for k in order if k in eligible)
            elif policy=="konami":
                target=konami[j%len(konami)];i=min(eligible,key=lambda k:((k-target)%37,k))
            elif policy=="round":i=pick(pool,eligible,note,j,counts,"round_robin")
            elif policy in ("predictive","adaptive","fresh","frozen_tachyon"):
                i=c.choose(pool,eligible,counts,note,forecast,True)
            else:i=pick(pool,eligible,note,j,counts,"beatmaker")
            eligible.remove(i);counts[i]=counts.get(i,0)+1
            old=[v/max(1,j) for v in sums]
            values=[predict(pool[i]["model"],x)[0] for x in fs]
            sums=[a+b for a,b in zip(sums,values)]
            new=[v/(j+1) for v in sums]
            slots.append((i,note,old,new, min(3,int(forecast["2"]["entropy"]/3)) if forecast else 0))
        shared_values=[predict(shared,x)[0] for x in fs]
        scores=[.75*v/n+.25*s for v,s in zip(sums,shared_values)]
        # Labels accessed only after complete prediction and committed trace.
        pred=argmax(scores);p=distribution(scores)
        pre={"question":row["q"],"candidate_sha256":digest(row["c"]),"pred":pred,"scores":scores,"order":[i for i,*_ in slots],"notes":[note for _,note,*_ in slots]}
        receipt=digest(pre);y=row["y"]
        l=loss(scores,y);e=entropy(p)
        if learn:
            for i,note,old,new,regime in slots:
                reward=clip(loss(old,y)-loss(new,y),-1,1);a=pool[i]
                a["settlements"]+=1;a["observations"]+=1;a["advantage_sum"]+=reward
                for k,x in enumerate(fs):train(a["model"],x,1. if k==y else 0.)
                if policy in ("predictive","adaptive","fresh"):
                    c.settle((i,regime,note["kind"]),reward)
                if policy not in ("frozen_beat","frozen_tachyon"):c.brain.remember(note["semi"],clip(.5+.5*reward))
            for k,x in enumerate(fs):train(shared,x,1. if k==y else 0.)
        c.tachyon.observe(e,learn=learn and policy in ("predictive","adaptive","fresh"))
        forecast=c.tachyon.issue()
        # On blind test do not feed true-label loss into subsequent routing.
        prev_loss=l if learn else 1.386;prev_entropy=e
        trace.append({"precommit":pre,"sha256":receipt,"target":y,"correct":pred==y,"loss":l,"entropy":e,"n":n})
    return {"n":len(trace),"accuracy":sum(x["correct"] for x in trace)/len(trace),"mean_loss":statistics.mean(x["loss"] for x in trace),"agent_calls":sum(x["n"] for x in trace),"candidate_forward_calls":4*sum(x["n"] for x in trace)+4*len(trace),"trace":trace}
def main():
    doc,cp,parent=load();tr,rr,te=build(doc)
    assert not set(q for _,q in TRAIN)&set(q for _,q in REREAD)
    baseline_sha=digest(cp);out={"schema":"janus.genome0001.symphony.r1","status":"PILOT_ONLY","source_blob":GENOME_BLOB,"parent_checkpoint_sha256":baseline_sha,"parent_run":47952474597,"inherited_agents":len(cp["pool"]),"parent_updates":parent["personal_updates"],"external_provider_calls":0,"paid_provider_calls":0,"native_admission":"HOLD","gs_changed":False,"scope":"four-choice evidence section retrieval, not open-ended understanding","dataset":{"training":len(tr),"reread":len(rr),"transfer":len(te),"train_questions":16,"transfer_families":4,"transfer_unique_questions":16},"arms":{}}
    states={}
    for policy in ["round","random","konami","frozen_beat","frozen_tachyon","predictive","adaptive","fresh"]:
        if policy=="fresh":pool,shared,c=fresh(cp)
        else:pool,shared,c=copy.deepcopy(cp["pool"]),copy.deepcopy(cp["shared"]),restore(cp)
        before=digest({"pool":pool,"shared":shared,"conductor":c.snapshot()})
        base=exercise(copy.deepcopy(pool),copy.deepcopy(shared),copy.deepcopy(c),rr,policy,False,SEED)
        base_transfer=exercise(copy.deepcopy(pool),copy.deepcopy(shared),copy.deepcopy(c),te,policy,False,SEED)
        training=exercise(pool,shared,c,tr,policy,True,SEED+1)
        state={"pool":pool,"shared":shared,"conductor":c.snapshot()};after=digest(state)
        reread=exercise(copy.deepcopy(pool),copy.deepcopy(shared),copy.deepcopy(c),rr,policy,False,SEED)
        transfer=exercise(copy.deepcopy(pool),copy.deepcopy(shared),copy.deepcopy(c),te,policy,False,SEED)
        assert before!=after
        out["arms"][policy]={"before_sha256":before,"after_sha256":after,"baseline":base,"baseline_transfer":base_transfer,"training":training,"reread":reread,"transfer":transfer,"personal_updates":sum(a["model"]["updates"] for a in pool.values()),"tachyon_updates":c.tachyon.updates,"credit_updates":c.credit_updates,"forecast_mae":{str(h):statistics.mean([x["error"] for x in v]) if v else None for h,v in c.tachyon.errors.items()}}
        states[policy]=state
        print("GENOME_ARM",policy,"before",base["accuracy"],"reread",reread["accuracy"],"transfer",transfer["accuracy"],"calls",training["agent_calls"],flush=True)
    assert digest(cp)==baseline_sha
    out["source_preserved"]=True
    out["limitations"]=["retrieval only; no generative language learning","manually designed queries and four features","repeated training and transfer questions not independent samples","no original BTC retention re-exam: original artifact is preserved, native admission HOLD","Tachyon observes candidate uncertainty, not market entropy; domain transfer must be evaluated","inherited BrainWave snapshot lacks transient arp and smoothed state; original restore semantics used"]
    Path("genome0001-report.json").write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    Path("genome0001-candidates.json").write_text(json.dumps(states,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print("GENOME0001_PILOT_COMPLETE_NATIVE_HOLD",flush=True)
if __name__=="__main__":main()
