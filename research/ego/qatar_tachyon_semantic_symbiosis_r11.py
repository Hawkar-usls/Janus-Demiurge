"""R1.1 paired intervention utility. Original TACHYON and SELF-TACHYON,
online Qatar sense adaptation, original BEATMAKER local metric sonification.
Research only: authored feedback, character ngram proxy, no native promotion.
"""
import argparse,collections,copy,json,math,pathlib,random,re,sys
from qatar_language_interface_r1 import *
from qatar_contextual_generation_r12 import FAMILIES,chrf
from qatar_tachyon_predictive_r1 import FRESH as PREVIOUS,read
FRESH=[
("The archer kept the bow near the quiver.","bow",0,"Лучник держал лук рядом с колчаном.","Лучник тримав лук біля сагайдака."),
("The hunter aimed his bow at a distant target.","bow",0,"Охотник нацелил лук на далёкую мишень.","Мисливець націлив лук на далеку мішень."),
("The little girl put a bow on her present.","bow",1,"Девочка прикрепила бант к своему подарку.","Дівчинка прикріпила бант до свого подарунка."),
("A golden bow decorated the parcel.","bow",1,"Золотой бант украшал посылку.","Золотий бант прикрашав посилку."),
("The children played on the grassy bank of the river.","bank",0,"Дети играли на травянистом берегу реки.","Діти гралися на трав'янистому березі річки."),
("The boat drifted away from the bank.","bank",0,"Лодка отплыла от берега.","Човен відплив від берега."),
("The bank refused to lend him money.","bank",1,"Банк отказался одолжить ему деньги.","Банк відмовився позичити йому гроші."),
("The woman transferred money to the bank.","bank",1,"Женщина перевела деньги в банк.","Жінка переказала гроші до банку."),
("The old key no longer opened the door.","key",0,"Старый ключ больше не открывал дверь.","Старий ключ більше не відчиняв двері."),
("The guard removed the key from the lock.","key",0,"Охранник вынул ключ из замка.","Охоронець вийняв ключ із замка."),
("The orchestra performed the song in a minor key.","key",1,"Оркестр исполнил песню в минорной тональности.","Оркестр виконав пісню в мінорній тональності."),
("The composer changed the key during rehearsal.","key",1,"Композитор изменил тональность во время репетиции.","Композитор змінив тональність під час репетиції."),
("The shepherd drank from a clear spring.","spring",0,"Пастух пил из чистого родника.","Пастух пив із чистого джерела."),
("The village collected water from the nearby spring.","spring",0,"Деревня набирала воду из близлежащего родника.","Село набирало воду з найближчого джерела."),
("The trees blossomed in early spring.","spring",1,"Деревья зацвели ранней весной.","Дерева зацвіли ранньою весною."),
("The weather grew warmer as spring approached.","spring",1,"Погода становилась теплее с приближением весны.","Погода ставала теплішою з наближенням весни."),
("The archer did not draw the bow.","bow",0,"Лучник не натянул лук.","Лучник не натягнув лук."),
("She removed the bow from the decorated gift.","bow",1,"Она сняла бант с украшенного подарка.","Вона зняла бант з прикрашеного подарунка."),
("The river did not overflow its bank.","bank",0,"Река не вышла из берегов.","Річка не вийшла з берегів."),
("The bank did not approve the loan.","bank",1,"Банк не одобрил кредит.","Банк не схвалив кредит."),
("The nurse did not call the doctor.",None,None,"Медсестра не позвала врача.","Медсестра не покликала лікаря."),
("The nurse called the doctor.",None,None,"Медсестра позвала врача.","Медсестра покликала лікаря."),
("The farmer thanked the driver.",None,None,"Фермер поблагодарил водителя.","Фермер подякував водієві."),
("The driver thanked the farmer.",None,None,"Водитель поблагодарил фермера.","Водій подякував фермерові.")]
def main(a):
    sys.path.insert(0,str(a.tachyon_tools.resolve()))
    from swarm_tachyon_conductor_r38 import Tachyon,H
    from swarm_beatmaker_r37 import BrainWave
    from swarm_key_prime_evolution import digest
    from tachyon_self_triforce_r11 import Ledger
    import torch
    from torch import nn
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from transformers import MarianTokenizer,MarianMTModel
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    q=a.qatar;prev=a.previous
    prior=read(prev/"result.json");r12=read(q/"result.json")
    assert prior["status"]=="SHADOW_FAIL" and r12["status"]=="SHADOW_FAIL"
    cp=q/"101-aligned.pt";ph=file_sha(cp)
    assert ph=="b0c7e8aa03646790b51fd1581e70f87f8f88a99be447ba4806b7661e131c5979"
    rejected=prev/"qatar-adaptive-sense.pt";assert file_sha(rejected)==prior["qatar_candidate_sha256"]
    saved=torch.load(cp,weights_only=True);contract=read(q/"contract.json");receipts=read(q/"marian-receipts.json")
    historical=read(q/"exam.json");past=read(prev/"exam.json");assert len(historical)==40 and len(past)==40
    assert not {r[0] for r in FRESH}&({r["text"] for r in contract["train"]+contract["test"]}|{r[0] for r in PREVIOUS})
    atlas=load_atlas();indices=saved["qatar_ids"];families=saved["families"];lookup={v:i+1 for i,v in enumerate(indices)}
    gloss={f:[s[0] for s in ss] for f,ss in FAMILIES}
    class Sense(nn.Module):
        def __init__(self):
            super().__init__();self.emb=nn.Embedding(len(indices)+1,32,padding_idx=0);self.fam=nn.Embedding(len(families),8);self.head=nn.Sequential(nn.Linear(40,32),nn.GELU(),nn.Linear(32,2))
        def forward(self,x,f):
            m=x!=0;v=(self.emb(x)*m[:,:,None]).sum(1)/m.sum(1,keepdim=True).clamp_min(1);return self.head(torch.cat([v,self.fam(f)],-1))
    frozen=Sense();frozen.load_state_dict(saved["state"]);frozen.eval();adaptive=copy.deepcopy(frozen)
    prior_sense=Sense();prior_sense.load_state_dict(torch.load(rejected,weights_only=True)["state"]);prior_sense.eval()
    opt=torch.optim.AdamW(adaptive.parameters(),lr=.001)
    def pack(src,fam):
        ids=[lookup.get(atlas.get(w,-1),0) for w in normalized(src) if w!=fam]
        return torch.tensor([ids]),torch.tensor([families.index(fam)])
    def rewrite(src,fam,m):
        if fam is None:return src,None,1.
        x,f=pack(src,fam)
        with torch.inference_mode():p=m(x,f).softmax(-1)[0];i=int(p.argmax())
        return re.sub(r"\b"+fam+r"\b",gloss[fam][i],src,count=1,flags=re.I),i,float(p[i])
    def feature(src,fam,sense,conf):
        return torch.tensor([1.,conf,len(normalized(src))/20,float("not" in normalized(src))]+[float(fam==f and sense==i) for f in families for i in (0,1)],dtype=torch.float64)
    def key(f,s):return str((f,s))
    def avg(x):return sum(x)/len(x) if x else 0.
    def clip1(x):return max(-1.,min(1.,x))
    class Utility:
        def __init__(self):
            self.t=Tachyon();self.self_t=Tachyon();self.hist=[];self.group=collections.defaultdict(list);self.A=torch.eye(12,dtype=torch.float64)*2;self.b=torch.zeros(12,dtype=torch.float64)
            self.err=collections.defaultdict(list);self.issued={};self.prev_self=None;self.selfhist=[];self.update_count=0
        def predict(self,x,f,s,tick):
            tf=self.t.issue();sf=self.self_t.issue()
            mean=avg(self.hist);base=avg(self.group[key(f,s)]) if self.group[key(f,s)] else mean
            n=len(self.group[key(f,s)]);family=(n*base+4*mean)/(n+4)
            ridge=clip1(float(x@torch.linalg.solve(self.A,self.b)))
            temporal={h:(tf[str(h)]["entropy"]/6-1 if tf else mean) for h in H}
            # Blend only if prior paired residual evidence supports it. Historical and
            # prequential errors only; no test-reference oracle or current output.
            er=self.err;weight=0.
            if len(er["ridge"])>=8:
                d=[r-t for r,t in zip(er["ridge"][-16:],er["temporal"][-16:])]
                weight=min(.5,max(0.,avg(d)*2))
            prediction=clip1((1-weight)*ridge+weight*temporal[1])
            self_pred=sf["1"]["entropy"]/6 if sf else avg(self.selfhist)
            margin=max(.025,min(.15,.5*self_pred))
            for h in H:self.issued[tick+h-1,h]=temporal[h]
            return {"mean":mean,"family":family,"ridge":ridge,"temporal":temporal,"fusion":prediction,
                    "weight":weight,"self_error":self_pred,"self_baseline":self.prev_self,"margin":margin,
                    "persistence":self.hist[-1] if self.hist else mean}
        def settle(self,x,f,s,tick,y,p):
            for k,v in (("mean",p["mean"]),("family",p["family"]),("ridge",p["ridge"]),("temporal",p["temporal"][1]),("fusion",p["fusion"]),("persistence",p["persistence"])):
                self.err[k].append(abs(y-v))
            for h in H:
                if (tick,h) in self.issued:self.err["F"+str(h)].append(abs(y-self.issued.pop((tick,h))))
            e=abs(y-p["fusion"]);self.err["self"].append(abs(e-p["self_error"]))
            if p["self_baseline"] is not None:self.err["self_base"].append(abs(e-p["self_baseline"]))
            self.t.observe((y+1)*6);self.self_t.observe(e*6)
            self.prev_self=e;self.selfhist.append(e);self.hist.append(y);self.group[key(f,s)].append(y)
            self.A+=torch.outer(x,x);self.b+=x*y;self.update_count+=1
        def boundary(self):
            self.t.boundary();self.self_t.boundary();self.issued.clear()
        def state(self):
            return {"tachyon":vars(self.t),"self_tachyon":vars(self.self_t),"ridge_A":self.A.tolist(),"ridge_b":self.b.tolist(),"utility_history":self.hist,"family_history":dict(self.group),"error_history":dict(self.err),"self_history":self.selfhist,"updates":self.update_count}
    heads={l:Utility() for l in ("ru","uk")};clocks={"ru":0,"uk":0}
    def warm(lang,src,f,s,c,y):
        h=heads[lang];x=feature(src,f,s,c);i=clocks[lang];p=h.predict(x,f,s,i);h.settle(x,f,s,i,y,p);clocks[lang]+=1
    for r in historical:
        z=r["routes"]["101-aligned"];warm(r["target_lang"],r["source"],r["family"],z["predicted_sense"],z["probability"] if z["probability"] is not None else 1.,r["scores"]["marian_context_101"]["char_f1"]-r["scores"]["marian_direct"]["char_f1"])
    for h in heads.values():h.boundary()
    old_fam={r[0]:r[1] for r in PREVIOUS}
    for r in past:
        src=r["source"];f=old_fam[src];_,s,c=rewrite(src,f,frozen);warm(r["lang"],src,f,s,c,r["losses"]["direct"]-r["losses"]["context"])
    for h in heads.values():h.boundary()
    start={l:digest(h.state()) for l,h in heads.items()};initial_err={l:{k:len(v) for k,v in h.err.items()} for l,h in heads.items()}
    write(out/"contract.json",{"prior_run":48096726511,"qatar_parent_sha256":ph,"rejected_candidate_preserved":file_sha(rejected),"warmup_cases":80,"fresh":FRESH,"target":"paired context minus direct character ngram F1","arms":["direct","always_context","frozen_context","prior_candidate_context","mean_route","family_route","ridge_route","tachyon_route","fusion_route","guarded_route"],"gate":"guarded route >= direct +0.01 mean F1 and >= best non-Tachyon adaptive baseline; fusion MAE <= ridge MAE and mean MAE across languages; no protected sense regression or control changes; at least one intervention; no native promotion","limitations":"authored references; correlated source pairs; offline within-run feedback; original Tachyon used in new paired specialization, not a claim that earlier failed weights transferred; Beatmaker local experimental pulse, no system-wide integration"})
    ledger=Ledger(out/"nimb-qatar-tachyon-r11.jsonl",prior["ledger_final"])
    engines={}
    for lang,z in receipts.items():
        md=pathlib.Path(snapshot_download(repo_id=z["model"],revision=z["revision"],allow_patterns=list(z["files_sha256"]),max_workers=2))
        assert {p.name:file_sha(p) for p in md.iterdir() if p.is_file()}==z["files_sha256"]
        engines[lang]=(MarianTokenizer.from_pretrained(str(md),local_files_only=True),MarianMTModel.from_pretrained(str(md),local_files_only=True).eval())
    def trans(lang,src):
        tok,m=engines[lang]
        with torch.inference_mode():ids=m.generate(**tok(src,return_tensors="pt"),num_beams=3,max_new_tokens=96,do_sample=False)[0].tolist()
        return {"text":tok.decode(ids,skip_special_tokens=True),"tokens":ids,"eos":ids[-1]==tok.eos_token_id}
    def score(v,ref):return chrf(v["text"],ref) if v["eos"] else 0.
    brain=BrainWave();notes=[];rows=[];senses=[];groups=list(FRESH);random.Random(18281).shuffle(groups)
    for src,f,label,ru,uk in groups:
        ft,fs,fc=rewrite(src,f,frozen);pt,ps,pc=rewrite(src,f,prior_sense);at,ass,ac=rewrite(src,f,adaptive);x=feature(src,f,ass,ac)
        forecasts={};choices={}
        for l,h in heads.items():
            p=h.predict(x,f,ass,clocks[l]);forecasts[l]=p
            preds={"mean_route":p["mean"],"family_route":p["family"],"ridge_route":p["ridge"],"tachyon_route":p["temporal"][1],"fusion_route":p["fusion"]}
            c={k:bool(f and v>.025) for k,v in preds.items()}
            # ANARCHY: unknown or low confidence -> direct; require conservative margin.
            c["guarded_route"]=bool(f and ac>=.7 and p["fusion"]>p["margin"] and p["family"]>=0)
            choices[l]=c
        root=ledger.add("FORECAST_PRECOMMIT",{"source":src,"sense_prediction":ass,"confidence":ac,"rewrites":{"frozen":ft,"prior":pt,"adaptive":at},"forecast":forecasts,"choices":choices})
        group_scores=[];group_errors=[]
        for l,ref in (("ru",ru),("uk",uk)):
            cache={s:trans(l,s) for s in dict.fromkeys((src,ft,pt,at))}
            outputs={"direct":cache[src],"always_context":cache[at],"frozen_context":cache[ft],"prior_candidate_context":cache[pt]}
            outputs.update({k:cache[at if v else src] for k,v in choices[l].items()})
            scores={k:score(v,ref) for k,v in outputs.items()};y=scores["always_context"]-scores["direct"]
            h=heads[l];h.settle(x,f,ass,clocks[l],y,forecasts[l]);clocks[l]+=1
            rec={"source":src,"lang":l,"family":f,"reference":ref,"precommit":root,"forecast":forecasts[l],"choices":choices[l],"outputs":outputs,"scores":scores,"actual_utility":y}
            rows.append(rec);ledger.add("UTILITY_SETTLEMENT",rec)
            group_scores.append(scores["guarded_route"]);group_errors.append(abs(y-forecasts[l]["fusion"]))
        if f:
            senses.append({"source":src,"gold":label,"frozen":fs,"prior":ps,"adaptive":ass})
            xx,ff=pack(src,f);opt.zero_grad();z=F.cross_entropy(adaptive(xx,ff),torch.tensor([label]));z.backward();opt.step()
            ledger.add("QATAR_LEARNING",{"source":src,"label":label,"loss":float(z.detach())})
        # Original Beatmaker receives settled metrics; this local pulse does not
        # change global pulse or causally affect route choices in this experiment.
        quality=avg(group_scores);err=avg(group_errors)
        brain.state(entropy=min(12,err*6),loss=5*(1-quality),fit=quality,sync=1-min(1,err),activity=1.,attention=ac,drift=min(1,err))
        note=brain.note();brain.remember(note["semi"],quality)
        notes.append({"source":src,"metrics":{"quality":quality,"forecast_mae":err,"sense_confidence":ac},"note":note});ledger.add("BEATMAKER_NOTE",notes[-1])
        print("QATAR_SYMBIOSIS_GROUP "+json.dumps({"source":src,"choices":choices,"sense":{"actual":ass,"gold":label},"utility":[r["actual_utility"] for r in rows[-2:]],"scores":[r["scores"] for r in rows[-2:]],"note":note},ensure_ascii=True),flush=True)
    stats={k:{"n":len(rows),"mean_char_f1":avg([r["scores"][k] for r in rows]),"gain_vs_direct":avg([r["scores"][k]-r["scores"]["direct"] for r in rows])} for k in rows[0]["scores"]}
    risk={l:{k:{"mae":avg(v[initial_err[l].get(k,0):]),"n":len(v[initial_err[l].get(k,0):])} for k,v in h.err.items() if v[initial_err[l].get(k,0):]} for l,h in heads.items()}
    def retention(m):
        return sum(rewrite(r["text"],r["family"],m)[1]==r["sense"] for r in contract["test"] if r["family"])
    count=sum(r["choices"]["guarded_route"] for r in rows);base=max(stats[k]["mean_char_f1"] for k in ("mean_route","family_route","ridge_route"))
    checks={"route_gain":stats["guarded_route"]["gain_vs_direct"]>=.01,"beats_non_tachyon":stats["guarded_route"]["mean_char_f1"]>=base,
      "forecast_gain":all(v["fusion"]["mae"]<=min(v["ridge"]["mae"],v["mean"]["mae"]) for v in risk.values()),
      "nontrivial":count>0,"retention":retention(adaptive)>=retention(frozen),"controls":all(not any(r["choices"].values()) for r in rows if r["family"] is None),
      "parent_unchanged":file_sha(cp)==ph and file_sha(rejected)==prior["qatar_candidate_sha256"],
      "jla_isolated":route("jla","ru",{"ru","uk","en"})=="ROUTE_LINGUA_ANIMA_ONLY" and route("en","jla",{"ru","uk","en"})=="ROUTE_LINGUA_ANIMA_ONLY"}
    ck=out/"qatar-sense-candidate.pt";torch.save({"state":adaptive.state_dict(),"qatar_ids":indices,"families":families,"parent_sha256":ph},ck)
    write(out/"tachyon-paired-state.json",{l:h.state() for l,h in heads.items()});write(out/"exam.json",rows);write(out/"beatmaker-language-pulse.json",notes)
    result={"status":"SHADOW_PASS" if all(checks.values()) else "SHADOW_FAIL","checks":checks,"stats":stats,"risk":risk,"sense":{"n":len(senses),**{k:sum(s[k]==s["gold"] for s in senses) for k in ("frozen","prior","adaptive")},"retention_frozen":retention(frozen),"retention_adaptive":retention(adaptive),"retention_n":16},
      "interventions":{k:sum(r["choices"][k] for r in rows) for k in rows[0]["choices"]},"changed_tachyon_states":sum(start[l]!=digest(h.state()) for l,h in heads.items()),
      "qatar_candidate_sha256":file_sha(ck),"qatar_weights_changed":any(not torch.equal(v,frozen.state_dict()[k]) for k,v in adaptive.state_dict().items()),
      "beatmaker_notes":len(notes),"ledger_final":ledger.last,"ledger_events":ledger.n,
      "scope":"authored sequential feedback, character ngram proxy; no independent EGO or production admission; local Beatmaker only; paired TACHYON new heads, historical R1 evidence reused, previous rejected weights protected","paid_calls":0,"pc_used":False,"gs_delta":0}
    write(out/"result.json",result);print("QATAR_SYMBIOSIS_RESULT "+json.dumps(result,ensure_ascii=True),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("qatar","previous","tachyon-tools","out"):p.add_argument("--"+k,type=pathlib.Path,required=True)
    main(p.parse_args())
