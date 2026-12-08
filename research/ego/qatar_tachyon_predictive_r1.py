"""QATAR x original TACHYON: prospective within-run joint learning.
Historical Qatar R1.2 replay warms separate error heads, never changes musical weights.
Fresh labels/reference translations are designer-authored, revealed after prediction.
"""
import argparse,collections,copy,json,math,pathlib,random,re,sys
from qatar_language_interface_r1 import *
from qatar_contextual_generation_r12 import FAMILIES,chrf
# New groups: source, family, sense, Russian, Ukrainian.
FRESH=[
("The hunter carried a bow beside his arrows.","bow",0,"Охотник нёс лук рядом со стрелами.","Мисливець ніс лук поруч зі стрілами."),
("The archer drew the bow and released the arrow.","bow",0,"Лучник натянул лук и выпустил стрелу.","Лучник натягнув лук і випустив стрілу."),
("She decorated the package with a bow.","bow",1,"Она украсила упаковку бантом.","Вона прикрасила пакунок бантом."),
("He placed a ribbon bow on the present.","bow",1,"Он положил бант из ленты на подарок.","Він поклав бант зі стрічки на подарунок."),
("The boat stopped near the muddy bank.","bank",0,"Лодка остановилась у грязного берега.","Човен зупинився біля брудного берега."),
("The water rose above the river bank.","bank",0,"Вода поднялась выше берега реки.","Вода піднялася вище берега річки."),
("He deposited his savings in the bank.","bank",1,"Он положил свои сбережения в банк.","Він поклав свої заощадження в банк."),
("The bank lent money to the farmer.","bank",1,"Банк одолжил деньги фермеру.","Банк позичив гроші фермеру."),
("The door stayed locked without the key.","key",0,"Без ключа дверь оставалась запертой.","Без ключа двері залишалися замкненими."),
("The key turned slowly in the lock.","key",0,"Ключ медленно повернулся в замке.","Ключ повільно повернувся в замку."),
("The musician played the melody in a major key.","key",1,"Музыкант сыграл мелодию в мажорной тональности.","Музикант зіграв мелодію в мажорній тональності."),
("The singer changed the key of the music.","key",1,"Певец изменил тональность музыки.","Співак змінив тональність музики."),
("The villagers drank cold water from the spring.","spring",0,"Жители деревни пили холодную воду из родника.","Селяни пили холодну воду з джерела."),
("The spring supplied water to the village.","spring",0,"Родник снабжал деревню водой.","Джерело забезпечувало село водою."),
("The garden bloomed in spring after winter.","spring",1,"Сад расцвёл весной после зимы.","Сад розквітнув навесні після зими."),
("The snow melted when spring came.","spring",1,"Снег растаял, когда пришла весна.","Сніг розтанув, коли прийшла весна."),
("The teacher did not close the door.",None,None,"Учитель не закрыл дверь.","Учитель не зачинив двері."),
("The teacher closed the door.",None,None,"Учитель закрыл дверь.","Учитель зачинив двері."),
("The sailor helped the captain.",None,None,"Моряк помог капитану.","Моряк допоміг капітану."),
("The captain helped the sailor.",None,None,"Капитан помог моряку.","Капітан допоміг моряку.")]
def read(p):return json.loads(p.read_text(encoding="utf8"))
def main(a):
    sys.path.insert(0,str(a.tachyon_tools.resolve()))
    from swarm_tachyon_conductor_r38 import Tachyon,H
    from swarm_key_prime_evolution import digest
    from tachyon_self_triforce_r11 import Ledger
    import torch
    from torch import nn
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from transformers import MarianTokenizer,MarianMTModel
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    state=a.tachyon_parent/"state.json";expected="210500fddc7f4bec80b0a28be50249b54657433cbfa1189e8bae8f5cfc2b5488"
    assert file_sha(state)==expected
    old=read(a.tachyon_parent/"result.json");assert old["state_sha256"]==expected and old["status"]=="SHADOW_FAIL"
    q=a.qatar;contract=read(q/"contract.json");past=read(q/"source-predictions.json")
    receipts=read(q/"marian-receipts.json");atlas=load_atlas()
    historical=[json.loads(l) for l in (q/"translations-pre.jsonl").read_text().splitlines() if l]
    assert len(historical)==40
    assert not {r[0] for r in FRESH}&{r["text"] for r in contract["train"]+contract["test"]}
    cp=q/"101-aligned.pt";parenthash=file_sha(cp);saved=torch.load(cp,weights_only=True)
    indices=saved["qatar_ids"];families=saved["families"];lookup={v:i+1 for i,v in enumerate(indices)}
    gloss={f:[s[0] for s in ss] for f,ss in FAMILIES}
    class Sense(nn.Module):
        def __init__(self):
            super().__init__();self.emb=nn.Embedding(len(indices)+1,32,padding_idx=0);self.fam=nn.Embedding(len(families),8);self.head=nn.Sequential(nn.Linear(40,32),nn.GELU(),nn.Linear(32,2))
        def forward(self,x,f):
            m=x!=0;v=(self.emb(x)*m[:,:,None]).sum(1)/m.sum(1,keepdim=True).clamp_min(1);return self.head(torch.cat([v,self.fam(f)],-1))
    frozen=Sense();frozen.load_state_dict(saved["state"]);frozen.eval();adaptive=copy.deepcopy(frozen)
    opt=torch.optim.AdamW(adaptive.parameters(),lr=.001)
    def pack(text,fam):
        ids=[lookup.get(atlas.get(w,-1),0) for w in normalized(text) if w!=fam]
        return torch.tensor([ids]),torch.tensor([families.index(fam)])
    def reform(text,fam,m):
        if fam is None:return text,None,1.
        x,f=pack(text,fam)
        with torch.inference_mode():p=m(x,f).softmax(-1)[0];i=int(p.argmax())
        return re.sub(r"\b"+fam+r"\b",gloss[fam][i],text,count=1,flags=re.I),i,float(p[i])
    def loss(text,ref):return 1-chrf(text,ref)
    def feat(text,fam,conf):
        return [1.,conf,len(normalized(text))/20]+[float(fam==f) for f in families]
    class Risk:
        def __init__(self):
            self.t=Tachyon();self.self_t=Tachyon();self.w=[0.]*7;self.last=None;self.last_error=None;self.n=0;self.total=0.;self.pending={};self.self_pending={};self.errors=collections.defaultdict(list)
        def predict(self,x,tick):
            forecast=self.t.issue();sf=self.self_t.issue()
            base=self.last if self.last is not None else .5
            avg=self.total/self.n if self.n else .5
            fh={h:(forecast[str(h)]["entropy"]/12 if forecast else avg) for h in H}
            contextual=min(1,max(0,fh[1]+sum(a*b for a,b in zip(x,self.w))))
            for h in H:self.pending[tick+h-1,h]=fh[h]
            sp=sf["1"]["entropy"]/12 if sf else None
            self.self_pending[tick]=(sp,self.last_error)
            return {"horizons":fh,"contextual":contextual,"persistence":base,"mean":avg,"self_error_f1":sp}
        def settle(self,x,tick,y,p):
            for h in H:
                k=tick,h
                if k in self.pending:self.errors["F"+str(h)].append(abs(y-self.pending.pop(k)))
            e=abs(y-p["contextual"]);sp,b=self.self_pending.pop(tick)
            if sp is not None and b is not None:
                self.errors["self"].append(abs(e-sp));self.errors["self_base"].append(abs(e-b))
            for k,v in (("context",p["contextual"]),("mean",p["mean"]),("persistence",p["persistence"])):self.errors[k].append(abs(y-v))
            err=y-p["contextual"];self.w=[max(-1,min(1,w+.08*err*v)) for w,v in zip(self.w,x)]
            self.t.observe(y*12);self.self_t.observe(e*12);self.last=y;self.last_error=e;self.n+=1;self.total+=y
        def boundary(self):
            self.t.boundary();self.self_t.boundary();self.pending.clear();self.self_pending.clear();self.errors.clear()
        def snapshot(self):
            return {"original_tachyon":vars(self.t),"self_tachyon":vars(self.self_t),"context_weights":self.w,"n":self.n,"total":self.total,"last":self.last,"last_error":self.last_error}
    heads={(l,k):Risk() for l in ("ru","uk") for k in ("direct","context")}
    refs={r["text"]:r for r in contract["test"]}
    clocks={"ru":0,"uk":0}
    for row in historical:
        lang=row["target_lang"];src=row["source"];fam=row["family"];conf=row["routes"]["101-aligned"]["probability"] if fam else 1.
        x=feat(src,fam,conf);i=clocks[lang]
        for k,c in (("direct","marian_direct"),("context","marian_context_101")):
            r=heads[lang,k];p=r.predict(x,i);r.settle(x,i,loss(row["candidates"][c]["text"],refs[src][lang]),p)
        clocks[lang]+=1
    for r in heads.values():r.boundary()
    initial={str(k):digest(v.snapshot()) for k,v in heads.items()}
    write(out/"contract.json",{"qatar_parent_run":48094792517,"qatar_checkpoint_sha256":parenthash,"tachyon_parent_state_sha256":expected,"historical_warmup":40,"fresh_groups":FRESH,"gate":"adaptive selected route mean character F1 >= direct+0.01; context-aware risk MAE <= historical-mean baseline; no control changes; report frozen vs online sense retention separately","scope":"English -> Russian/Ukrainian; prequential designer-provided feedback, not independently timed or native language intelligence","risk_target":"1 minus authored reference character ngram F1, not semantic truth","forecasts":"F1 current request, F2/F3 subsequent requests within target language; no future input features"})
    ledger=Ledger(out/"nimb-qatar-tachyon.jsonl",old["ledger_final"])
    # Load both independently pinned Marian models and verify exact file hashes.
    engines={}
    for lang in ("ru","uk"):
        z=receipts[lang];md=pathlib.Path(snapshot_download(repo_id=z["model"],revision=z["revision"],allow_patterns=list(z["files_sha256"]),max_workers=2))
        assert {p.name:file_sha(p) for p in md.iterdir() if p.is_file()}==z["files_sha256"]
        engines[lang]=(MarianTokenizer.from_pretrained(str(md),local_files_only=True),MarianMTModel.from_pretrained(str(md),local_files_only=True).eval())
    def trans(lang,text):
        tok,m=engines[lang]
        with torch.inference_mode():ids=m.generate(**tok(text,return_tensors="pt"),num_beams=3,max_new_tokens=96,do_sample=False)[0].tolist()
        return {"text":tok.decode(ids,skip_special_tokens=True),"tokens":ids,"eos":ids[-1]==tok.eos_token_id}
    groups=list(FRESH);random.Random(2812).shuffle(groups);rows=[];sense=[];ticks={"ru":0,"uk":0}
    for src,fam,label,ru,uk in groups:
        ft,fs,fc=reform(src,fam,frozen);at,asense,ac=reform(src,fam,adaptive);x=feat(src,fam,ac)
        forecasts={}
        # Both target languages precommitted before generating either output or revealing label.
        for lang in ("ru","uk"):
            i=ticks[lang];p={k:heads[lang,k].predict(x,i) for k in ("direct","context")}
            choice="context" if fam and p["context"]["contextual"]+.03<p["direct"]["contextual"] else "direct"
            tchoice="context" if fam and p["context"]["horizons"][1]+.03<p["direct"]["horizons"][1] else "direct"
            forecasts[lang]={"risk":p,"choice":choice,"tachyon_only_choice":tchoice}
        pre=ledger.add("FORECAST_PRECOMMIT",{"source":src,"family":fam,"frozen_rewrite":ft,"adaptive_rewrite":at,"sense_prediction":asense,"sense_confidence":ac,"forecasts":forecasts})
        for lang,ref in (("ru",ru),("uk",uk)):
            direct=trans(lang,src);fout=direct if ft==src else trans(lang,ft);ao=direct if at==src else fout if at==ft else trans(lang,at)
            vals={"direct":direct,"frozen_context":fout,"context":ao}
            f=forecasts[lang];vals["adaptive_route"]=vals[f["choice"]];vals["tachyon_only_route"]=vals[f["tachyon_only_choice"]]
            losses={k:loss(v["text"],ref) if v["eos"] else 1. for k,v in vals.items()}
            for k in ("direct","context"):heads[lang,k].settle(x,ticks[lang],losses[k],f["risk"][k])
            ticks[lang]+=1
            rec={"source":src,"lang":lang,"precommit":pre,"reference":ref,"outputs":vals,"losses":losses,"choice":f["choice"],"tachyon_only_choice":f["tachyon_only_choice"]}
            rows.append(rec);ledger.add("TRANSLATION_SETTLEMENT",rec)
        if fam:
            sense.append({"source":src,"frozen":fs,"adaptive":asense,"gold":label})
            xx,ff=pack(src,fam);opt.zero_grad();l=F.cross_entropy(adaptive(xx,ff),torch.tensor([label]));l.backward();opt.step()
            ledger.add("QATAR_LEARNING",{"precommit":pre,"sense_label":label,"loss":float(l.detach())})
        print("QATAR_TACHYON_GROUP "+json.dumps({"source":src,"choice":{k:v["choice"] for k,v in forecasts.items()},"sense":{"frozen":fs,"adaptive":asense,"label":label}},ensure_ascii=True),flush=True)
    stats={k:{"mean_char_f1":1-sum(r["losses"][k] for r in rows)/len(rows),"n":len(rows)} for k in rows[0]["losses"]}
    risk={}
    for k,r in heads.items():
        risk[str(k)]={name:{"mae":sum(v)/len(v) if v else None,"n":len(v)} for name,v in r.errors.items()}
    def retention(m):
        return sum(reform(r["text"],r["family"],m)[1]==r["sense"] for r in contract["test"] if r["family"])
    ck=out/"qatar-adaptive-sense.pt";torch.save({"state":adaptive.state_dict(),"qatar_ids":indices,"families":families,"parent_sha256":parenthash},ck)
    write(out/"tachyon-error-state.json",{str(k):r.snapshot() for k,r in heads.items()})
    write(out/"exam.json",rows)
    checks={"route_gain":stats["adaptive_route"]["mean_char_f1"]>=stats["direct"]["mean_char_f1"]+.01,
      "risk_gain":all(v["context"]["mae"]<=v["mean"]["mae"] for v in risk.values()),
      "retention":retention(adaptive)>=retention(frozen),
      "controls_unchanged":all(r["outputs"]["adaptive_route"]==r["outputs"]["direct"] for r in rows if any(r["source"]==x[0] and x[1] is None for x in FRESH)),
      "parents_unchanged":file_sha(state)==expected and file_sha(cp)==parenthash,
      "jla_isolated":route("jla","ru",{"ru","uk","en"})=="ROUTE_LINGUA_ANIMA_ONLY" and route("en","jla",{"ru","uk","en"})=="ROUTE_LINGUA_ANIMA_ONLY"}
    result={"status":"SHADOW_PASS" if all(checks.values()) else "SHADOW_FAIL","checks":checks,"stats":stats,"risk":risk,
      "sense":{"frozen":sum(r["frozen"]==r["gold"] for r in sense),"adaptive":sum(r["adaptive"]==r["gold"] for r in sense),"n":len(sense),"retention_frozen":retention(frozen),"retention_adaptive":retention(adaptive),"retention_n":16},
      "route_selections":sum(r["choice"]=="context" for r in rows),"tachyon_route_selections":sum(r["tachyon_only_choice"]=="context" for r in rows),
      "changed_tachyon_states":sum(initial[str(k)]!=digest(r.snapshot()) for k,r in heads.items()),"qatar_candidate_sha256":file_sha(ck),"qatar_weights_changed":any(not torch.equal(v,frozen.state_dict()[k]) for k,v in adaptive.state_dict().items()),
      "ledger_final":ledger.last,"ledger_events":ledger.n,"scope":"prospective within-run authored feedback; original Tachyon F1/F2/F3 separate language heads, not transferred musical weights; character F1 proxy; no independent evaluator or native speech admission","paid_calls":0,"pc_used":False,"gs_delta":0}
    write(out/"result.json",result);print("QATAR_TACHYON_RESULT "+json.dumps(result,ensure_ascii=True),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("qatar","tachyon-parent","tachyon-tools","out"):p.add_argument("--"+k,type=pathlib.Path,required=True)
    main(p.parse_args())
