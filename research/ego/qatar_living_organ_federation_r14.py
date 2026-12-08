"""R1.2 selective residual learning, original organ code pinned, fresh paired exam. Research only."""
import argparse,collections,copy,json,math,pathlib,random,re,sys
from qatar_language_interface_r1 import *
from qatar_contextual_generation_r12 import FAMILIES,chrf
from qatar_tachyon_predictive_r1 import FRESH as PREVIOUS,read
from qatar_tachyon_semantic_symbiosis_r11 import FRESH as PREVIOUS_R11
import importlib.util,os
from qatar_tachyon_organic_r12 import FRESH as PREVIOUS_R12
FRESH=[
("The archer polished the bow before the contest.","bow",0,"Лучник отполировал лук перед состязанием.","Лучник відполірував лук перед змаганням."),
("A bow of green ribbon adorned the parcel.","bow",1,"Бант из зелёной ленты украшал посылку.","Бант із зеленої стрічки прикрашав посилку."),
("The hunter lowered the bow without shooting.","bow",0,"Охотник опустил лук, не выстрелив.","Мисливець опустив лук, не вистріливши."),
("She attached a white bow to the package.","bow",1,"Она прикрепила белый бант к упаковке.","Вона прикріпила білий бант до пакунка."),
("The fisherman sat on the steep bank.","bank",0,"Рыбак сидел на крутом берегу.","Рибалка сидів на крутому березі."),
("The bank offered a mortgage to the couple.","bank",1,"Банк предложил паре ипотеку.","Банк запропонував парі іпотеку."),
("The flood damaged the bank of the stream.","bank",0,"Наводнение повредило берег ручья.","Повінь пошкодила берег струмка."),
("The bank closed the savings account.","bank",1,"Банк закрыл сберегательный счёт.","Банк закрив ощадний рахунок."),
("The child found the key beside the door.","key",0,"Ребёнок нашёл ключ рядом с дверью.","Дитина знайшла ключ біля дверей."),
("The pianist chose a different key for the song.","key",1,"Пианист выбрал другую тональность для песни.","Піаніст обрав іншу тональність для пісні."),
("The traveller filled a bottle at the spring.","spring",0,"Путешественник наполнил бутылку у родника.","Мандрівник наповнив пляшку біля джерела."),
("The birds built nests in late spring.","spring",1,"Птицы строили гнёзда поздней весной.","Птахи будували гнізда пізньою весною."),
("The librarian did not return the book.",None,None,"Библиотекарь не вернул книгу.","Бібліотекар не повернув книгу."),
("The librarian returned the book.",None,None,"Библиотекарь вернул книгу.","Бібліотекар повернув книгу."),
("The pilot thanked the mechanic.",None,None,"Пилот поблагодарил механика.","Пілот подякував механіку."),
("The mechanic thanked the pilot.",None,None,"Механик поблагодарил пилота.","Механік подякував пілоту.")]
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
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
    an=module("qatar_anarchy_exact",a.anarchy/"tools/anarchy_r1_shadow.py")
    ego=module("qatar_ego_exact",a.ego/"research/ego/critic.py")
    # FLOW imports its own tools package from the pinned checkout.
    sys.path.insert(0,str(a.flow.resolve()))
    from tools.flow_r27c_homeostasis import cold_start_cap
    an.self_test()
    sam=module("qatar_samurai_exact",a.demi/"tools/samurai_r52_selective_intelligence.py")
    demi=module("qatar_demi_exact",a.demi/"tools/plus_plus_recenter.py")
    mcp=module("qatar_mcp_policy_exact",a.mcp/"research/mcp_orchestrator/research_policy.py")
    sam_checks=sam.checks();demi_checks=demi.self_test()
    policy=mcp.get_policy();resources=mcp.resource_catalog()
    assert policy["paid_budget_usd"]==0 and policy["provider_dispatch"] is False and policy["no_owner_pc"]
    assert resources["live_external_providers"]==0
    federation=read(a.federation/"organ-contract.json")
    assert len(federation["slots"])==83 and federation["full_admission"] is False
    organ_calls=collections.Counter();sam_stats=collections.Counter()
    coordination=demi.State(context="QATAR_LIVING_FEDERATION")
    r12_parent=read(a.organic/"result.json")
    assert r12_parent["status"]=="SHADOW_FAIL" and r12_parent["ledger_final"]=="d356db659f903ecf60ec5729568c6c3439f8a44cf0114e0b7d1f70ea0de55e37"
    r12_cp=a.organic/"qatar-sense-candidate.pt"
    assert file_sha(r12_cp)==r12_parent["qatar_candidate_sha256"]
    r12_rows=read(a.organic/"exam.json");assert len(r12_rows)==64
    write(out/"federation-preflight.json",{"samurai_checks":sam_checks,"demi_checks":demi_checks,"mcp_policy":policy,"resource_catalog":resources,"catalog_slots":83,"prior_result":r12_parent["status"]})
    change=os.environ["GITHUB_SHA"]
    write(out/"ego-preflight.json",ego.review(change,{}))
    latest=read(a.symbiosis/"result.json")
    assert latest["status"]=="SHADOW_FAIL" and latest["ledger_final"]=="02804538fea934bd79c1cd8d10d88ae449aa04de97043dc3569b390ce57ef357"
    latest_cp=a.symbiosis/"qatar-sense-candidate.pt"
    assert file_sha(latest_cp)==latest["qatar_candidate_sha256"]=="f5fc6aeff5aa031a7427126bc28ff029d2ee83d1bdd663dea1f401d2ce8c2f62"
    latest_rows=read(a.symbiosis/"exam.json");assert len(latest_rows)==48
    last=prior_root="e0ab57861bf06656de41f4b08768052ba2b523f6b00a17f57d43ef86ce488003"
    chain=[json.loads(l) for l in (a.symbiosis/"nimb-qatar-tachyon-r11.jsonl").read_text().splitlines() if l]
    for i,rec in enumerate(chain):
        v=dict(rec);h=v.pop("sha256");assert v["seq"]==i and v["previous_sha256"]==last and digest(v)==h;last=h
    assert last==latest["ledger_final"] and len(chain)==116
    q=a.qatar;prev=a.previous
    prior=read(prev/"result.json");r12=read(q/"result.json")
    assert prior["status"]=="SHADOW_FAIL" and r12["status"]=="SHADOW_FAIL"
    cp=q/"101-aligned.pt";ph=file_sha(cp)
    assert ph=="b0c7e8aa03646790b51fd1581e70f87f8f88a99be447ba4806b7661e131c5979"
    rejected=prev/"qatar-adaptive-sense.pt";assert file_sha(rejected)==prior["qatar_candidate_sha256"]
    saved=torch.load(cp,weights_only=True);contract=read(q/"contract.json");receipts=read(q/"marian-receipts.json")
    historical=read(q/"exam.json");past=read(prev/"exam.json");assert len(historical)==40 and len(past)==40
    assert not {r[0] for r in FRESH}&({r["text"] for r in contract["train"]+contract["test"]}|{r[0] for r in PREVIOUS}|{r[0] for r in PREVIOUS_R11}|{r[0] for r in PREVIOUS_R12})
    atlas=load_atlas();indices=saved["qatar_ids"];families=saved["families"];lookup={v:i+1 for i,v in enumerate(indices)}
    gloss={f:[s[0] for s in ss] for f,ss in FAMILIES}
    class Sense(nn.Module):
        def __init__(self):
            super().__init__();self.emb=nn.Embedding(len(indices)+1,32,padding_idx=0);self.fam=nn.Embedding(len(families),8);self.head=nn.Sequential(nn.Linear(40,32),nn.GELU(),nn.Linear(32,2))
        def forward(self,x,f):
            m=x!=0;v=(self.emb(x)*m[:,:,None]).sum(1)/m.sum(1,keepdim=True).clamp_min(1);return self.head(torch.cat([v,self.fam(f)],-1))
    frozen=Sense();frozen.load_state_dict(saved["state"]);frozen.eval();adaptive=copy.deepcopy(frozen)
    prior_sense=Sense();prior_sense.load_state_dict(torch.load(latest_cp,weights_only=True)["state"]);prior_sense.eval()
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
            self.err=collections.defaultdict(list);self.issued={};self.prev_self=None;self.selfhist=[];self.update_count=0;self.residual=[];self.expert_loss=[0.,0.]
        def predict(self,x,f,s,tick):
            tf=self.t.issue();sf=self.self_t.issue()
            mean=avg(self.hist);base=avg(self.group[key(f,s)]) if self.group[key(f,s)] else mean
            n=len(self.group[key(f,s)]);family=(n*base+4*mean)/(n+4)
            ridge=clip1(float(x@torch.linalg.solve(self.A,self.b)))
            ww=[math.exp(-2*(v-min(self.expert_loss))) for v in self.expert_loss]
            stat=(ww[0]*family+ww[1]*ridge)/sum(ww)
            temporal={h:(tf[str(h)]["entropy"]/3-2 if tf else 0.) for h in H}
            persistence=self.residual[-1] if self.residual else 0.
            # Temporal and persistence residual corrections share the same baseline.
            raw=clip1(stat+.5*temporal[1]);persist=clip1(stat+.5*persistence)
            advantage=[a-b for a,b in zip(self.err["stat"][-24:],self.err["raw"][-24:])]
            weight=.5 if len(advantage)>=12 and avg(advantage)>.005 else 0.
            prediction=clip1(stat+weight*temporal[1])
            self_pred=sf["1"]["entropy"]/6 if sf else avg(self.selfhist)
            margin=max(.025,min(.15,.5*self_pred))
            for h in H:self.issued[tick+h-1,h]=temporal[h]
            return {"mean":mean,"family":family,"ridge":ridge,"stat":stat,"temporal":temporal,"raw":raw,"persist":persist,"fusion":prediction,
                    "weight":weight,"self_error":self_pred,"self_baseline":self.prev_self,"margin":margin}
        def settle(self,x,f,s,tick,y,p):
            for k in ("mean","family","ridge","stat","raw","persist","fusion"):self.err[k].append(abs(y-p[k]))
            self.expert_loss[0]+=abs(y-p["family"]);self.expert_loss[1]+=abs(y-p["ridge"])
            residual=y-p["stat"]
            for h in H:
                if (tick,h) in self.issued:self.err["F"+str(h)].append(abs(residual-self.issued.pop((tick,h))))
            e=abs(y-p["fusion"]);self.err["self"].append(abs(e-p["self_error"]))
            if p["self_baseline"] is not None:self.err["self_base"].append(abs(e-p["self_baseline"]))
            self.t.observe((residual+2)*3);self.self_t.observe(e*6)
            self.residual.append(residual);self.prev_self=e;self.selfhist.append(e);self.hist.append(y);self.group[key(f,s)].append(y)
            self.A+=torch.outer(x,x);self.b+=x*y;self.update_count+=1
        def boundary(self):
            self.t.boundary();self.self_t.boundary();self.issued.clear()
        def state(self):
            return {"tachyon":vars(self.t),"self_tachyon":vars(self.self_t),"ridge_A":self.A.tolist(),"ridge_b":self.b.tolist(),"utility_history":self.hist,"family_history":dict(self.group),"error_history":dict(self.err),"self_history":self.selfhist,"residual_history":self.residual,"expert_loss":self.expert_loss,"updates":self.update_count}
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
    old_fam={r[0]:r[1] for r in PREVIOUS_R11}
    for r in latest_rows:
        src=r["source"];f=old_fam[src];_,ss,c=rewrite(src,f,frozen);warm(r["lang"],src,f,ss,c,r["actual_utility"])
    for h in heads.values():h.boundary()
    old_fam={r[0]:r[1] for r in PREVIOUS_R12}
    for r in r12_rows:
        src=r["source"];f=old_fam[src];_,ss,c=rewrite(src,f,frozen);warm(r["lang"],src,f,ss,c,r["actual_utility"])
    for h in heads.values():h.boundary()
    start={l:digest(h.state()) for l,h in heads.items()};initial_err={l:{k:len(v) for k,v in h.err.items()} for l,h in heads.items()}
    write(out/"contract.json",{"prior_run":48098829157,"qatar_parent_sha256":ph,"rejected_candidate_preserved":file_sha(latest_cp),"warmup_cases":192,"fresh":FRESH,"target":"paired utility residual beyond family/ridge hedge","arms":["direct","always_context","frozen_context","prior_candidate_context","mean_route","family_route","ridge_route","stat_route","raw_residual_route","persistence_residual_route","fusion_route","stat_guarded","guarded_route"],"gate":"guarded improves >=.005 over matched stat_guarded and >=.01 direct; fusion MAE strictly improves on statistical hedge in aggregate without >.005 per-language regression; at least two decision differences; protected retention, JLA isolation","scope":"designer authored sequential feedback; character ngram proxy; no independent semantic exam or native promotion"})
    ledger=Ledger(out/"nimb-qatar-tachyon-r14.jsonl",r12_parent["ledger_final"])
    immune={l:an.Snapshot() for l in ("ru","uk")};immune_reports={l:None for l in immune}
    flow_history={l:[] for l in immune};spent={l:0 for l in immune};flow_blocks=collections.Counter()
    learning={"accepted":0,"rolled_back":0,"skipped":0}
    # Protected replay: only historical training prompts; retention test is
    # never used for gradient updates, only veto. Fixed historical exam retention.
    def protected(m):
        return {r["text"]:rewrite(r["text"],r["family"],m)[1]==r["sense"] for r in contract["test"] if r["family"]}
    protected_initial=protected(frozen)
    def guard(case,kind,allowed,protected_ok):
        p=(case,kind,"eligible");q=(case,kind,"protected");u=(case,kind,"unverified")
        facts=((p,bool(allowed),"synthetic"),(q,bool(protected_ok),"synthetic"),(u,True,"external"))
        queries=((p,q,u),)
        v,rt=sam.session(facts,queries,"adaptive")
        assert v==sam.session(facts,queries,"scan")[0] and v[2]=="UNKNOWN"
        negative,_=sam.session(facts+((p,not bool(allowed),"synthetic"),),queries,"adaptive")
        assert negative[0]=="UNKNOWN"
        ok=v[:2]==["TRUE","TRUE"]
        organ_calls["SAMURAI"]+=1;sam_stats[kind+"_calls"]+=1
        sam_stats[kind+"_permits"]+=int(ok);sam_stats["conflict_rejections"]+=1
        ledger.add("SAMURAI_PRECALL",{"case":case,"kind":kind,"facts":facts,"result":v,"negative":negative,"permit":ok})
        return ok
    def coordinate(flags):
        result=demi.apply_event(coordination,"system",flags)
        assert result["authority_delta"]==0 and not result["evidence_status_mutated"]
        organ_calls["DEMI_HEAD"]+=1;ledger.add("DEMI_HEAD_ROUTE",result)
        return result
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
            preds={"mean_route":p["mean"],"family_route":p["family"],"ridge_route":p["ridge"],"stat_route":p["stat"],"raw_residual_route":p["raw"],"persistence_residual_route":p["persist"],"fusion_route":p["fusion"]}
            c={k:bool(f and v>.025) for k,v in preds.items()}
            safe=not (immune_reports[l] and immune_reports[l]["critical"])
            common=bool(f and ac>=.7 and safe)
            # Matched guard uses identical threshold and immune state.
            stat_decision,_=cold_start_cap({"cost":1} if common and p["stat"]>p["margin"] else None,flow_history[l],spent[l],len(FRESH))
            c["stat_guarded"]=stat_decision is not None
            eligible=bool(common and p["fusion"]>p["margin"])
            decision,blocked=cold_start_cap({"cost":1} if eligible else None,flow_history[l],spent[l],len(FRESH))
            c["unguarded_samurai_control"]=decision is not None
            d=coordinate(["certainty_without_support"] if f and ac<.7 else [])
            c["guarded_route"]=guard(src+":"+l,"route",decision is not None,bool(f and ac>=.7 and safe)) and not d["recentered"]
            flow_blocks[l]+=int(blocked)
            spent[l]+=int(c["guarded_route"])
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
            # Real original ANARCHY evaluator; local receipt only. Use
            # measured chosen-route degradation, not an inferred organ illness.
            delta=scores["guarded_route"]-scores["direct"]
            state="IMPAIRED" if delta<-.05 else "FLOW" if delta!=0 else "HEALTHY"
            immune[l],immune_reports[l]=an.evaluate(immune[l],clocks[l],[an.Observation("QATAR_ROUTE",state,digest(rec),True)],dependencies={"QATAR_ROUTE":[]},free_budget=0)
            flow_history[l].append({"status":"OBSERVED","useful":max(0.,delta)})
            ledger.add("ANARCHY_OBSERVATION",{"lang":l,"report":immune_reports[l]})
        if f:
            senses.append({"source":src,"gold":label,"frozen":fs,"prior":ps,"adaptive":ass})
            # Selective plasticity: learn when wrong or uncertain; replay
            # training examples, rollback model AND optimizer on protected regression.
            wants=ass!=label or ac<.85
            if guard(src,"learning",wants,all(not v or protected(adaptive)[k] for k,v in protected_initial.items())):
                before=copy.deepcopy(adaptive.state_dict());optimizer_before=copy.deepcopy(opt.state_dict())
                xx,ff=pack(src,f);opt.zero_grad();z=F.cross_entropy(adaptive(xx,ff),torch.tensor([label]))
                for rr in [r for r in contract["train"] if r["family"]==f][:4]:
                    rx,rf=pack(rr["text"],f);z=z+.25*F.cross_entropy(adaptive(rx,rf),torch.tensor([rr["sense"]]))
                z.backward();opt.step()
                after=protected(adaptive)
                if any(v and not after[k] for k,v in protected_initial.items()):
                    adaptive.load_state_dict(before);opt.load_state_dict(optimizer_before);learning["rolled_back"]+=1
                else:learning["accepted"]+=1
                ledger.add("QATAR_SELECTIVE_LEARNING",{"source":src,"label":label,"loss":float(z.detach()),"counters":learning.copy()})
            else:learning["skipped"]+=1
        # Original Beatmaker receives settled metrics; this local pulse does not
        # change global pulse or causally affect route choices in this experiment.
        quality=avg(group_scores);err=avg(group_errors)
        brain.state(entropy=min(12,err*6),loss=5*(1-quality),fit=quality,sync=1-min(1,err),activity=1.,attention=ac,drift=min(1,err))
        note=brain.note();brain.remember(note["semi"],quality)
        notes.append({"source":src,"metrics":{"quality":quality,"forecast_mae":err,"sense_confidence":ac},"note":note});ledger.add("BEATMAKER_NOTE",notes[-1])
        print("QATAR_LIVING_GROUP "+json.dumps({"source":src,"choices":choices,"sense":{"actual":ass,"gold":label},"utility":[r["actual_utility"] for r in rows[-2:]],"scores":[r["scores"] for r in rows[-2:]],"note":note},ensure_ascii=True),flush=True)
    stats={k:{"n":len(rows),"mean_char_f1":avg([r["scores"][k] for r in rows]),"gain_vs_direct":avg([r["scores"][k]-r["scores"]["direct"] for r in rows])} for k in rows[0]["scores"]}
    risk={l:{k:{"mae":avg(v[initial_err[l].get(k,0):]),"n":len(v[initial_err[l].get(k,0):])} for k,v in h.err.items() if v[initial_err[l].get(k,0):]} for l,h in heads.items()}
    def retention(m):
        return sum(rewrite(r["text"],r["family"],m)[1]==r["sense"] for r in contract["test"] if r["family"])
    count=sum(r["choices"]["guarded_route"] for r in rows)
    differences=sum(r["choices"]["guarded_route"]!=r["choices"]["stat_guarded"] for r in rows)
    # Separate no-FLOW fusion vs statistical hedge isolates temporal contribution.
    temporal_differences=sum(r["choices"]["fusion_route"]!=r["choices"]["stat_route"] for r in rows)
    checks={"route_gain":stats["guarded_route"]["gain_vs_direct"]>=.01,
      "beats_matched_stat":stats["guarded_route"]["mean_char_f1"]>=stats["stat_guarded"]["mean_char_f1"]+.005,
      "isolated_temporal_gain":stats["fusion_route"]["mean_char_f1"]>=stats["stat_route"]["mean_char_f1"]+.005 and temporal_differences>=2,
      "forecast_gain":avg([v["fusion"]["mae"] for v in risk.values()])<avg([v["stat"]["mae"] for v in risk.values()])-.001 and all(v["fusion"]["mae"]<=v["stat"]["mae"]+.005 for v in risk.values()),
      "nontrivial":count>0 and differences>=2,"retention":all(not v or protected(adaptive)[k] for k,v in protected_initial.items()),
      "controls":all(not any(r["choices"].values()) for r in rows if r["family"] is None),
      "parent_unchanged":file_sha(cp)==ph and file_sha(rejected)==prior["qatar_candidate_sha256"] and file_sha(latest_cp)==latest["qatar_candidate_sha256"],
      "jla_isolated":route("jla","ru",{"ru","uk","en"})=="ROUTE_LINGUA_ANIMA_ONLY" and route("en","jla",{"ru","uk","en"})=="ROUTE_LINGUA_ANIMA_ONLY"}
    ck=out/"qatar-sense-candidate.pt";torch.save({"state":adaptive.state_dict(),"qatar_ids":indices,"families":families,"parent_sha256":ph},ck)
    write(out/"tachyon-paired-state.json",{l:h.state() for l,h in heads.items()});write(out/"exam.json",rows);write(out/"beatmaker-language-pulse.json",notes)
    live={"QATAR","TACHYON","SELF_TACHYON","BITMAKER","NIMB","FLOW","ANARCHY","EGO","SAMURAI","DEMI_HEAD","MCP_CORE"}
    slots=[]
    for row in federation["slots"]:
        k=row["organ"]
        status="EXECUTED_LOCAL_REFERENCE" if k in live else "HOLD_NOT_EXECUTED"
        if k=="LINGUA_ANIMA":status="ISOLATION_TEST_ONLY"
        if row["status"]=="METRIC_NOT_MEASURED":status="HOLD_METRIC_EXAM_REQUIRED"
        slots.append({"organ":k,"status":status,"prior_status":row["status"]})
    write(out/"living-organ-contract.json",{"slots":slots,"native_admission":False,"full_federation":False,"scope":"bounded local reference calls, not live native global organ federation"})
    result={"status":"SHADOW_PASS" if all(checks.values()) else "SHADOW_FAIL","checks":checks,"stats":stats,"risk":risk,"sense":{"n":len(senses),**{k:sum(s[k]==s["gold"] for s in senses) for k in ("frozen","prior","adaptive")},"retention_frozen":retention(frozen),"retention_adaptive":retention(adaptive),"retention_n":16},
      "interventions":{k:sum(r["choices"][k] for r in rows) for k in rows[0]["choices"]},"changed_tachyon_states":sum(start[l]!=digest(h.state()) for l,h in heads.items()),
      "qatar_candidate_sha256":file_sha(ck),"qatar_weights_changed":any(not torch.equal(v,frozen.state_dict()[k]) for k,v in adaptive.state_dict().items()),
      "living_federation":{"slots":83,"local_reference_slots":len(live),"full_federation":False,"samurai":dict(sam_stats),"demi_calls":organ_calls["DEMI_HEAD"],"samurai_reference_checks":sam_checks,"demi_reference_checks":len(demi_checks),"mcp_policy":"READ_ONLY","key_provider_dispatch":False},"learning":learning,"flow_blocks":dict(flow_blocks),"immune_reports":immune_reports,"temporal_route_differences":temporal_differences,"guarded_route_differences":differences,"beatmaker_notes":len(notes),"ledger_final":ledger.last,"ledger_events":ledger.n,
      "scope":"fresh authored sequential feedback and local symbolic guards; original SAMURAI, DEMI_HEAD, MCP read-only policy, ANARCHY, FLOW, EGO, Tachyon, Beatmaker, NIMB Ledger. All-organ live federation remains HOLD; no independent EGO, native speech or production admission","paid_calls":0,"pc_used":False,"gs_delta":0}
    write(out/"result.json",result);write(out/"ego-postflight.json",ego.review(change,{"SEMANTIC_UNDERSTANDING":{"verdict":"PASS" if result["status"]=="SHADOW_PASS" else "FAIL","receipt_sha256":file_sha(out/"result.json"),"change_sha":change}}));print("QATAR_LIVING_RESULT "+json.dumps(result,ensure_ascii=True),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("qatar","previous","symbiosis","organic","federation","tachyon-tools","anarchy","flow","ego","demi","mcp","out"):p.add_argument("--"+k,type=pathlib.Path,required=True)
    main(p.parse_args())
