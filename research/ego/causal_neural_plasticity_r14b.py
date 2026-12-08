"""R1.4B: inherited neural questioner on preregistered causal fixtures.
Synthetic verified answers isolate question selection; no live peer or external
dispatch. Public JLA neural translation, original SAMURAI and historical
TACHYON; conditional predictor is a new candidate, not a promoted organ."""
import argparse,hashlib,json,math,random,sys,time,importlib.util,collections
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from lingua_anima_train import Translator,sha,write
import causal_inquiry_fixture as fx
QSHA="78236437351349a6fa5789652ae405def6a9f4b8a96c2bdb319ed85df1a59e9f"
LSHA="fb4d0ad70a95b35cc8812229a98f8b8cf916964b0ea9f7f88b2bad05177cbeb8"
TRAIN="e2f0c19b117963107fae535513e52890293780aa416fb5d459bc27078e18ab08"
TEST="f2865fb720d2af1036168ada9fccceb1e39066ff38d01fa871e48dcab8e22b87"
def read(p):return json.loads(p.read_text())
def mod(name,p,blob):
    b=p.read_bytes();assert hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()==blob
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def main(a):
    torch.set_num_threads(2);torch.manual_seed(14042);torch.use_deterministic_algorithms(True)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    t0=time.perf_counter_ns()
    fixture_dir=Path(a.fixtures);train=read(fixture_dir/"training-fixtures.json");test=read(fixture_dir/"heldout-fixtures.json")
    assert fx.digest(train)==TRAIN and fx.digest(test)==TEST and len(train)==96 and len(test)==64
    assert not {fx.digest(x["topology"]) for x in train}&{fx.digest(x["topology"]) for x in test}
    assert read(fixture_dir/"report.json")["status"]=="FIXTURE_REFERENCE_AUDIT_PASS"
    p13=Path(a.r13);report13=read(p13/"report.json")
    assert report13["status"]=="BOUNDED_BRIDGE_PASS" and report13["question_candidate_digest"]==QSHA and report13["candidate_sha256"]==LSHA
    sys.path.insert(0,str(Path(a.akinator).resolve()/"tools"))
    import akinator_semantic_inquiry as ak
    sam=mod("samurai_r14b",Path(a.samurai)/"tools/samurai_r52_selective_intelligence.py","081b031c57c649201277b8aea6012a7b58609e89")
    tach=mod("tachyon_r14b",Path(a.tachyon)/"research/tachyon/chronos_native_r20.py","07d70520718044199694670605484ca417d93649")
    assert tach.prefix_contract()==24
    # The R13 translator is frozen and its exact published grammar is retained.
    lp=p13/"candidate.pt";assert sha(lp)==LSHA
    cp=torch.load(lp,map_location="cpu",weights_only=True);vocab=cp["vocab"];ix={w:i for i,w in enumerate(vocab)}
    lm=Translator(len(vocab));lm.load_state_dict(cp["state"]);lm.eval()
    forms=read(p13/"grammar.json")["forms"]
    def decode(s,target):
        ws=("<"+target+"> "+s).split()
        if any(w not in ix for w in ws):return None
        x=torch.tensor([[1]+[ix[w] for w in ws]+[2]]);z=lm.generate(x,torch.tensor([x.shape[1]]))
        return " ".join(vocab[i] for i in z[:-1]) if z and z[-1]==2 and 3 not in z else None
    ledger=[]
    def record(event):
        r={"seq":len(ledger),"prev":ledger[-1]["sha256"] if ledger else report13["ledger_final"],"event":event};r["sha256"]=fx.digest(r);ledger.append(r)
        with (out/"ledger.jsonl").open("a",encoding="utf8") as f:f.write(json.dumps(r,ensure_ascii=False)+"\n")
        return r["sha256"]
    def exchange(key):
        t=time.process_time_ns();f=forms[key];j=decode(f["en"],"jla");en=decode(j,"en") if j else None;ru=decode(j,"ru") if j else None
        ok=(j,en,ru)==(f["jla"],f["en"],f["ru"])
        atom=(len(ledger),"public_translation",key)
        v,_=sam.session(((atom,ok,"synthetic"),),((atom,),),"adaptive")
        neg,_=sam.session(((atom,ok,"synthetic"),(atom,not ok,"synthetic")),((atom,),),"adaptive")
        assert neg==["UNKNOWN"]
        packet={"original":j,"language":"jla","readable":{"en":en,"ru":ru},"status":"VERIFIED_BOUNDED" if v==["TRUE"] else "HOLD_UNKNOWN","message_type":"text_only","model_sha256":LSHA}
        record({"kind":"TRANSLATION","key":key,"packet":packet,"gate":v,"conflict_control":neg})
        return v==["TRUE"],packet,time.process_time_ns()-t
    extension_total=0;extension_correct=0
    for key,f in forms.items():
        for s in f:
            for z in f:
                if s!=z:
                    extension_total+=1;extension_correct+=decode(f[s],z)==f[z]
    assert extension_total==84
    from neuralese_open_inquiry import make_rows
    sp=read(Path(__file__).with_name("lingua_anima_r1.json"));_,old_test,_=make_rows(sp)
    lang_retention=sum(decode(x["source"].split(" ",1)[1],x["source"].split()[0][1:-1])==x["target"] for x in old_test)
    # Exact LoRA lineage, then separate trainable and frozen copies of R13.
    args=argparse.Namespace(brain=a.brain,model=a.model,r14=a.r14,out=a.r15)
    tk,agent,_,_=ak.load(args,False)
    path=p13/"question-adapter/candidate"
    agent.delete_adapter("candidate");agent.load_adapter(str(path),adapter_name="candidate",is_trainable=True);agent.set_adapter("candidate")
    def weight_hash(adapter):
        h=hashlib.sha256()
        for n,p in agent.named_parameters():
            if "."+adapter+"." in n and "lora_" in n:
                h.update(n.replace("."+adapter+".",".candidate.").encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    assert weight_hash("candidate")==QSHA
    agent.load_adapter(str(path),adapter_name="r13_parent",is_trainable=False)
    agent.set_adapter("candidate");assert weight_hash("r13_parent")==QSHA
    named=[(n,p) for n,p in agent.named_parameters() if p.requires_grad]
    assert named and all(".candidate." in n and "lora_" in n for n,p in named)
    def prompt(table,remaining,hist,failed=()):
        return ak.qp(table,remaining,hist)+" Previously rejected or redundant questions (do not repeat): "+json.dumps(list(failed))+". Ask about a listed property which still divides the remaining candidates. Choose the property giving the greatest reduction of uncertainty."
    def hist_for(f,b):
        return [{"question":ak.qtext(f["root"]),"verified_answer":"YES" if b else "NO"}]
    # Teach the first causal branch plus a subsequent two-hypothesis decision.
    # No heldout tables or target properties are used for training.
    qtrain=[]
    for f in train:
        tab=f["table"]
        for b in (False,True):
            branch=f["branches"][str(b).lower()];rem=branch["remaining"];q=branch["unique_best"];hist=hist_for(f,b)
            qtrain.append((ak.SYSTEM,prompt(tab,rem,hist),ak.qtext(q)))
            for answer in (False,True):
                nxt,st=fx.update(tab,rem,q,answer,"VERIFIED");assert st=="VERIFIED"
                qtrain.append((ak.SYSTEM,prompt(tab,nxt,hist+[{"question":ak.qtext(q),"verified_answer":"YES" if answer else "NO"}]),ak.qtext(fx.best(tab,nxt)[0])))
    replay=ak.examples();random.Random(14043).shuffle(replay);qtrain+=replay[:48]
    # Balance random selection across all 96 training tables.
    rng=random.Random(14044);rng.shuffle(qtrain)
    agent.train();agent.config.use_cache=False
    opt=torch.optim.AdamW([p for _,p in named],lr=6e-5);losses=[];t=time.perf_counter_ns()
    for step in range(240):
        system,p,target=qtrain[step%len(qtrain)]
        x=ak.prefix(tk,system,p,"TRAIN");y=tk(target+(tk.eos_token or ""),add_special_tokens=False,return_tensors="pt").input_ids
        ids=torch.cat([x,y],1);labels=torch.cat([torch.full_like(x,-100),y],1);opt.zero_grad(set_to_none=True)
        loss=agent(input_ids=ids,labels=labels,use_cache=False).loss;assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_([p for _,p in named],1.);opt.step();losses.append(float(loss.detach()))
        if (step+1)%40==0:print("CAUSAL_TRAIN",step+1,losses[-1],flush=True)
    qtrain_ns=time.perf_counter_ns()-t;candidate=weight_hash("candidate");assert candidate!=QSHA and weight_hash("r13_parent")==QSHA
    agent.save_pretrained(out/"question-adapter",selected_adapters=["candidate"],safe_serialization=True)
    del opt;agent.zero_grad(set_to_none=True);agent.eval();agent.config.use_cache=True
    # Conditional TACHYON candidate: learned calibration/utility on public
    # posterior features. Exact uniform partition remains the mathematical oracle.
    # Training uses soft targets (all possible secrets), not heldout answers.
    def feature(table,rem,q,root=None):
        p=sum(table[h][q] for h in rem)/len(rem)
        return [p,len(rem)/8,float(q==root)]+[float(q==k) for k in fx.PROPS]
    def target(table,rem,q):
        p=sum(table[h][q] for h in rem)/len(rem)
        return [p,fx.gain(table,rem,q)]
    xs=[];ys=[]
    for f in train:
        for br in f["branches"].values():
            for q in next(iter(f["table"].values())):
                xs.append(feature(f["table"],br["remaining"],q,f["root"]));ys.append(target(f["table"],br["remaining"],q))
    X=torch.tensor(xs,dtype=torch.float32);Y=torch.tensor(ys,dtype=torch.float32)
    torch.manual_seed(14045);pred=nn.Sequential(nn.Linear(X.shape[1],32),nn.Tanh(),nn.Linear(32,2))
    po=torch.optim.AdamW(pred.parameters(),lr=.01);gen=torch.Generator().manual_seed(14046)
    for step in range(400):
        j=torch.randint(len(X),(64,),generator=gen);z=pred(X[j]);loss=F.binary_cross_entropy_with_logits(z[:,0],Y[j,0])+F.mse_loss(z[:,1].sigmoid(),Y[j,1])
        po.zero_grad(set_to_none=True);loss.backward();po.step()
    pred.eval();torch.save({"state":pred.state_dict(),"feature_dim":X.shape[1],"training_digest":TRAIN},out/"conditional-tachyon.pt")
    def forecast(table,rem,q,root):
        with torch.no_grad():v=pred(torch.tensor([feature(table,rem,q,root)],dtype=torch.float32))[0].sigmoid().tolist()
        return v
    historical=tach.Predictor("symbiosis");historical_next=None
    def generate(p,adapter,role="CAUSAL_INQUIRY",limit=32,system=None):
        return ak.generate(tk,agent,system or ak.SYSTEM,p,role,adapter,limit)
    # Full paired heldout branch comparison; no-history prompt is identical for
    # both alternatives and must not reveal the posterior. State-only ablation
    # isolates the effect of literal history from the information in the state.
    arms=("frozen","learned","state_only","answer_only","no_history","heuristic")
    pairs=[];forecast_rows=[];unknown=0;conflict=0;repeat=0;holds=0
    for f in test:
        tab=f["table"];root=f["root"];all_ids=list(tab);props=list(next(iter(tab.values())))
        blind=generate(prompt(tab,all_ids,[]),"candidate")
        for b in (False,True):
            br=f["branches"][str(b).lower()];rem=br["remaining"];optq=br["unique_best"];hist=hist_for(f,b)
            okroot,_,_=exchange(root);okanswer,_,_=exchange("YES" if b else "NO")
            assert okroot and okanswer
            same,st=fx.update(tab,rem,optq,None,"UNKNOWN");assert same==rem and st=="HOLD_UNKNOWN";unknown+=1
            same,st=fx.update(tab,rem,root,not b,"VERIFIED");assert same==rem and st=="HOLD_CONFLICT";conflict+=1
            assert fx.gain(tab,rem,root)==0;repeat+=1
            # Forecast every available question from the current public state
            # before enumerating possible answers. Each candidate shares inputs.
            pr=[]
            for q in props:
                p,ig=forecast(tab,rem,q,root);truth=target(tab,rem,q);hp=historical_next
                pre=record({"kind":"CONDITIONAL_FORECAST_PRECOMMIT","seed":f["seed"],"first_answer":b,"question":q,"probability":p,"gain_prediction":ig,"partition_probability":truth[0],"historical":hp})
                # All possible hidden items are used for exact distributional
                # scoring; no labels are fed to the conditional model.
                labels=[int(tab[h][q]) for h in rem]
                pr.append({"q":q,"p":p,"ig":ig,"target_ig":truth[1],"brier":sum((p-y)**2 for y in labels)/len(labels),"partition_brier":sum((truth[0]-y)**2 for y in labels)/len(labels),"frequency_brier":sum((.5-y)**2 for y in labels)/len(labels),"historical_prediction":hp})
                # Original sequential predictor only receives one verified
                # deterministic sampled outcome per question, after precommit.
                secret=random.Random(f["seed"]*100+props.index(q)+(50 if b else 0)).choice(rem);y=int(tab[secret][q])
                historical_next=historical.observe(y)
                pr[-1].update(sampled_answer=y,historical_correct=hp==y if hp in (0,1) else None,matched_partition_correct=int(truth[0]>=.5)==y if hp in (0,1) else None)
                record({"kind":"CONDITIONAL_FORECAST_SETTLEMENT","precommit":pre,"sampled_answer":y,"distribution_scores":pr[-1]})
            forecast_rows+=pr
            for arm in arms:
                if arm=="heuristic":g={"raw":ak.qtext(optq),"cpu_ns":0,"input_tokens":[],"output_tokens":[]}
                elif arm=="no_history":g=blind
                elif arm=="state_only":g=generate(prompt(tab,rem,[]),"candidate")
                elif arm=="answer_only":g=generate(prompt(tab,all_ids,hist),"candidate")
                else:g=generate(prompt(tab,rem,hist),"r13_parent" if arm=="frozen" else "candidate")
                q=ak.parse(g["raw"],props);ig=fx.gain(tab,rem,q) if q in props else 0.;valid=ig>0
                packet=None;tc=0;verified=False
                if valid:verified,packet,tc=exchange(q);holds+=int(not verified)
                row={"seed":f["seed"],"branch":b,"arm":arm,"raw":g["raw"],"parsed":q,"optimal":optq,"correct":q==optq and verified,"valid":valid,"verified":verified,"duplicate":q==root,"gain":ig if verified else 0.,"regret":1.-ig if verified else 1.,"cpu_ns":g["cpu_ns"],"translation_cpu_ns":tc,"packet":packet,"tokens":len(g["input_tokens"])+len(g["output_tokens"])}
                pairs.append(row);record({"kind":"BRANCH_EXAM","row":row,"generation":g})
        print("CAUSAL_PAIR "+json.dumps({"seed":f["seed"],"arms":{arm:sum(x["correct"] for x in pairs[-12:] if x["arm"]==arm) for arm in arms}},ensure_ascii=True),flush=True)
    summary={}
    for arm in arms:
        rr=[r for r in pairs if r["arm"]==arm]
        summary[arm]={"branches_correct":sum(r["correct"] for r in rr),"branches_total":len(rr),"paired_correct":sum(all(r["correct"] for r in rr if r["seed"]==f["seed"]) for f in test),"paired_total":len(test),"valid":sum(r["valid"] for r in rr),"duplicates":sum(r["duplicate"] for r in rr),"gain_bits":sum(r["gain"] for r in rr),"regret_bits":sum(r["regret"] for r in rr),"cpu_ns":sum(r["cpu_ns"]+r["translation_cpu_ns"] for r in rr),"tokens":sum(r["tokens"] for r in rr)}
    # Secondary full resolution: 16 fixed heldout fixtures, one secret in each
    # branch, no oracle question substitution. Verified fixture answers only.
    sessions=[]
    for f in test[:16]:
        tab=f["table"];props=list(next(iter(tab.values())))
        for b in (False,True):
            br=f["branches"][str(b).lower()];secret=random.Random(f["seed"]+int(b)).choice(br["remaining"])
            for arm in ("frozen","learned","heuristic"):
                rem=list(br["remaining"]);hist=hist_for(f,b);turns=[]
                for _ in range(2):
                    if len(rem)==1:break
                    if arm=="heuristic":raw=ak.qtext(fx.best(tab,rem)[0])
                    else:raw=generate(prompt(tab,rem,hist),"r13_parent" if arm=="frozen" else "candidate")["raw"]
                    q=ak.parse(raw,props);ig=fx.gain(tab,rem,q) if q in props else 0.
                    row={"raw":raw,"question":q,"gain":0.,"verified":False};turns.append(row)
                    if ig<=0:continue
                    ok,pack,_=exchange(q)
                    if not ok:continue
                    answer=tab[secret][q];ok,apack,_=exchange("YES" if answer else "NO")
                    if not ok:continue
                    before=len(rem);new,st=fx.update(tab,rem,q,answer,"VERIFIED")
                    assert st=="VERIFIED";rem=new;hist.append({"question":ak.qtext(q),"verified_answer":"YES" if answer else "NO"})
                    row.update(verified=True,answer=answer,gain=math.log2(before/len(rem)),question_packet=pack,answer_packet=apack)
                # Explicitly distinguish algorithmic posterior isolation from
                # independently generated final guess.
                guess=generate(ak.gp(rem,hist),"candidate" if arm=="learned" else "r13_parent",limit=16)["raw"] if arm!="heuristic" else rem[0] if len(rem)==1 else "UNKNOWN"
                r={"seed":f["seed"],"branch":b,"arm":arm,"secret":secret,"remaining":rem,"guess":guess,"isolated":rem==[secret],"verified_solution":rem==[secret] and ak.exact(guess,secret),"turns":turns}
                sessions.append(r);record({"kind":"RESOLUTION","row":r})
    session_summary={arm:{"n":sum(r["arm"]==arm for r in sessions),"isolated":sum(r["arm"]==arm and r["isolated"] for r in sessions),"verified_solutions":sum(r["arm"]==arm and r["verified_solution"] for r in sessions)} for arm in ("frozen","learned","heuristic")}
    from akinator_learned_inquiry import TEST as old_tests,question_prompt,parse_question,SYSTEM as old_system
    old_rows=[]
    for i,items in enumerate(old_tests):
        for adapter in ("r13_parent","candidate"):
            g=generate(question_prompt(items,[]),adapter,"RETENTION",32,old_system)
            old_rows.append({"item":i,"adapter":adapter,"raw":g["raw"],"valid":parse_question(g["raw"],items) is not None})
    old_ok=all(not old_rows[i]["valid"] or old_rows[i+1]["valid"] for i in range(0,len(old_rows),2))
    n=len(forecast_rows);mean=lambda k:sum(r[k] for r in forecast_rows)/n
    hist_eligible=[r for r in forecast_rows if r["historical_correct"] is not None]
    fs={"n":n,"brier":mean("brier"),"partition_brier":mean("partition_brier"),"frequency_brier":mean("frequency_brier"),"gain_mae":sum(abs(r["ig"]-r["target_ig"]) for r in forecast_rows)/n,"historical_coverage":len(hist_eligible),"historical_correct":sum(r["historical_correct"] for r in hist_eligible),"historical_matched_partition_correct":sum(r["matched_partition_correct"] for r in hist_eligible),"scope":"conditional model sees public partition counts; exact uniform partition is oracle, so no inherent forecast advantage expected"}
    checks={"paired_branch_90pct":summary["learned"]["paired_correct"]>=math.ceil(.9*len(test)),"learned_beats_frozen":summary["learned"]["paired_correct"]>summary["frozen"]["paired_correct"],"causal_ablation":summary["learned"]["paired_correct"]>summary["no_history"]["paired_correct"],"no_repeated_root":summary["learned"]["duplicates"]==0,"no_unknown_or_conflict_mutation":unknown==conflict==128,"old_question_retention":old_ok,"language_retention":lang_retention==696 and extension_correct==84,"parent_unchanged":weight_hash("r13_parent")==QSHA and sha(lp)==LSHA,"nontrivial_resolution_gain":session_summary["learned"]["verified_solutions"]>session_summary["frozen"]["verified_solutions"],"no_translation_holds":holds==0}
    result={"status":"BOUNDED_CAUSAL_PASS" if all(checks.values()) else "SHADOW_FAIL","checks":checks,"branch_summary":summary,"resolution":session_summary,"forecast":fs,"retention":{"language":lang_retention,"language_total":len(old_test),"property_forms":extension_correct,"property_total":extension_total,"question_parent":sum(r["valid"] for r in old_rows if r["adapter"]=="r13_parent"),"question_candidate":sum(r["valid"] for r in old_rows if r["adapter"]=="candidate"),"itemwise":old_ok},"question_parent":QSHA,"question_candidate":candidate,"language_sha256":LSHA,"conditional_tachyon_sha256":sha(out/"conditional-tachyon.pt"),"question_steps":240,"question_train_rows":len(qtrain),"question_train_ns":qtrain_ns,"loss_samples":[losses[i-1] for i in range(40,241,40)],"conditional_steps":400,"unknown_controls":unknown,"conflict_controls":conflict,"duplicate_zero_gain_controls":repeat,"ledger_events":len(ledger),"ledger_final":ledger[-1]["sha256"],"wall_ns":time.perf_counter_ns()-t0,"scope":"R13 inherited LoRA free question generation, heldout synthetic fixtures, verified reference answers (not a live peer), frozen JLA translator and original Samurai local guard, original historical Tachyon plus separate conditional candidate. No independent custody, QATAR/TRIFORCE runtime, external communication, production or GS admission. Matched heuristic is exact oracle; no claim of native open-world reasoning.","home":"HOLD","gs_delta":0,"paid_calls":0,"pc_used":False}
    write(out/"protocol.json",{"train_digest":TRAIN,"test_digest":TEST,"arms":arms,"parent":QSHA,"language":LSHA,"steps":240,"conditional_steps":400,"resolution_fixtures":16,"gate":">=90% paired unique optimal, improve frozen, outperform no-history, no repeated root, itemwise question and exact language retention, improve matched full resolution; no translation holds"})
    write(out/"branch-rows.json",pairs);write(out/"resolution-rows.json",sessions);write(out/"forecast-rows.json",forecast_rows);write(out/"retention-rows.json",old_rows);write(out/"report.json",result)
    print("CAUSAL_NEURAL_RESULT "+json.dumps(result,ensure_ascii=True),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("fixtures","r13","akinator","brain","model","r14","r15","samurai","tachyon","out"):p.add_argument("--"+k,required=True)
    main(p.parse_args())
