"""Open inquiry bridge, real neural translations and separate Akinator peer.
Known public property vocabulary only; no opaque messages or external dispatch."""
import argparse,hashlib,json,math,os,random,subprocess,sys,time
from pathlib import Path
import torch
import torch.nn.functional as F
from lingua_anima_train import Translator,sha,write
from neuralese_open_inquiry import make_rows
PARENT="b0fe78b3ed85bbe917426fdcb2e832d8e469897494a3b274435d28253ed4161a"
AK="edc5139b4cf753c69b37f57aa8efca1b0ac6a9127aa23b8551dc45a050cf2fa3"
PROPS=[
("is aquatic","aquatica","водный"),("is nocturnal","noctera","ночной"),
("conducts heat","termavi","проводит тепло"),("is flexible","flexera","гибкий"),
("is periodic","perioda","периодический"),("is noisy","sonora","шумный"),
("is encrypted","crypta","зашифрованный"),("is compressed","compressa","сжатый"),
("has a roof","tektora","имеет крышу"),("has a door","portara","имеет дверь"),
("has strings","cordara","имеет струны"),("needs air","aeravi","нуждается в воздухе")]
# New public property terms are explicit definitions, never opaque embeddings.
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def main(a):
    torch.set_num_threads(2);torch.manual_seed(1701);torch.use_deterministic_algorithms(True)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(Path(a.akinator).resolve()/"tools"))
    import akinator_semantic_inquiry as ak
    import importlib.util
    sam_path=Path(a.samurai)/"tools/samurai_r52_selective_intelligence.py"
    bb=sam_path.read_bytes();assert hashlib.sha1(b"blob "+str(len(bb)).encode()+b"\0"+bb).hexdigest()=="081b031c57c649201277b8aea6012a7b58609e89"
    spec=importlib.util.spec_from_file_location("samurai_original",sam_path);sam=importlib.util.module_from_spec(spec);spec.loader.exec_module(sam)
    tach_path=Path(a.tachyon)/"research/tachyon/chronos_native_r20.py"
    tb=tach_path.read_bytes()
    assert hashlib.sha1(b"blob "+str(len(tb)).encode()+b"\0"+tb).hexdigest()=="07d70520718044199694670605484ca417d93649"
    ts=importlib.util.spec_from_file_location("historical_tachyon",tach_path);tach=importlib.util.module_from_spec(ts);ts.loader.exec_module(tach)
    assert tach.prefix_contract()==24
    parent=Path(a.neuralese)/"candidate.pt";assert sha(parent)==PARENT
    old=torch.load(parent,weights_only=True,map_location="cpu")
    sp=json.loads(Path(__file__).with_name("lingua_anima_r1.json").read_text())
    train,test,_=make_rows(sp)
    forms={p:{"en":ak.qtext(p),"jla":"ka itema "+j,"ru":"Предмет "+r+" ?"} for p,j,r in PROPS}
    forms.update({"YES":{"en":"YES","jla":"sena","ru":"ДА"},"NO":{"en":"NO","jla":"nora","ru":"НЕТ"}})
    # Distinct punctuation and upper case are part of this narrow documented lexicon.
    extension=[{"source":"<"+t+"> "+f[s],"target":f[t]} for f in forms.values() for s in f for t in f if s!=t]
    vocab=old["vocab"]+sorted({w for r in extension for k in ("source","target") for w in r[k].split()}-set(old["vocab"]))
    ix={w:i for i,w in enumerate(vocab)}
    m=Translator(len(vocab));sd=m.state_dict()
    for k,v in old["state"].items():
        if sd[k].shape==v.shape:sd[k].copy_(v)
        elif k in ("emb.weight","out.weight","out.bias"):sd[k][:len(old["vocab"])].copy_(v)
        else:raise ValueError("expansion")
    m.load_state_dict(sd)
    def pack(rows):
        xs=[[1]+[ix[w] for w in r["source"].split()]+[2] for r in rows];ys=[[ix[w] for w in r["target"].split()]+[2] for r in rows]
        l=torch.tensor([len(x) for x in xs]);w=max(map(len,xs));n=max(map(len,ys))
        return torch.tensor([x+[0]*(w-len(x)) for x in xs]),l,torch.tensor([[1]+y[:-1]+[0]*(n-len(y)) for y in ys]),torch.tensor([y+[-100]*(n-len(y)) for y in ys])
    def decode(source,target):
        ws=("<"+target+"> "+source).split()
        if any(w not in ix for w in ws):return None
        x=torch.tensor([[1]+[ix[w] for w in ws]+[2]]);m.eval();z=m.generate(x,torch.tensor([x.shape[1]]))
        return " ".join(vocab[i] for i in z[:-1]) if z and z[-1]==2 and 3 not in z else None
    def acc(rows):
        return sum(decode(r["source"].split(" ",1)[1],r["source"].split()[0][1:-1])==r["target"] for r in rows)
    write(out/"grammar.json",{"base":"jla-open-inquiry-1.1","version":"jla-property-inquiry-1.2","forms":forms,"public":True,"note":"known vocabulary; canonical English normalization explicit; only text; no action authority"})
    rng=random.Random(1701);opt=torch.optim.AdamW(m.parameters(),lr=.001);start=time.perf_counter_ns()
    for step in range(240):
        m.train();x,l,d,y=pack(rng.sample(train,24)+rng.sample(extension,16));opt.zero_grad();z=m(x,l,d);loss=F.cross_entropy(z.flatten(0,1),y.flatten())
        assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if (step+1)%60==0:print("SEMANTIC_TRAIN",step+1,float(loss.detach()),flush=True)
    train_ns=time.perf_counter_ns()-start;del opt
    ck=out/"candidate.pt";torch.save({"state":m.state_dict(),"vocab":vocab,"parent_sha256":PARENT},ck)
    retained=acc(test);known=acc(extension)
    write(out/"translation-preflight.json",{"retention":retained,"retention_total":len(test),"known_forms":known,"known_total":len(extension),"candidate_sha256":sha(ck),"train_ns":train_ns})
    # No claim of unseen language: the property forms were included in training.
    r15=Path(a.r15);rp=json.loads((r15/"report.json").read_text());assert rp["candidate"]==AK and rp["candidate_gate"] is True
    args=argparse.Namespace(brain=a.brain,model=a.model,r14=a.r14,out=a.r15)
    tk,agent,_,_=ak.load(args,False);agent.delete_adapter("candidate");agent.load_adapter(str(r15/"adapter/candidate"),adapter_name="candidate",is_trainable=True);agent.set_adapter("candidate")
    h=hashlib.sha256()
    for n,p in agent.named_parameters():
        if ".candidate." in n and "lora_" in n:h.update(n.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    assert h.hexdigest()==AK
    # Separate candidate questioner; peer remains original R15. The table and
    # failed-question history are public, the secret is never supplied to questioner.
    agent.load_adapter(str(r15/"adapter/candidate"),adapter_name="r15_parent",is_trainable=False)
    agent.set_adapter("candidate");agent.train();agent.config.use_cache=False
    named=[(n,p) for n,p in agent.named_parameters() if p.requires_grad]
    assert named and all(".candidate." in n and "lora_" in n for n,p in named)
    def question_sha():
        z=hashlib.sha256()
        for n,p in named:z.update(n.encode());z.update(p.detach().cpu().contiguous().numpy().tobytes())
        return z.hexdigest()
    assert question_sha()==AK
    def focused(table,remaining,hist,failed):
        return ak.qp(table,remaining,hist)+" Previously rejected or redundant questions (do not repeat): "+json.dumps(failed)+". Ask about a listed property which still divides the remaining candidates."
    # Test uses pairs at offsets 5, training at offsets 1/2: no test property pair.
    previous_rows=json.loads((Path(a.neuralese)/"rows.json").read_text())
    failures=sorted({t["q"] for row in previous_rows if row["arm"]=="jla" for t in row["turns"] if not t["valid"]})
    assert failures
    qtrain=[]
    for i in range(12):
        for offset in (1,2):
            g=("train",[f"learn{i}x{j}" for j in range(4)],[PROPS[i][0],PROPS[(i+offset)%12][0]])
            table=ak.facts(g,1800+i*2+offset)
            for secret in table:
                remaining=list(table);hist=[];failed=[failures[(i+offset)%len(failures)]]
                for attr in g[2]:
                    q=ak.qtext(attr);qtrain.append((ak.SYSTEM,focused(table,remaining,hist,failed),q))
                    y=table[secret][attr];hist.append({"question":q,"verified_answer":"YES" if y else "NO"})
                    remaining=[n for n in remaining if table[n][attr]==y];failed.append(q)
    # Rehearse previous skills, not the R15 holdout.
    replay=ak.examples();random.Random(1801).shuffle(replay);qtrain+=replay[:32]
    random.Random(1802).shuffle(qtrain)
    opt=torch.optim.AdamW([p for _,p in named],lr=8e-5);qloss=[];qt=time.perf_counter_ns()
    for step in range(128):
        system,prompt,target=qtrain[step%len(qtrain)]
        x=ak.prefix(tk,system,prompt,"TRAIN");y=tk(target+(tk.eos_token or ""),add_special_tokens=False,return_tensors="pt").input_ids
        ids=torch.cat([x,y],1);labels=torch.cat([torch.full_like(x,-100),y],1);opt.zero_grad(set_to_none=True)
        loss=agent(input_ids=ids,labels=labels,use_cache=False).loss;assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_([p for _,p in named],1.);opt.step();qloss.append(float(loss.detach()))
        if (step+1)%32==0:print("QUESTION_TRAIN",step+1,qloss[-1],flush=True)
    qtrain_ns=time.perf_counter_ns()-qt;candidate_ak=question_sha();assert candidate_ak!=AK
    agent.save_pretrained(out/"question-adapter",selected_adapters=["candidate"],safe_serialization=True)
    del opt;agent.zero_grad(set_to_none=True);agent.eval();agent.config.use_cache=True
    peer=subprocess.Popen([sys.executable,str(Path(a.akinator).resolve()/"tools/akinator_semantic_inquiry.py"),"--worker","--brain",a.brain,"--model",a.model,"--r14",a.r14,"--out",a.r15],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
    ledger=[];rows=[]
    def record(event):
        r={"seq":len(ledger),"prev":ledger[-1]["sha256"] if ledger else None,"event":event};r["sha256"]=digest(r);ledger.append(r)
        with (out/"ledger.jsonl").open("a") as f:f.write(json.dumps(r,ensure_ascii=False)+"\n")
        return r["sha256"]
    def exchange(text,key,kind):
        # Source-side semantic key comes from the public parser, not from the hidden item.
        # The receiving peer sees only neural decoded English, not the source truth.
        t=time.process_time_ns();f=forms[key]
        j=decode(text,"jla");en=decode(j,"en") if j else None;ru=decode(j,"ru") if j else None
        correct=(j,en,ru)==(f["jla"],f["en"],f["ru"])
        atom=(len(ledger),"translation",kind)
        gate,_=sam.session(((atom,correct,"synthetic"),),((atom,),),"adaptive")
        neg,_=sam.session(((atom,correct,"synthetic"),(atom,not correct,"synthetic")),((atom,),),"adaptive")
        assert neg==["UNKNOWN"]
        packet={"protocol":"janus.lingua_anima.property_inquiry.v1.2","original":j,"language":"jla","readable":{"ru":ru,"en":en},"status":"VERIFIED_BOUNDED" if gate==["TRUE"] else "HOLD_UNKNOWN","message_type":"text_only","model_sha256":sha(ck)}
        record({"kind":"TRANSLATION","packet":packet,"source":text,"gate":gate,"negative":neg})
        return en if gate==["TRUE"] else None,packet,time.process_time_ns()-t
    # Fresh pairings and identifiers; property vocabulary itself is known.
    groups=[("fresh-"+str(i),[f"test{i}p{j}" for j in range(4)],[PROPS[i][0],PROPS[(i+5)%12][0]]) for i in range(6)]
    write(out/"protocol.json",{"groups":groups,"arms":["frozen_jla","learned_jla","heuristic_jla"],"responder":AK,"question_candidate":candidate_ak,"language_checkpoint":sha(ck),"question_limit":2,"scope":"new combinations of known property vocabulary; three matched arms, no independent exam"})
    predictors={arm:tach.Predictor("symbiosis") for arm in ("frozen_jla","learned_jla","heuristic_jla")};next_predictions={arm:None for arm in predictors}
    try:
        ready=json.loads(peer.stdout.readline());assert ready["pid"]!=os.getpid();record({"kind":"PEER_READY","data":ready})
        for i,g in enumerate(groups):
            table=ak.facts(g,1850+i);secret=random.Random(1860+i).choice(list(table));attrs=g[2]
            for arm in ("frozen_jla","learned_jla","heuristic_jla"):
                remaining=list(table);hist=[];failed=[];turns=[];cpu=0;tokens=0;wire=0;translation_cpu=0;start=time.perf_counter_ns()
                def gen(prompt,role,limit=32):
                    nonlocal cpu,tokens
                    r=ak.generate(tk,agent,ak.SYSTEM,prompt,role,"candidate" if arm=="learned_jla" else "r15_parent",limit);cpu+=r["cpu_ns"];tokens+=len(r["input_tokens"])+len(r["output_tokens"]);record({"kind":"GEN","arm":arm,"generation":r});return r["raw"]
                for turn in range(2):
                    if len(remaining)==1:break
                    if arm=="heuristic_jla":
                        choice=next((x for x in attrs if ak.informative(table,remaining,x)),None);q=ak.qtext(choice) if choice else ""
                    else:q=gen(focused(table,remaining,hist,failed),ak.IDS[0])
                    attr=ak.parse(q,attrs)
                    trow={"q":q,"valid":attr is not None and ak.informative(table,remaining,attr),"gain":0.}
                    turns.append(trow)
                    if not trow["valid"]:failed.append(q);continue
                    f=gen(ak.fp(table,remaining,q),ak.IDS[0],8).strip().upper()
                    prob=len(ak.subset(table,remaining,attr))/len(remaining)
                    tp=next_predictions[arm];pre=record({"kind":"FORECAST_PRECOMMIT","arm":arm,"case":i,"q":q,"forecast":f,"uniform":prob,"historical_tachyon":tp})
                    sent=q if arm=="raw_en" else ak.qtext(attr)
                    if arm.endswith("_jla"):
                        sent,packet,tc=exchange(sent,attr,"question");translation_cpu+=tc;wire+=len(json.dumps(packet,ensure_ascii=False).encode());trow["question_packet"]=packet
                        if sent is None:trow["hold"]="QUESTION_TRANSLATION";continue
                    else:wire+=len(sent.encode())
                    msg={"prompt":ak.ap(table[secret],sent),"adapter":"candidate"}
                    peer.stdin.write(json.dumps(msg)+"\n");peer.stdin.flush();r=json.loads(peer.stdout.readline())
                    assert r["pid"]==ready["pid"] and r["request_sha"]==ak.digest(msg)
                    cpu+=r["cpu_ns"];tokens+=len(r["input_tokens"])+len(r["output_tokens"]);record({"kind":"PEER_ANSWER","precommit":pre,"generation":r})
                    observed=r["raw"].strip().upper()
                    if arm.endswith("_jla") and observed in ("YES","NO"):
                        observed,packet,tc=exchange(observed,observed,"answer");translation_cpu+=tc;wire+=len(json.dumps(packet,ensure_ascii=False).encode());trow["answer_packet"]=packet
                    elif not arm.endswith("_jla"):wire+=len(r["raw"].encode())
                    expected="YES" if table[secret][attr] else "NO";valid=observed==expected
                    trow.update(answer=observed,expected=expected,verified=valid,forecast=f,forecast_correct=f==observed if f in ("YES","NO") and observed in ("YES","NO") else None,
                                tachyon_prediction=tp,tachyon_correct=tp==int(observed=="YES") if tp in (0,1) and valid else None,
                                matched_partition_correct=(prob>=.5)==(observed=="YES") if tp in (0,1) and valid else None,
                                partition_brier=(prob-int(expected=="YES"))**2)
                    # Observe only verified responses after precommit; historical 64-state
                    # predictor can abstain or emit out-of-domain IDs, counted separately.
                    if valid:next_predictions[arm]=predictors[arm].observe(int(observed=="YES"))
                    failed.append(q)
                    if valid:
                        reduced=[n for n in remaining if table[n][attr]==(observed=="YES")];trow["gain"]=math.log2(len(remaining)/len(reduced));remaining=reduced;hist.append({"question":ak.qtext(attr) if arm!="raw_en" else q,"verified_answer":observed})
                guess=gen(ak.gp(remaining,hist),ak.IDS[0],16)
                row={"case":i,"arm":arm,"secret":secret,"guess":guess,"verified_solution":len(remaining)==1 and ak.exact(guess,secret),"turns":turns,"gain":sum(x["gain"] for x in turns),"model_cpu_ns":cpu,"translation_cpu_ns":translation_cpu,"tokens":tokens,"application_payload_bytes":wire,"wall_ns":time.perf_counter_ns()-start}
                rows.append(row);print("SEMANTIC_CASE "+json.dumps(row,ensure_ascii=True),flush=True)
    finally:
        peer.stdin.close()
        try:peer.wait(timeout=30)
        except subprocess.TimeoutExpired:peer.kill();peer.wait()
    assert peer.returncode==0
    summary={}
    for arm in ("frozen_jla","learned_jla","heuristic_jla"):
        rr=[r for r in rows if r["arm"]==arm];tt=[x for r in rr for x in r["turns"]]
        summary[arm]={"n":len(rr),"verified_solutions":sum(r["verified_solution"] for r in rr),"gain_bits":sum(r["gain"] for r in rr),"valid_questions":sum(x["valid"] for x in tt),"verified_answers":sum(x.get("verified",False) for x in tt),"forecast_correct":sum(x.get("forecast_correct") is True for x in tt),"forecast_n":sum(x.get("forecast_correct") is not None for x in tt),"tachyon_scored":sum(x.get("tachyon_correct") is not None for x in tt),"tachyon_correct":sum(x.get("tachyon_correct") is True for x in tt),"tachyon_attempts":sum("tachyon_prediction" in x for x in tt),"tachyon_matched_partition_correct":sum(x.get("matched_partition_correct") is True for x in tt),"holds":sum("hold" in x or ("answer_packet" in x and x["answer_packet"]["status"]!="VERIFIED_BOUNDED") for x in tt),"model_cpu_ns":sum(r["model_cpu_ns"] for r in rr),"translation_cpu_ns":sum(r["translation_cpu_ns"] for r in rr),"application_payload_bytes":sum(r["application_payload_bytes"] for r in rr),"wall_ns":sum(r["wall_ns"] for r in rr),"tokens":sum(r["tokens"] for r in rr)}
    assert question_sha()==candidate_ak
    from akinator_learned_inquiry import TEST as old_tests,question_prompt,parse_question
    from akinator_learned_inquiry import SYSTEM as old_system
    retention_q={}
    for adapter in ("r15_parent","candidate"):
        retention_q[adapter]=sum(parse_question(ak.generate(tk,agent,old_system,question_prompt(items,[]),"RETENTION",adapter,32)["raw"],items) is not None for items in old_tests)
    checks={"old_grammar_retention":retained>=695,"known_property_forms":known==len(extension),"nontrivial_jla_exchange":summary["learned_jla"]["verified_answers"]>0,"jla_no_regression":summary["learned_jla"]["verified_solutions"]>=summary["frozen_jla"]["verified_solutions"] and summary["learned_jla"]["gain_bits"]>=summary["frozen_jla"]["gain_bits"],"jla_no_holds":summary["learned_jla"]["holds"]==0,"parent_unchanged":sha(parent)==PARENT}
    checks["question_retention"]=retention_q["candidate"]>=retention_q["r15_parent"]
    checks["question_learning_gain"]=summary["learned_jla"]["verified_solutions"]>summary["frozen_jla"]["verified_solutions"]
    checks["matches_heuristic"]=summary["learned_jla"]["verified_solutions"]>=summary["heuristic_jla"]["verified_solutions"]
    report={"status":"BOUNDED_BRIDGE_PASS" if all(checks.values()) else "SHADOW_FAIL","checks":checks,"summary":summary,"retention":{"correct":retained,"total":len(test)},"known_forms":{"correct":known,"total":len(extension)},"candidate_sha256":sha(ck),"parent_sha256":PARENT,"akinator_digest":AK,"question_candidate_digest":candidate_ak,"question_steps":128,"r12_invalid_question_examples":failures,"question_retention":retention_q,"tachyon_admission":"HOLD_UNTIL_SEPARATE_FORECAST_GAIN","question_training_rows":len(qtrain),"question_train_ns":qtrain_ns,"tachyon_original_blob":"07d70520718044199694670605484ca417d93649","tachyon_prefix_checks":24,"steps":240,"train_ns":train_ns,"ledger_events":len(ledger),"ledger_final":ledger[-1]["sha256"],"scope":"R12 translator inheritance and R15 questioner fine-tuning; separate frozen R15 responder; fixed known property forms and new pairs; historical TACHYON 64-state predictor applied experimentally to binary verified stream, may abstain; no independent peers or runtime QATAR/TRIFORCE; no external dispatch; application payload not network traffic; no native production admission","home":"HOLD","gs_delta":0,"paid_calls":0,"pc_used":False}
    write(out/"rows.json",rows);write(out/"report.json",report);print("SEMANTIC_SYMBIOSIS_RESULT "+json.dumps(report),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("neuralese","akinator","brain","model","r14","r15","samurai","tachyon","out"):p.add_argument("--"+k,required=True)
    main(p.parse_args())
