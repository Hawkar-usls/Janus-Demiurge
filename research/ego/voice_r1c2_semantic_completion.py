"""R1C.1 frozen, paired voice/NEURALESE/AKINATOR inquiry exam.
No oracle answer substitution, no retraining or promotion. TRIFORCE/QATAR runtime not claimed."""
import argparse, hashlib, json, random, sys, time, subprocess
from pathlib import Path
import torch
from lingua_anima_train import Translator,sha,write
from neuralese_open_inquiry import make_rows
from neuralese_akinator_predictive_inquiry import PROPS, digest

R13_SHA="fb4d0ad70a95b35cc8812229a98f8b8cf916964b0ea9f7f88b2bad05177cbeb8"
QUESTION_SHA="78236437351349a6fa5789652ae405def6a9f4b8a96c2bdb319ed85df1a59e9f"
R15_SHA="edc5139b4cf753c69b37f57aa8efca1b0ac6a9127aa23b8551dc45a050cf2fa3"
ARMS={"parent":("candidate",True),"repair":("candidate",True)}
def pin(path,commit):
    assert subprocess.check_output(["git","-C",str(path),"rev-parse","HEAD"],text=True).strip()==commit
def main(a):
    torch.set_num_threads(2);torch.manual_seed(91203)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    pin(a.akinator,"f88ea4356a2d6f5ca92c473990d0d3b8029a14d4")
    pin(a.qatar,"50162ea6461bf76f24316d6d7f1a6269fd1f56a5")
    sys.path.insert(0,str(Path(a.akinator).resolve()/"tools"))
    import akinator_semantic_inquiry as ak
    ck=Path(a.r13)/"candidate.pt";assert sha(ck)==R13_SHA
    report=json.loads((Path(a.r13)/"report.json").read_text())
    assert report["candidate_sha256"]==R13_SHA and report["question_candidate_digest"]==QUESTION_SHA and report["status"]=="BOUNDED_BRIDGE_PASS"
    saved=torch.load(ck,weights_only=True,map_location="cpu");vocab=saved["vocab"];ix={w:i for i,w in enumerate(vocab)}
    model=Translator(len(vocab));model.load_state_dict(saved["state"]);model.eval()
    def decode(source,target):
        words=("<"+target+"> "+source).split()
        if any(w not in ix for w in words):return None
        x=torch.tensor([[1]+[ix[w] for w in words]+[2]])
        with torch.inference_mode():z=model.generate(x,torch.tensor([x.shape[1]]))
        return " ".join(vocab[i] for i in z[:-1]) if z and z[-1]==2 and 3 not in z else None
    sp=json.loads(Path(__file__).with_name("lingua_anima_r1.json").read_text());_,test,_=make_rows(sp)
    retention=sum(decode(r["source"].split(" ",1)[1],r["source"].split()[0][1:-1])==r["target"] for r in test)
    forms=json.loads((Path(a.r13)/"grammar.json").read_text())["forms"]
    # QATAR receipt is verified as provenance only, not a runtime binding.
    qmanifest=json.loads((Path(a.qatar)/"lexicons/qatar_characterbert_mlm_en_v1.materialized.manifest.json").read_text())
    assert qmanifest["source_sha256"]=="7af5d55214b16be542f82c7f57cba838a1790c16284edbcb2f5bee9f8d98bec3"
    rp=json.loads((Path(a.r15)/"report.json").read_text());assert rp["candidate"]==R15_SHA and rp["candidate_gate"] is True
    args=argparse.Namespace(brain=a.brain,model=a.model,r14=a.r14,out=a.r15)
    tk,agent,_,_=ak.load(args,False)
    agent.delete_adapter("candidate")
    agent.load_adapter(str(Path(a.r13)/"question-adapter/candidate"),adapter_name="candidate",is_trainable=False)
    agent.load_adapter(str(Path(a.model)/"models/gen0002"),adapter_name="voice",is_trainable=False)
    agent.load_adapter(str(Path(a.r15)/"adapter/candidate"),adapter_name="responder",is_trainable=False)
    def adapter_sha(name,canonical):
        h=hashlib.sha256()
        for n,p in agent.named_parameters():
            if "."+name+"." in n and "lora_" in n:
                h.update(n.replace("."+name+".","."+canonical+".").encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    assert adapter_sha("candidate","candidate")==QUESTION_SHA
    assert adapter_sha("responder","candidate")==R15_SHA
    before={n:adapter_sha(n,"candidate") for n in ("voice","candidate","responder")}
    from voice_r1c2_responder_repair import repair
    candidate_hash=repair(ak,tk,agent,a.r15,PROPS,out)
    repair_frozen=adapter_sha("repair","repair")
    assert candidate_hash==repair_frozen
    agent.eval();agent.config.use_cache=True
    ledger=[];rows=[]
    def record(o):
        r={"seq":len(ledger),"prev":ledger[-1]["sha256"] if ledger else None,"event":o};r["sha256"]=digest(r);ledger.append(r)
        with (out/"ledger.jsonl").open("a") as f:f.write(json.dumps(r,ensure_ascii=False)+"\n")
    def exchange(text,key):
        t=time.process_time_ns();f=forms[key];j=decode(text,"jla");en=decode(j,"en") if j else None;ru=decode(j,"ru") if j else None
        valid=(j,en,ru)==(f["jla"],f["en"],f["ru"])
        p={"source":text,"jla":j,"en":en,"ru":ru,"valid":valid,"cpu_ns":time.process_time_ns()-t}
        record({"translation":p})
        return en if valid else None,p
    # Offsets 3 and 4 not used by R1.3 property-pair training (1,2) or exam (5).
    groups=[("r1c-"+str(i),[f"probe{i}x{j}" for j in range(4)],[PROPS[i%12][0],PROPS[(i%12+(3 if i<12 else 4))%12][0]]) for i in range(20)]
    fresh=[("r1c2-"+str(i),[f"new{i}z{j}" for j in range(4)],[PROPS[(i%6)+(6 if i%2 else 0)][0],PROPS[((i%6)+(6 if i%2 else 0)+6)%12][0]]) if i<10 else ("r1c2-"+str(i),[f"new{i}z{j}" for j in range(4)],[PROPS[6+i%6][0],PROPS[(11+i%6)%12][0]]) for i in range(20)]
    groups=groups+fresh
    write(out/"protocol.json",{"groups":groups,"arms":list(ARMS),"threshold":18,"scope":"historical 20 plus fresh 20 profiles, no training on either exam's property pairs; same questioner and translator, differing only responder"})
    for i,g in enumerate(groups):
        table=ak.facts(g,92300+i if i<20 else 96300+i);secret=random.Random(92400+i if i<20 else 96400+i).choice(list(table));attrs=g[2]
        for arm,(adapter,use_jla) in ARMS.items():
            remaining=list(table);hist=[];failed=[];turns=[];cpu=0;tokens=0;tc=0
            def gen(prompt,role,who,limit):
                nonlocal cpu,tokens
                r=ak.generate(tk,agent,ak.SYSTEM,prompt,role,who,limit)
                cpu+=r["cpu_ns"];tokens+=len(r["input_tokens"])+len(r["output_tokens"]);record({"arm":arm,"case":i,"generation":r})
                return r["raw"]
            for _ in range(2):
                if len(remaining)==1:break
                prompt=ak.qp(table,remaining,hist)+" Previously rejected or redundant questions (do not repeat): "+json.dumps(failed)+". Ask about a listed property which still divides the remaining candidates."
                q=gen(prompt,ak.IDS[0],adapter,32);attr=ak.parse(q,attrs)
                row={"question":q,"valid_question":attr is not None and ak.informative(table,remaining,attr)}
                turns.append(row);failed.append(q)
                if not row["valid_question"]:continue
                sent=ak.qtext(attr)
                if use_jla:
                    sent,p=exchange(sent,attr);tc+=p["cpu_ns"];row["question_packet"]=p
                    if sent is None:continue
                observed=gen(ak.ap(table[secret],sent),ak.IDS[1],"repair" if arm=="repair" else "responder",12).strip().upper()
                if use_jla and observed in ("YES","NO"):
                    observed,p=exchange(observed,observed);tc+=p["cpu_ns"];row["answer_packet"]=p
                expected="YES" if table[secret][attr] else "NO";ok=observed==expected
                row.update(answer=observed,expected=expected,verified=ok)
                if ok:
                    remaining=[n for n in remaining if table[n][attr]==(observed=="YES")]
                    hist.append({"question":ak.qtext(attr),"verified_answer":observed})
            guess=gen(ak.gp(remaining,hist),ak.IDS[0],adapter,16)
            r={"case":i,"arm":arm,"secret":secret,"guess":guess,"solved":len(remaining)==1 and ak.exact(guess,secret),"turns":turns,"cpu_ns":cpu,"translation_cpu_ns":tc,"tokens":tokens}
            rows.append(r);print("VOICE_R1C2_CASE "+json.dumps(r,ensure_ascii=False),flush=True)
            write(out/"rows.json",rows)
    assert before=={n:adapter_sha(n,"candidate") for n in before} and sha(ck)==R13_SHA
    assert adapter_sha("repair","repair")==candidate_hash
    metrics={}
    for split,ids in (("historical",range(20)),("fresh",range(20,40))):
        metrics[split]={}
        for arm in ARMS:
            rr=[r for r in rows if r["arm"]==arm and r["case"] in ids];tt=[t for r in rr for t in r["turns"]]
            solved=sum(r["solved"] for r in rr)
            metrics[split][arm]={"solved":solved,"total":len(rr),"gap":max(0,18-solved),"valid_questions":sum(t["valid_question"] for t in tt),"verified_answers":sum(t.get("verified",False) for t in tt),"cpu_ns":sum(r["cpu_ns"]+r["translation_cpu_ns"] for r in rr),"tokens":sum(r["tokens"] for r in rr)}
    parent={r["case"]:r for r in rows if r["arm"]=="parent"};new={r["case"]:r for r in rows if r["arm"]=="repair"}
    losses=[i for i in parent if parent[i]["solved"] and not new[i]["solved"]]
    answer_losses=[]
    for i in parent:
        a={t["question"]:t for t in parent[i]["turns"] if t.get("verified")}
        b={t["question"]:t for t in new[i]["turns"] if t.get("verified")}
        # Conservative: changed paths cannot be counted as retention of a prior verified answer.
        answer_losses.extend({"case":i,"question":q} for q in a if q not in b)
    checks={"historical_reproduced":metrics["historical"]["parent"]["solved"]==16,"historical_90":metrics["historical"]["repair"]["solved"]>=18,"fresh_90":metrics["fresh"]["repair"]["solved"]>=18,"fresh_gain":metrics["fresh"]["repair"]["solved"]>metrics["fresh"]["parent"]["solved"],"zero_case_losses":not losses,"zero_answer_losses":not answer_losses,"grammar_retention":retention==len(test)}
    result={"status":"LOCAL_PASS_EGO_HOLD" if all(checks.values()) else "SHADOW_FAIL","metrics":metrics,"checks":checks,"protected_case_losses":losses,"protected_answer_losses":answer_losses,"translation_retention":{"correct":retention,"total":len(test)},"frozen_hashes":before,"repair_hash":candidate_hash,"translator_sha256":sha(ck),"qatar_runtime":False,"triforce_runtime":False,"independent_ego":False,"independent_snap":False,"all8_90":False,"home":"HOLD","gs_delta":0,"training":True,"paid_calls":0,"pc_used":False,"ledger_head":ledger[-1]["sha256"],"scope":"Responder-only contrastive relational training (not original TRIFORCE), public historical and fresh profile exams, no native open-domain admission."}
    write(out/"report.json",result);print("VOICE_R1C2_RESULT "+json.dumps(result),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("r13","akinator","brain","model","r14","r15","qatar","out"):p.add_argument("--"+k,required=True)
    main(p.parse_args())
