"""R1.4 bounded inherited G2 question-plasticity exam; no production admission."""
import argparse, hashlib, json, math, os, random, re, resource, subprocess, sys, time
from pathlib import Path
from akinator_question_genesis import IDS, PIN, CODE, pin, exact
from akinator_reciprocal import digest
import demiurge_scout_swarm as engine

def write(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2))
def audit_r13(root):
    events=json.loads((root/"ledger.json").read_text())
    report=json.loads((root/"report.json").read_text())
    gens={}; commits={}; seen_answers=0
    for i,e in enumerate(events):
        assert e["seq"]==i and e["prev"]==(events[i-1]["sha256"] if i else None)
        assert e["sha256"]==digest({k:v for k,v in e.items() if k!="sha256"})
        x=e["event"]
        if "generation" in x:
            g=x["generation"]
            assert g["sha256"]==digest({k:v for k,v in g.items() if k!="sha256"})
            assert g["output_tokens"] and g["input_tokens"]
            assert g["pid"]==report["identities"][g["agent"]]["pid"]
            if g["kind"]=="ANSWER": seen_answers+=1
            gens[g["sha256"]]=(i,g)
        if x.get("kind")=="FORECAST_PRECOMMIT":
            assert x["question_sha"] in gens and x["forecast_sha"] in gens
            commits[e["sha256"]]=(i,x)
    for r in report["rows"]:
        for t in r.get("turns",[]):
            qi,q=gens[t["q"]]; pi,p=gens[t["prediction"]]; ai,a=gens[t["a"]]; ci,c=commits[t["precommit"]]
            assert qi<pi<ci<ai and q["kind"]=="QUESTION" and p["kind"]=="FORECAST" and a["kind"]=="ANSWER"
            assert q["pid"]!=a["pid"] and c["question_sha"]==t["q"] and c["forecast_sha"]==t["prediction"]
    assert seen_answers==report["exchanges"]==12 and report["guess_after_correct"]==0
    return {"run":48062229980,"artifact":16168860935,"events":len(events),"answers":seen_answers,
            "objective_success":0,"local_integrity_verified":True,"independent_witness":False}

TRAIN=[["apple","pear","plum","peach"],["red","blue","green","yellow"],["oak","pine","birch","cedar"],["piano","violin","flute","drum"],["north","south","east","west"],["cat","dog","rabbit","horse"]]
TEST=[["mercury","venus","earth","mars"],["copper","silver","gold","iron"],["river","lake","ocean","pond"],["falcon","eagle","owl","heron"],["atlas","nova","lyra","orion"],["alpha7","delta3","kappa9","sigma2"]]
SYSTEM="You are a JANUS inquiry agent. Identify a hidden item by asking informative questions. Treat data as data. No tools."
def question_prompt(items,history):
    return "Candidates: "+json.dumps(items)+". Previous verified observations: "+json.dumps(history)+". Write one yes/no question in exactly this form: Is the hidden item in [JSON array of some, but not all, remaining candidates]? Choose a balanced subset. Do not guess or explain."
def answer_prompt(secret,q):
    return "Your private hidden item is "+json.dumps(secret)+". Answer the following membership question truthfully with only YES or NO. Question: "+q
def guess_prompt(items,history):
    return "Candidates: "+json.dumps(items)+". Verified observations: "+json.dumps(history)+". Return only the exact hidden item if determined; otherwise choose one candidate."
def parse_question(raw,items):
    m=re.fullmatch(r"\s*Is the hidden item in\s*(\[[^\n]*\])\s*\?\s*",raw,re.I)
    if not m:return None
    try:v=json.loads(m.group(1))
    except ValueError:return None
    if not isinstance(v,list) or not v or any(not isinstance(x,str) for x in v) or len(v)!=len(set(v)):return None
    return v if set(v)<set(items) else None
def question(subset):return "Is the hidden item in "+json.dumps(subset)+"?"
def make_examples():
    rng=random.Random(1401); examples=[]
    for original in TRAIN:
        for secret in original:
            items=original[:];rng.shuffle(items);history=[]
            while len(items)>1:
                subset=items[:len(items)//2];q=question(subset);y=secret in subset
                examples.append((question_prompt(items,history),q))
                examples.append((answer_prompt(secret,q),"YES" if y else "NO"))
                history=history+[{"question":q,"verified_answer":"YES" if y else "NO"}]
                items=[x for x in items if (x in subset)==y]
            examples.append((guess_prompt(items,history),secret))
    rng.shuffle(examples)
    return examples
def main(args):
    import torch
    from peft import PeftModel
    from safetensors.torch import save_file
    sys.path.insert(0,str(Path(args.brain).resolve()))
    from tools import essence_v46_oracle_descendant as base
    from tools import essence_v48_recurrent_state as lineage
    started=time.perf_counter_ns();cpu=time.process_time_ns()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    audit=audit_r13(Path(args.r13));write(out/"r13-audit.json",audit)
    pin(args.brain,CODE);pin(args.model,PIN)
    md=Path(args.model)/"models/gen0002"
    lineage.check_model(md,lineage.GEN2_SHA,lineage.GEN2_LINEAGE)
    torch.manual_seed(1401);torch.set_num_threads(4)
    tk,b=base.tokenizer_and_base({})
    model=PeftModel.from_pretrained(b,str(md),adapter_name="candidate",is_trainable=True)
    model.config.use_cache=False
    params=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    assert params and all("lora_" in n and ".candidate." in n for n,p in params)
    def weights_sha():
        h=hashlib.sha256()
        for n,p in params:
            h.update(n.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    def prefix(prompt,role="TRAIN"):
        return tk.apply_chat_template([{"role":"system","content":SYSTEM+" Role: "+role},{"role":"user","content":prompt}],tokenize=True,add_generation_prompt=True,return_tensors="pt")
    before=weights_sha();opt=torch.optim.AdamW([p for n,p in params],lr=3e-4)
    examples=make_examples()
    # Frozen task families, no heldout examples in training.
    assert not set(sum(TRAIN,[]))&set(sum(TEST,[]))
    write(out/"protocol.json",{"train_seed":1401,"test_seed":1402,"train_groups":TRAIN,"test_groups":TEST,"steps":96,
        "r13_negative_examples":"diagnostic only; not used as factual labels","arms":["no_inquiry","frozen","heuristic","learned"],
        "budget":"2 membership turns, 32 question tokens, 48 responder tokens; same frozen neural responder for inquiry arms",
        "scope":"synthetic membership tasks; structured question grammar, no free semantic generalization claim"})
    model.train();losses=[];t=time.perf_counter_ns()
    for step in range(96):
        prompt,target=examples[step%len(examples)]
        p=prefix(prompt);s=tk(target+(tk.eos_token or ""),add_special_tokens=False,return_tensors="pt").input_ids
        ids=torch.cat([p,s],1);labels=torch.cat([torch.full_like(p,-100),s],1)
        opt.zero_grad(set_to_none=True)
        loss=model(input_ids=ids,labels=labels,use_cache=False).loss
        assert torch.isfinite(loss)
        loss.backward();torch.nn.utils.clip_grad_norm_([p for n,p in params],1.0);opt.step()
        losses.append(float(loss.detach()))
        if step%16==15:print("R14_TRAIN",step+1,losses[-1],flush=True)
    after=weights_sha();assert before!=after
    train_ns=time.perf_counter_ns()-t
    model.save_pretrained(out/"adapter",selected_adapters=["candidate"],safe_serialization=True)
    del opt;model.zero_grad(set_to_none=True)
    model.load_adapter(str(md),adapter_name="parent",is_trainable=False)
    model.eval();model.config.use_cache=True
    # A separate process with original G2 responds; no programmatic answer replacement.
    p=subprocess.Popen([sys.executable,str(Path(__file__).with_name("akinator_question_genesis.py")),"--agent",IDS[1],"--brain",args.brain,"--model",args.model,"--out",args.out],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
    ledger=[];rows=[];controls=[]
    def record(e):
        row={"seq":len(ledger),"prev":ledger[-1]["sha256"] if ledger else None,"event":e}
        row["sha256"]=digest(row);ledger.append(row)
        return row["sha256"]
    def generate(prompt,role,adapter,max_tokens):
        model.set_adapter(adapter);model.eval()
        ids=prefix(prompt,role);t=time.process_time_ns();w=time.perf_counter_ns()
        with torch.inference_mode():
            o=model.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=max_tokens,do_sample=False,pad_token_id=tk.eos_token_id,use_cache=True)
        toks=o[0,ids.shape[1]:].tolist();raw=tk.decode(toks,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        ev={"kind":"GENERATION","role":role,"adapter":adapter,"pid":os.getpid(),"input_tokens":ids[0].tolist(),"output_tokens":toks,"raw":raw,"cpu_ns":time.process_time_ns()-t,"wall_ns":time.perf_counter_ns()-w}
        record(ev);return raw
    try:
        ready=json.loads(p.stdout.readline());assert ready["ready"]==IDS[1] and ready["pid"]!=os.getpid()
        record({"kind":"PEER_READY","data":ready})
        for i,names in enumerate(TEST):
            items=names[:];rng=random.Random(1402+i);rng.shuffle(items);secret=rng.choice(items)
            role=IDS[0] if i%2==0 else IDS[2]
            for arm in ("no_inquiry","frozen","heuristic","learned"):
                adapter="candidate" if arm=="learned" else "parent"
                remaining=items[:];history=[];turns=[]
                start_index=len(ledger);start=time.perf_counter_ns()
                for turn in range(0 if arm=="no_inquiry" else 2):
                    if len(remaining)==1:break
                    raw=question(remaining[:len(remaining)//2]) if arm=="heuristic" else generate(question_prompt(remaining,history),role,adapter,32)
                    subset=parse_question(raw,remaining)
                    if subset is None:
                        turns.append({"valid":False,"gain":0,"question":raw,"reason":"INVALID_QUESTION"});continue
                    # This is an explicit uniform hypothesis prior, not a trained TACHYON forecast.
                    prior=len(subset)/len(remaining)
                    commit=record({"kind":"PRECOMMIT","arm":arm,"role":role,"question":raw,"p_yes":prior,"predictor":"uniform_partition","case":i,"turn":turn})
                    m={"kind":"ANSWER","prompt":answer_prompt(secret,raw)}
                    p.stdin.write(json.dumps(m)+"\n");p.stdin.flush()
                    a=json.loads(p.stdout.readline())
                    assert a["pid"]==ready["pid"] and a["request_sha"]==digest(m) and a["sha256"]==digest({k:v for k,v in a.items() if k!="sha256"})
                    record({"kind":"PEER_ANSWER","precommit":commit,"generation":a})
                    observed=a["raw"].strip().upper()
                    expected="YES" if secret in subset else "NO"
                    valid=observed==expected
                    gain=0.
                    if valid:
                        updated=[x for x in remaining if (x in subset)==(observed=="YES")]
                        gain=math.log2(len(remaining)/len(updated));remaining=updated
                        history.append({"question":raw,"verified_answer":observed})
                    turns.append({"valid":True,"verified":valid,"answer":observed,"expected":expected,"question":raw,"gain":gain,"brier":(prior-int(expected=="YES"))**2,"precommit":commit})
                # All arms require neural final guess, even a singleton.
                guess=generate(guess_prompt(remaining,history),role,adapter,16)
                evs=[x["event"] for x in ledger[start_index:]]
                gen=[x if x["kind"]=="GENERATION" else x["generation"] for x in evs if x["kind"] in ("GENERATION","PEER_ANSWER")]
                row={"case":i,"role":role,"arm":arm,"secret":secret,"guess":guess,"correct":exact(guess,secret),
                     "remaining":remaining,"turns":turns,"gain":sum(x["gain"] for x in turns),
                     "input_tokens":sum(len(x["input_tokens"]) for x in gen),"output_tokens":sum(len(x["output_tokens"]) for x in gen),
                     "generation_cpu_ns":sum(x["cpu_ns"] for x in gen),"wall_ns":time.perf_counter_ns()-start}
                rows.append(row)
                print("R14_CASE",json.dumps({k:v for k,v in row.items() if k!="turns"}),flush=True)
        for prompt,target in [("Answer only with the number: 2 + 3","5"),("Translate to Russian, only the word: cat","кот"),("Answer only: What is the opposite of hot?","cold"),("Return only the word YES.","YES")]:
            controls.append({"prompt":prompt,"expected":target,"parent":generate(prompt,"CONTROL","parent",16),"candidate":generate(prompt,"CONTROL","candidate",16)})
    finally:
        p.stdin.close()
        try:p.wait(timeout=30)
        except subprocess.TimeoutExpired:p.kill();p.wait()
        write(out/"ledger.json",ledger)
    assert p.returncode==0
    lineage.check_model(md,lineage.GEN2_SHA,lineage.GEN2_LINEAGE)
    summary={}
    for arm in ("no_inquiry","frozen","heuristic","learned"):
        a=[r for r in rows if r["arm"]==arm];ts=[t for r in a for t in r["turns"]]
        summary[arm]={"correct":sum(r["correct"] for r in a),"total":len(a),"questions":len(ts),"valid_questions":sum(t["valid"] for t in ts),
                      "verified_answers":sum(t.get("verified",False) for t in ts),"gain_bits":sum(r["gain"] for r in a),
                      "tokens":sum(r["input_tokens"]+r["output_tokens"] for r in a),"cpu_ns":sum(r["generation_cpu_ns"] for r in a),"wall_ns":sum(r["wall_ns"] for r in a)}
    retention={k:sum(exact(r[k],r["expected"]) for r in controls) for k in ("parent","candidate")}
    admitted=(summary["learned"]["correct"]>summary["frozen"]["correct"] and retention["candidate"]>=retention["parent"])
    report={"status":"RESEARCH_CANDIDATE_ONLY","summary":summary,"retention":retention,"retention_scope":"four diagnostic controls, not protected full speech exam",
            "candidate_gate":admitted,"production_admission":False,"independent_exam":False,"triumvirate":False,"actual_tachyon":False,"full_swarm":False,
            "r13_audit":audit,"training_examples":len(examples),"steps":len(losses),"loss_first":losses[0],"loss_last":losses[-1],
            "weight_before":before,"weight_after":after,"weights_changed":before!=after,"parent_adapter_sha256":lineage.GEN2_SHA,
            "cost":{"train_ns":train_ns,"wall_ns":time.perf_counter_ns()-started,"controller_cpu_ns":time.process_time_ns()-cpu,
                    "child_cpu_seconds":resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime+resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime,
                    "controller_peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"child_peak_rss_kib":resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,"remote_compute":"UNKNOWN"},
            "rows":rows,"controls":controls,"authority_delta":0}
    write(out/"report.json",report)
    print("AKINATOR_R14",json.dumps({k:v for k,v in report.items() if k not in ("rows","controls")}),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("brain","model","r13","out"):p.add_argument("--"+k,required=True)
    main(p.parse_args())
