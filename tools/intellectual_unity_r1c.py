"""R1C: protected trajectory learning and compositional dialogue. Research only."""
import argparse, collections, hashlib, json, math, random, secrets, time
from pathlib import Path
from types import SimpleNamespace
import torch
import akinator_semantic_inquiry as n
import intellectual_unity_r1b as b
import intellectual_unity_r1a as a

ROLES=b.ROLES
ARMS=("frozen","single_turn_replay","trajectory_replay","trajectory_protected")
CYCLES,STEPS=3,6
GROUPS={
 "train":[("is coarse","has a latch","is yellow"),("is dense","has a pin","is square"),("is soft","has a clip","is red"),("is blue","has a seam","is round")],
 "dev":[("is narrow","has a dial","is tall"),("is flat","has a strap","is glossy")],
 "test":[("is ribbed","has a spout"),("is matte","has a flange"),("is curved","has a peg"),("is polished","has a ridge"),("is speckled","has a bracket","is heavy"),("is tapered","has a stud","is dry"),("is woven","has a tab","is pale"),("is hollow","has a collar","is wide")],
}
# Fresh relative to this curriculum, not Qwen pretraining.
def write(p,x):b.write(p,x)
def digest(x):return b.digest(x)
def verify(root):
    r=json.loads((root/"report.json").read_text());ledger=json.loads((root/"ledger.json").read_text())
    assert r["version"]=="R1B" and r["status"]=="SHADOW_FAIL" and len(ledger)==318
    assert r["gates"]["both_weights_changed"] and not r["gates"]["dialogue_beats_isolated"]
    prev=None
    for ev in ledger:
        d=dict(ev);h=d.pop("sha256")
        assert d["previous"]==prev and digest(json.dumps(d,sort_keys=True,allow_nan=False).encode())==h
        prev=h
    states={}
    for arm,v in r["arms"].items():
        for c in v["cycles"]:
            p=root/f"{arm}-cycle-{c['cycle']}.pt"
            assert digest(p.read_bytes())==c["checkpoint_sha256"]
            state=torch.load(p,map_location="cpu",weights_only=True)["weights"]
            assert all(b.tensor_hash(state[role])==c["after"][role] for role in ROLES)
            if c["cycle"]==3:
                assert all(b.tensor_hash(state[role])==v["final"][role] for role in ROLES)
                states[arm]=state
    failures={}
    for arm,v in r["arms"].items():
        hist=collections.Counter()
        for case in v["dialogue"]:
            for i,turn in enumerate(case["turns"]):
                if not turn["valid"]:
                    hist[f"turn_{i+1}_"+("wrong_answer" if "answer" in turn else "invalid_question")]+=1
                    break
        failures[arm]={"resolved":v["resolved"],"failures":dict(hist),"raw_dialogues":v["dialogue"]}
    return r,states,failures

def make_cases(split,seed):
    rng=random.Random(seed);cases=[]
    for attrs in GROUPS[split]:
        names=[f"{split[0]}{rng.randrange(10**8):08d}_{i}" for i in range(2**len(attrs))]
        values=list(range(len(names)));rng.shuffle(values)
        table={name:{attr:bool((v>>j)&1) for j,attr in enumerate(attrs)} for name,v in zip(names,values)}
        # two distinct secrets for each held domain.
        for secret in (names if split=="train" else rng.sample(names,2)):
            cases.append((table,names,list(attrs),secret))
    return cases
def row(prompt,target,role):
    return {"prompt":prompt,"target":target,"role":role}
def curriculum(cases):
    out={r:[] for r in ROLES};first={r:[] for r in ROLES}
    for table,names,attrs,secret in cases:
        # All cyclic orders; the second/third question must depend on verified state.
        for offset in range(len(attrs)):
            remaining=list(names);history=[]
            for i in range(len(attrs)):
                attr=attrs[(offset+i)%len(attrs)];q=n.qtext(attr)
                assert n.informative(table,remaining,attr)
                y="YES" if table[secret][attr] else "NO"
                qr=row(n.qp(table,remaining,history),q,"question")
                ar=row(n.ap(table[secret],q),y,"answer")
                out["question"].append(qr);out["answer"].append(ar)
                if i==0:
                    first["question"].append(qr);first["answer"].append(ar)
                remaining=[x for x in remaining if table[x][attr]==(y=="YES")]
                history.append({"question":q,"verified_answer":y})
            assert remaining==[secret]
            # Train the native final guess in all trajectory arms; first-turn
            # control receives singleton state without the full trajectory.
            out["question"].append(row(n.gp(remaining,history),secret,"guess"))
            first["question"].append(row(n.gp(remaining,[]),secret,"guess"))
    return first,out
def replay_bank():
    # Historical TRAIN only, never historical test or retention examples.
    old,_=b.examples("train",8201);older=a.samples("train",8103)
    return {r:[row(x["prompt"],x["target"],r) for x in old[r]]+
              [row(x[0],x[1],r) for x in older[r]] for r in ROLES}
def roleloss(tk,m,x):
    return b.supervised(tk,m,x)
def protected_update(tk,m,params,opt,main,replay,protect):
    m.train();opt.zero_grad(set_to_none=True)
    ps=[p for _,p in params]
    ce=roleloss(tk,m,main);g=torch.autograd.grad(ce,ps)
    ret=roleloss(tk,m,replay);h=torch.autograd.grad(ret,ps)
    dot=sum((x*y).sum() for x,y in zip(g,h))
    hn=sum(y.square().sum() for y in h).clamp_min(1e-20)
    coeff=(dot/hn).clamp(max=0) if protect else torch.zeros_like(dot)
    for p,x,y in zip(ps,g,h):p.grad=(x-coeff*y+0.5*y).detach()
    assert torch.isfinite(ce) and torch.isfinite(ret)
    torch.nn.utils.clip_grad_norm_(ps,1.0);opt.step()
    return {"task_ce":float(ce.detach()),"replay_ce":float(ret.detach()),"gradient_dot":float(dot),"projected":bool(protect and dot<0)}
def diagnose_dialogue(tk,models,cases,history_mode="true",forecast=False):
    records=[]
    for table,names,attrs,secret in cases:
        remaining=list(names);history=[];turns=[]
        for i in range(len(attrs)):
            visible=history if history_mode=="true" else []
            q=n.generate(tk,models["question"],n.SYSTEM,n.qp(table,remaining,visible),"UNITY_QUESTION","candidate",32)["raw"]
            attr=n.parse(q,attrs)
            if attr is None or not n.informative(table,remaining,attr):
                turns.append({"turn":i+1,"question":q,"valid":False,
                    "failure":"unparsed" if attr is None else "uninformative","remaining_before":len(remaining)})
                break
            prediction=None
            if forecast:
                prediction=n.generate(tk,models["question"],n.SYSTEM,n.fp(table,remaining,q),"UNITY_QUESTION","candidate",8)["raw"].strip().upper()
            expected="YES" if table[secret][attr] else "NO"
            prob=len(n.subset(table,remaining,attr))/len(remaining)
            # precommit is made before accessing peer output; secret is never
            # included in question-network prompt.
            pre={"question":q,"prediction":prediction,"uniform_yes_probability":prob,"remaining":remaining[:]}
            commit=digest(json.dumps(pre,sort_keys=True).encode())
            answer=n.generate(tk,models["answer"],n.SYSTEM,n.ap(table[secret],q),"UNITY_ANSWER","candidate",8)["raw"].strip().upper()
            item={"turn":i+1,"question":q,"answer":answer,"expected":expected,"valid":answer==expected,"precommit":commit,
                  "forecast":pre,"remaining_before":len(remaining)}
            turns.append(item)
            if answer!=expected:
                item["failure"]="wrong_answer";break
            reduced=[x for x in remaining if table[x][attr]==(answer=="YES")]
            item["gain_bits"]=math.log2(len(remaining)/len(reduced));remaining=reduced
            history.append({"question":q,"verified_answer":answer})
            if len(remaining)==1:break
        resolved=remaining==[secret]
        # Native guess is generated without an oracle target. Remaining-list
        # reduction itself is deterministic orchestration, reported separately.
        guess=n.generate(tk,models["question"],n.SYSTEM,n.gp(remaining,history if history_mode=="true" else []),"UNITY_QUESTION","candidate",24)["raw"] if resolved else ""
        records.append({"secret":secret,"arity":len(attrs),"remaining":remaining,"turns":turns,"resolved":resolved,
            "guess":guess,"native_exact":resolved and guess.strip()==secret,"history_mode":history_mode})
    return records
def summarize(rr):
    return {"resolved":sum(x["resolved"] for x in rr),"native_exact":sum(x["native_exact"] for x in rr),"total":len(rr),
      "turns":sum(len(x["turns"]) for x in rr),"gain_bits":sum(t.get("gain_bits",0) for x in rr for t in x["turns"]),
      "failures":dict(collections.Counter(t["failure"] for x in rr for t in x["turns"] if "failure" in t)),
      "by_arity":{str(a):{"resolved":sum(x["resolved"] for x in rr if x["arity"]==a),"native_exact":sum(x["native_exact"] for x in rr if x["arity"]==a),"total":sum(x["arity"]==a for x in rr)} for a in (2,3)}}
def main(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    prev,states,diagnosis=verify(Path(args.r1b));write(out/"r1b-audit.json",{"verified_checkpoints":15,"verified_tensor_states":30,"verified_events":318,"diagnosis":diagnosis})
    print("R1B_DIAGNOSIS",json.dumps({k:{x:y for x,y in v.items() if x!="raw_dialogues"} for k,v in diagnosis.items()}),flush=True)
    parents=states["adaptive_exchange"];models={};params={};tk=None
    for role in ROLES:
        t,m,p,_=n.load(SimpleNamespace(brain=args.brain,model=args.model,r14=args.r14),True)
        if tk is None:tk=t
        else:assert t.get_vocab()==tk.get_vocab()
        models[role]=m;params[role]=p;b.restore(p,parents[role])
    assert not ({p.data_ptr() for p in models["question"].parameters()}&{p.data_ptr() for p in models["answer"].parameters()})
    first,trajectory=curriculum(make_cases("train",8301));replay=replay_bank()
    # Historical retention stays disjoint from all training and replay.
    retain,_=b.examples("retention",8206)
    dev_first,dev=curriculum(make_cases("dev",8302))
    events=[];outcomes={}
    def event(d):
        d["previous"]=events[-1]["sha256"] if events else None
        d["sha256"]=digest(json.dumps(d,sort_keys=True,allow_nan=False).encode());events.append(d)
    def evaluate_retention():
        return {r:b.counts(b.evaluate(tk,models[r],retain)) for r in ROLES}
    # Baseline pretraining audit: both original R1B-frozen and inherited
    # adaptive are measured, so the previous 2/2 -> 0/2 loss is not normalized away.
    for r in ROLES:b.restore(params[r],states["frozen"][r])
    original_retention=evaluate_retention()
    for r in ROLES:b.restore(params[r],parents[r])
    inherited_retention=evaluate_retention()
    write(out/"retention-baselines.json",{"original":original_retention,"inherited":inherited_retention})
    for arm in ARMS:
        for r in ROLES:b.restore(params[r],parents[r])
        torch.manual_seed(8303);rng=random.Random(8304)
        opts={r:torch.optim.AdamW([p for _,p in params[r]],lr=8e-5) for r in ROLES}
        cycles=[];start=time.process_time_ns()
        bank=first if arm=="single_turn_replay" else trajectory
        for cycle in range(CYCLES):
            before={r:b.tensor_hash(b.model_state(params[r])) for r in ROLES}
            gaps={r:b.probe(tk,models[r],dev[r]) for r in ROLES}
            event({"type":"precycle_probe","arm":arm,"cycle":cycle+1,"dev_loss":gaps})
            for step in range(STEPS if arm!="frozen" else 0):
                for r in ROLES:
                    peer="answer" if r=="question" else "question"
                    # Same update and replay budget. Equal role cadence;
                    # alternate old own/cross-role supervision.
                    if r=="question":
                        pool=[x for x in bank[r] if (x["role"]=="guess")==((step+cycle)%3==2)]
                    else:pool=bank[r]
                    x=rng.choice(pool);y=rng.choice(replay[peer if step%2==0 else r])
                    receipt=protected_update(tk,models[r],params[r],opts[r],x,y,arm=="trajectory_protected")
                    event({"type":"update","arm":arm,"cycle":cycle+1,"step":step,"role":r,
                           "task":digest(x["prompt"].encode()),"replay":digest(y["prompt"].encode()),**receipt})
            after={r:b.tensor_hash(b.model_state(params[r])) for r in ROLES}
            path=out/f"{arm}-cycle-{cycle+1}.pt"
            torch.save({"weights":{r:b.model_state(params[r]) for r in ROLES},"optimizers":{r:opts[r].state_dict() for r in ROLES}},path)
            saved=torch.load(path,map_location="cpu",weights_only=True)
            for r in ROLES:
                b.restore(params[r],saved["weights"][r]);opts[r].load_state_dict(saved["optimizers"][r])
                assert b.tensor_hash(b.model_state(params[r]))==after[r]
            c={"arm":arm,"cycle":cycle+1,"before":before,"after":after,"checkpoint_sha256":digest(path.read_bytes()),
               "reload_verified":True,"updates":0 if arm=="frozen" else 2*STEPS}
            cycles.append(c);event({"type":"checkpoint",**c});write(out/"ledger.json",events)
            print("R1C_CYCLE",json.dumps(c),flush=True)
        outcomes[arm]={"cycles":cycles,"final":after,"checkpoint":path.name,"cpu_ns":time.process_time_ns()-start,"updates":sum(c["updates"] for c in cycles)}
    seed=secrets.randbits(63);test=make_cases("test",seed)
    historical,_=b.examples("test",int(prev["seed"]))
    write(out/"frozen-protocol.json",{"seed":seed,"groups":GROUPS,"arms":ARMS,"finals":{k:v["final"] for k,v in outcomes.items()},
          "test_case_count":len(test),"historical_seed":prev["seed"],"independent_custody":False,"same_owner":True})
    for arm,v in outcomes.items():
        saved=torch.load(out/v["checkpoint"],map_location="cpu",weights_only=True)
        for r in ROLES:b.restore(params[r],saved["weights"][r])
        rr=diagnose_dialogue(tk,models,test,forecast=arm=="trajectory_protected")
        v["dialogue"]=rr;v["summary"]=summarize(rr)
        v["retention"]=evaluate_retention()
        # Preserve prior cross-role exam; old test is explicitly historical.
        v["historical"]={r:b.counts(b.evaluate(tk,models[r],historical)) for r in ROLES}
        if arm=="trajectory_protected":
            v["no_history_dialogue"]=diagnose_dialogue(tk,models,test,history_mode="none")
            v["no_history_summary"]=summarize(v["no_history_dialogue"])
        assert all(b.tensor_hash(b.model_state(params[r]))==v["final"][r] for r in ROLES)
        print("R1C_SCORE",arm,json.dumps({"summary":v["summary"],"retention":v["retention"],"historical":v["historical"],
               "no_history":v.get("no_history_summary")}),flush=True)
    candidate=outcomes["trajectory_protected"]
    def retain_ok():return all(candidate["retention"][r][t]["correct"]>=max(original_retention[r][t]["correct"],inherited_retention[r][t]["correct"]) for r in ROLES for t in ROLES)
    def hist_score(v,kind):return sum(v["historical"][r][r if kind=="primary" else ("answer" if r=="question" else "question")]["correct"] for r in ROLES)
    gates={"both_weights_changed":all(candidate["final"][r]!=b.tensor_hash(parents[r]) for r in ROLES),
      "matched_updates":len({v["updates"] for k,v in outcomes.items() if k!="frozen"})==1,
      "composition_beats_controls":candidate["summary"]["resolved"]>max(outcomes[k]["summary"]["resolved"] for k in ARMS if k!="trajectory_protected"),
      "native_exact_minimum":candidate["summary"]["native_exact"]>=8,
      "three_attribute_composition":candidate["summary"]["by_arity"]["3"]["native_exact"]>=4,
      "retention_original_and_inherited":retain_ok(),
      "historical_primary_and_cross":all(hist_score(candidate,k)>=hist_score(outcomes["frozen"],k) for k in ("primary","cross")),
      "three_reload_cycles":all(len(v["cycles"])==3 and all(c["reload_verified"] for c in v["cycles"]) for v in outcomes.values())}
    result={"version":"R1C","status":"SHADOW_PASS" if all(gates.values()) else "SHADOW_FAIL","scientific_claim":"HOLD","gs_delta":0,
       "production_admission":False,"independent_custody":False,"external_model_api_calls":0,"gates":gates,"arms":outcomes,
       "original_retention":original_retention,"inherited_retention":inherited_retention,
       "limitations":["two same-base LoRA instances; not original organ federation","authored trajectory curriculum and deterministic filtering; native final guess separately scored",
       "same-process reload; single training seed; held synthetic cases; equal update count not equal FLOPs",
       "pre-answer forecast not an original TACHYON run; history ablation retains filtered table"]}
    write(out/"report.json",result);write(out/"ledger.json",events)
    print("R1C_RESULT",json.dumps({"status":result["status"],"gates":gates,"scores":{k:v["summary"] for k,v in outcomes.items()}}),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("brain","model","r14","r1b","out"):p.add_argument("--"+k,required=True)
    main(p.parse_args())
