"""R1B: bounded two-network mutual distillation, not organism proof."""
import argparse, hashlib, json, random, secrets, time
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn.functional as F
import akinator_semantic_inquiry as n
import intellectual_unity_r1a as a

ARMS=("frozen","isolated","inverted_exchange","fixed_exchange","adaptive_exchange")
ROLES=("question","answer")
CYCLES,STEPS=3,8
GROUPS={
 "train":[("is brittle","has a clasp"),("is opaque","has a rim"),("is absorbent","has a notch"),("is metallic","has a joint")],
 "dev":[("is rough","has a buckle"),("is rigid","has a cap")],
 "test":[("is striped","has a loop"),("is transparent","has a knob"),("is smooth","has a hook"),("is cylindrical","has a grip"),("is flexible","has a slot"),("is granular","has a base")],
 "retention":a.GROUPS["retention"],
}
# Held-out tokens are relative to this curriculum, not to Qwen pretraining.
def digest(x):return hashlib.sha256(x).hexdigest()
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
def tensor_hash(state):
    h=hashlib.sha256()
    for key,v in state.items():
        h.update(key.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def verify_archive(root):
    r=json.loads((root/"report.json").read_text());ledger=json.loads((root/"ledger.json").read_text())
    assert r["experiment"]=="INTELLECTUAL_UNITY_R1A" and r["scientific_claim"]=="HOLD"
    assert r["arms"]["adaptive_joint"]["counts"]["test"]=={"question":{"correct":4,"total":4},"answer":{"correct":32,"total":32}}
    assert len(ledger)==15
    previous=None
    for event in ledger:
        obj=dict(event);sha=obj.pop("sha256")
        assert obj["previous_event"]==previous and digest(json.dumps(obj,sort_keys=True).encode())==sha
        previous=sha
    states={}
    for arm,v in r["arms"].items():
        for i,c in enumerate(v["cycles"],1):
            p=root/f"{arm}-cycle-{i}.pt"
            assert digest(p.read_bytes())==c["checkpoint_sha256"]
            state=torch.load(p,map_location="cpu",weights_only=True)["weights"]
            assert tensor_hash(state)==c["child"]
            if i==3:
                assert tensor_hash(state)==v["final"]
                states[arm]=state
    assert r["gates"]["adaptive_weights_changed"] and r["arms"]["adaptive_joint"]["final"]!=r["parent"]
    assert all(r["gates"].values())
    return r,states
def examples(split,seed):
    rng=random.Random(seed);out={k:[] for k in ROLES};cases=[]
    for attrs in GROUPS[split]:
        names=[f"{split[0]}{rng.randrange(10**8):08d}_{i}" for i in range(4)]
        table=n.facts((split,names,attrs),rng.randrange(2**31))
        questions=[n.qtext(x) for x in attrs]
        out["question"].append({"prompt":n.qp(table,names,[]),"target":questions[0],"options":questions,
                                "table":table,"names":names,"attrs":attrs})
        for secret in names:
            for attr,q in zip(attrs,questions):
                out["answer"].append({"prompt":n.ap(table[secret],q),"target":"YES" if table[secret][attr] else "NO","options":["YES","NO"]})
        cases.append((table,names,attrs,rng.choice(names)))
    return out,cases
def model_state(params):return {k:v.detach().clone() for k,v in params}
def restore(params,state):
    assert set(state)=={k for k,v in params}
    with torch.no_grad():
        for k,v in params:v.copy_(state[k])
    assert tensor_hash(model_state(params))==tensor_hash(state)
def suffix(tk,s):return tk(s+(tk.eos_token or ""),add_special_tokens=False,return_tensors="pt").input_ids
def supervised(tk,m,row):
    pre=n.prefix(tk,n.SYSTEM,row["prompt"],"TRAIN");s=suffix(tk,row["target"])
    ids=torch.cat([pre,s],1);labels=torch.cat([torch.full_like(pre,-100),s],1)
    return m(input_ids=ids,labels=labels,use_cache=False).loss
def scores(tk,m,row):
    pre=n.prefix(tk,n.SYSTEM,row["prompt"],"TRAIN")
    result=[]
    # Compare full candidate sequence likelihoods, not hard-coded answer selection.
    for candidate in row["options"]:
        s=suffix(tk,candidate);ids=torch.cat([pre,s],1)
        logits=m(input_ids=ids,use_cache=False).logits[:,pre.shape[1]-1:-1,:]
        result.append(F.log_softmax(logits.float(),-1).gather(-1,s.unsqueeze(-1)).mean())
    return torch.stack(result)
@torch.no_grad()
def peer_distribution(tk,m,row):
    m.eval()
    return (scores(tk,m,row)/0.7).softmax(-1).detach()
@torch.no_grad()
def probe(tk,m,rows):
    m.eval()
    return sum(float(supervised(tk,m,r)) for r in rows[:2])/min(2,len(rows))
def evaluate(tk,m,data):
    rows=[]
    for role in ROLES:
        for r in data[role]:
            g=n.generate(tk,m,n.SYSTEM,r["prompt"],"UNITY_"+role.upper(),"candidate",32 if role=="question" else 8)
            if role=="question":
                attr=n.parse(g["raw"],r["attrs"]);ok=attr is not None and n.informative(r["table"],r["names"],attr)
            else:ok=g["raw"].strip().upper()==r["target"]
            rows.append({"role":role,"prompt_sha":digest(r["prompt"].encode()),"raw":g["raw"],"target":r["target"],
                         "correct":bool(ok),"tokens":len(g["input_tokens"])+len(g["output_tokens"]),"cpu_ns":g["cpu_ns"]})
    return rows
def counts(rows):
    return {role:{"correct":sum(r["correct"] for r in rows if r["role"]==role),"total":sum(r["role"]==role for r in rows)} for role in ROLES}
def dialogue(tk,models,cases):
    records=[]
    for table,names,attrs,secret in cases:
        remaining=list(names);history=[];turns=[]
        for _ in range(2):
            q=n.generate(tk,models["question"],n.SYSTEM,n.qp(table,remaining,history),"UNITY_QUESTION","candidate",32)["raw"]
            attr=n.parse(q,attrs)
            if attr is None or not n.informative(table,remaining,attr):
                turns.append({"question":q,"valid":False});break
            answer=n.generate(tk,models["answer"],n.SYSTEM,n.ap(table[secret],q),"UNITY_ANSWER","candidate",8)["raw"].strip().upper()
            expected="YES" if table[secret][attr] else "NO"
            turns.append({"question":q,"answer":answer,"expected":expected,"valid":answer==expected})
            if answer!=expected:break
            remaining=[x for x in remaining if table[x][attr]==(answer=="YES")]
            history.append({"question":q,"verified_answer":answer})
            if len(remaining)==1:break
        records.append({"secret":secret,"remaining":remaining,"turns":turns,"resolved":remaining==[secret]})
    return records
def main(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    report,states=verify_archive(Path(args.r1a))
    parents={"question":states["question_only"],"answer":states["answer_only"]}
    assert tensor_hash(parents["question"])!=tensor_hash(parents["answer"])
    write(out/"r1a-audit.json",{"gates":report["gates"],"verified_checkpoints":15,"verified_events":15,
        "parent":report["parent"],"adaptive":report["arms"]["adaptive_joint"]["final"],"all_gates":True})
    print("R1A_AUDIT",json.dumps(report["gates"]),flush=True)
    models={};params={};tk=None
    for role in ROLES:
        t,m,p,_=n.load(SimpleNamespace(brain=args.brain,model=args.model,r14=args.r14),True)
        if tk is None:tk=t
        else:assert t.get_vocab()==tk.get_vocab()
        models[role]=m;params[role]=p;restore(p,parents[role])
    assert models["question"] is not models["answer"]
    assert not ({p.data_ptr() for p in models["question"].parameters()}&{p.data_ptr() for p in models["answer"].parameters()})
    # Independent model/optimizer storage, same frozen Qwen base lineage.
    train,_=examples("train",8201);dev,_=examples("dev",8202)
    ledger=[];outcomes={}
    def event(obj):
        obj["previous"]=ledger[-1]["sha256"] if ledger else None
        obj["sha256"]=digest(json.dumps(obj,sort_keys=True,allow_nan=False).encode());ledger.append(obj)
    for arm in ARMS:
        for role in ROLES:restore(params[role],parents[role])
        torch.manual_seed(8203);rng=random.Random(8204)
        opts={r:torch.optim.AdamW([p for _,p in params[r]],lr=1e-4) for r in ROLES}
        cycles=[];cpu=time.process_time_ns()
        for cycle in range(CYCLES):
            before={r:tensor_hash(model_state(params[r])) for r in ROLES}
            # Predict cross-role deficit before receiving messages. This is a
            # local authored policy, not a claim of executing original TACHYON.
            gaps={r:probe(tk,models[r],dev["answer" if r=="question" else "question"]) for r in ROLES}
            weights={r:0.5 for r in ROLES}
            if arm=="adaptive_exchange":
                winner=max(ROLES,key=lambda r:gaps[r])
                weights={r:(0.75 if r==winner else 0.25) for r in ROLES}
            event({"type":"forecast","arm":arm,"cycle":cycle,"gap":gaps,"transfer_weights":weights})
            for step in range(STEPS if arm!="frozen" else 0):
                own={r:rng.choice(train[r]) for r in ROLES}
                # Both distributions are emitted before either peer is updated.
                messages={r:peer_distribution(tk,models[r],own[r]) for r in ROLES}
                event({"type":"peer_message","arm":arm,"cycle":cycle,"step":step,
                       "source":{r:tensor_hash(model_state(params[r])) for r in ROLES},
                       "prompt":{r:digest(own[r]["prompt"].encode()) for r in ROLES},
                       "distribution":{r:messages[r].tolist() for r in ROLES}})
                for r in ROLES:
                    peer="answer" if r=="question" else "question"
                    m=models[r];m.train();opt=opts[r];opt.zero_grad(set_to_none=True)
                    ce=supervised(tk,m,own[r]);assert torch.isfinite(ce);ce.backward()
                    # Isolated arm computes the same peer-task forward but
                    # doesn't backpropagate it. Inverted control swaps options.
                    soft=messages[peer].flip(0) if arm=="inverted_exchange" else messages[peer]
                    pred=scores(tk,m,own[peer])/0.7
                    kl=F.kl_div(pred.log_softmax(-1),soft,reduction="sum")
                    assert torch.isfinite(kl)
                    if arm!="isolated":(weights[r]*kl).backward()
                    torch.nn.utils.clip_grad_norm_([p for _,p in params[r]],1.)
                    opt.step()
                    event({"type":"update","arm":arm,"cycle":cycle,"step":step,"role":r,
                           "ce":float(ce.detach()),"peer_kl":float(kl.detach()),"used_peer":arm!="isolated"})
            after={r:tensor_hash(model_state(params[r])) for r in ROLES}
            path=out/f"{arm}-cycle-{cycle+1}.pt"
            torch.save({"weights":{r:model_state(params[r]) for r in ROLES},"optimizers":{r:opts[r].state_dict() for r in ROLES}},path)
            saved=torch.load(path,map_location="cpu",weights_only=True)
            for r in ROLES:
                restore(params[r],saved["weights"][r]);opts[r].load_state_dict(saved["optimizers"][r])
                assert tensor_hash(model_state(params[r]))==after[r]
            c={"arm":arm,"cycle":cycle+1,"before":before,"after":after,
               "checkpoint_sha256":digest(path.read_bytes()),"reload_verified":True,"updates":0 if arm=="frozen" else 2*STEPS}
            cycles.append(c);event({"type":"checkpoint",**c});write(out/"ledger.json",ledger)
            print("R1B_CYCLE",json.dumps(c),flush=True)
        outcomes[arm]={"cycles":cycles,"final":after,"checkpoint":path.name,"cpu_ns":time.process_time_ns()-cpu,"updates":sum(c["updates"] for c in cycles)}
    seed=secrets.randbits(63);test,cases=examples("test",seed);retention,_=examples("retention",8206)
    write(out/"frozen-protocol.json",{"seed":seed,"groups":GROUPS,"arms":ARMS,"finals":{k:v["final"] for k,v in outcomes.items()},
          "same_owner_custody":True,"parent_report_sha256":digest((Path(args.r1a)/"report.json").read_bytes())})
    for arm,v in outcomes.items():
        state=torch.load(out/v["checkpoint"],map_location="cpu",weights_only=True)
        for r in ROLES:restore(params[r],state["weights"][r])
        v["test"]={r:evaluate(tk,models[r],test) for r in ROLES}
        v["retention"]={r:evaluate(tk,models[r],retention) for r in ROLES}
        v["counts"]={split:{r:counts(v[split][r]) for r in ROLES} for split in ("test","retention")}
        v["dialogue"]=dialogue(tk,models,cases)
        v["resolved"]=sum(x["resolved"] for x in v["dialogue"])
        assert all(tensor_hash(model_state(params[r]))==v["final"][r] for r in ROLES)
        print("R1B_SCORE",arm,json.dumps({"counts":v["counts"],"resolved":v["resolved"]}),flush=True)
    def score(arm,split,agent,role):return outcomes[arm]["counts"][split][agent][role]["correct"]
    def cross(arm):return score(arm,"test","question","answer")+score(arm,"test","answer","question")
    def primary(arm):return sum(score(arm,"test",r,r) for r in ROLES)
    gates={
      "both_weights_changed":all(outcomes["adaptive_exchange"]["final"][r]!=tensor_hash(parents[r]) for r in ROLES),
      "matched_updates":len({outcomes[k]["updates"] for k in ARMS if k!="frozen"})==1,
      "cross_transfer_beats_controls":cross("adaptive_exchange")>max(cross(k) for k in ("isolated","inverted_exchange","fixed_exchange")),
      "primary_beats_isolated":primary("adaptive_exchange")>=primary("isolated"),
      "dialogue_beats_isolated":outcomes["adaptive_exchange"]["resolved"]>outcomes["isolated"]["resolved"],
      "retention_each_network_and_role":all(score("adaptive_exchange","retention",r,t)>=score("frozen","retention",r,t) for r in ROLES for t in ROLES),
      "three_reload_cycles":all(len(v["cycles"])==3 and all(c["reload_verified"] for c in v["cycles"]) for v in outcomes.values()),
    }
    result={"version":"R1B","status":"SHADOW_PASS" if all(gates.values()) else "SHADOW_FAIL","gates":gates,
      "scientific_claim":"HOLD","gs_delta":0,"production_admission":False,"independent_custody":False,
      "parents":{r:tensor_hash(s) for r,s in parents.items()},"arms":outcomes,"seed":seed,
      "external_model_api_calls":0,"limitations":["two separately instantiated same-base LoRA networks, not original organ federation",
      "peer distributions over authored alternatives during training only; generation evaluated without them",
      "inverted control not random teacher","same runner and process; same-owner test seed and reload",
      "authored adaptive policy, not original TACHYON or BEATMAKER","equal updates not equal FLOPs"]}
    write(out/"report.json",result);write(out/"ledger.json",ledger)
    print("R1B_RESULT",json.dumps({"status":result["status"],"gates":gates,"scores":{k:{"cross":cross(k),"primary":primary(k),"resolved":v["resolved"]} for k,v in outcomes.items()}}),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("brain","model","r14","r1a","out"):p.add_argument("--"+k,required=True)
    main(p.parse_args())
