"""R1D recovery pilot: causal questions, itemwise retention, fail-closed admission."""
import argparse, collections, hashlib, json, math, random, time
from pathlib import Path
from types import SimpleNamespace
import torch
import akinator_semantic_inquiry as n
import intellectual_unity_r1b as b
import intellectual_unity_r1c as c
import unity_causal_fixture as f

ROLES=b.ROLES
ARMS=("frozen","isolated","joint")
STEPS=64
def write(p,x):b.write(p,x)
def sha(x):return b.digest(x)
def verify_r1c(root):
    report=json.loads((root/"report.json").read_text())
    assert report["version"]=="R1C" and report["status"]=="SHADOW_FAIL"
    assert not report["gates"]["retention_original_and_inherited"]
    prev=None
    for ev in json.loads((root/"ledger.json").read_text()):
        d=dict(ev);h=d.pop("sha256");assert d["previous"]==prev and sha(json.dumps(d,sort_keys=True,allow_nan=False).encode())==h;prev=h
    hist={}
    for arm,v in report["arms"].items():
        for cycle in v["cycles"]:
            p=root/f"{arm}-cycle-{cycle['cycle']}.pt"
            assert sha(p.read_bytes())==cycle["checkpoint_sha256"]
            s=torch.load(p,map_location="cpu",weights_only=True)["weights"]
            assert all(b.tensor_hash(s[r])==cycle["after"][r] for r in ROLES)
        hist[arm]={"summary":v["summary"],"dialogue":v["dialogue"],"retention":v["retention"]}
    return hist
def qp(table,remaining,history):
    # Public relation summaries, not a selected question or answer.
    counts={q:sum(table[h][q] for h in remaining) for q in next(iter(table.values()))}
    return n.qp(table,remaining,history)+" Relation counts among remaining candidates: "+json.dumps(counts)+". Prefer the most balanced nonconstant property; do not repeat verified questions."
def row(p,t):return {"prompt":p,"target":t}
def make_bank(fixtures):
    bank={r:[] for r in ROLES}
    for x in fixtures:
        table=x["table"];root=x["root"]
        for secret in table:
            rem=list(table);hist=[];attr=root
            for turn in range(3):
                if turn:
                    opts=f.best(table,rem);assert opts;attr=opts[0]
                q=n.qtext(attr);a=table[secret][attr];target="YES" if a else "NO"
                if turn:bank["question"].append(row(qp(table,rem,hist),q))
                bank["answer"].append(row(n.ap(table[secret],q),target))
                rem,status=f.update(table,rem,attr,a,"VERIFIED");assert status=="VERIFIED"
                hist.append({"question":q,"verified_answer":target})
                if len(rem)==1:break
            assert rem==[secret]
            bank["question"].append(row(n.gp(rem,hist),secret))
    return bank
def item_map(tk,m,rows,meter=None):
    rr=b.evaluate(tk,m,rows)
    if meter is not None:meter.append(sum(x["tokens"] for x in rr))
    return {x["role"]+":"+x["prompt_sha"]:x["correct"] for x in rr}
def main(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    diagnosis=verify_r1c(Path(args.r1c));write(out/"r1c-diagnosis.json",diagnosis)
    old,states,_=c.verify(Path(args.r1b))
    # Restore pre-R1B frozen role-specific states; rejected R1C states never become parents.
    parents=states["frozen"];models={};params={};tk=None
    for r in ROLES:
        t,m,p,_=n.load(SimpleNamespace(brain=args.brain,model=args.model,r14=args.r14),True)
        if tk is None:tk=t
        else:assert tk.get_vocab()==t.get_vocab()
        models[r]=m;params[r]=p;b.restore(p,parents[r])
    assert not ({p.data_ptr() for p in models["question"].parameters()}&{p.data_ptr() for p in models["answer"].parameters()})
    train=[f.fixture(s,"train") for s in range(140400,140496)]
    # Fresh fixture IDs and assignments relative to R1.4A, same held topology family.
    test=[f.fixture(s,"test") for s in range(141500,141564)]
    assert not {f.digest(x["topology"]) for x in train}&{f.digest(x["topology"]) for x in test}
    bank=make_bank(train);replay=c.replay_bank();retain,_=b.examples("retention",8206)
    historical,_=b.examples("test",int(old["seed"]))
    protected={}
    for parent in ("frozen","adaptive_exchange"):
        for r in ROLES:
            b.restore(params[r],states[parent][r])
            protected.setdefault(r,set()).update(k for k,v in item_map(tk,models[r],retain).items() if v)
            protected[r].update("historical:"+k for k,v in item_map(tk,models[r],historical).items() if v)
    protocol={"train_seeds":[x["seed"] for x in train],"test_seeds":[x["seed"] for x in test],
        "train_sha":f.digest(train),"test_sha":f.digest(test),"steps_per_role":STEPS,"arms":ARMS,
        "parent_hash":{r:b.tensor_hash(parents[r]) for r in ROLES},"protected_items":{r:sorted(x) for r,x in protected.items()},
        "criteria":{"paired_min":58,"paired_total":64,"native_dialogue_min":15,"native_dialogue_total":16,"zero_repeats":True,"retention_itemwise":True,"cost_ratio_max":1.10,"per_arm_cpu_ns_cap":7200000000000,"per_arm_token_cap":500000,"independent_ego_required":True},
        "scope":"same-owner synthetic fixture family, original R1C models; relation-count features are deterministic; not original TRIFORCE, VOICE or TACHYON runtime"}
    write(out/"protocol.json",protocol)
    results={};ledger=[];candidate=None
    def event(e):
        e["previous"]=ledger[-1]["sha256"] if ledger else None;e["sha256"]=sha(json.dumps(e,sort_keys=True,allow_nan=False).encode());ledger.append(e)
    for arm in ARMS:
        for r in ROLES:b.restore(params[r],parents[r])
        torch.manual_seed(1410);rng=random.Random(1411);start=time.process_time_ns();tokens=0;exchange=0
        opt={r:torch.optim.AdamW([p for _,p in params[r]],lr=8e-5) for r in ROLES}
        # Same primary and replay update schedule. The joint arm learns a verified
        # cross-role message when available, otherwise the same own-role replay.
        event({"type":"pretraining","arm":arm,"expected_pair_gain":"UNMEASURED","forecast_source":"NO_ORIGINAL_TACHYON"})
        for step in range(STEPS if arm!="frozen" else 0):
            own={r:rng.choice(bank[r]) for r in ROLES}
            old_rows={r:rng.choice(replay[r]) for r in ROLES}
            peer_rows={r:rng.choice(bank[r]) for r in ROLES}
            observed={}
            for r in ROLES:
                x=peer_rows[r];g=n.generate(tk,models[r],n.SYSTEM,x["prompt"],"TRAIN","candidate",32)
                tokens+=len(g["input_tokens"])+len(g["output_tokens"])
                observed[r]=g["raw"].strip()==x["target"]
                event({"type":"peer_training_message","arm":arm,"step":step,"role":r,"verified":observed[r],"raw":g["raw"],"prompt_sha":sha(x["prompt"].encode())})
            for r in ROLES:
                peer="answer" if r=="question" else "question"
                x=own[r];y=old_rows[r]
                # Alternate protected own replay and verified cross-role replay.
                if arm=="joint" and step%2==1 and observed[peer]:
                    y=peer_rows[peer];exchange+=1
                for item in (x,y):
                    tokens+=n.prefix(tk,n.SYSTEM,item["prompt"],"TRAIN").numel()+b.suffix(tk,item["target"]).numel()
                rec=c.protected_update(tk,models[r],params[r],opt[r],x,y,True)
                event({"type":"update","arm":arm,"role":r,"step":step,**rec})
            if step%16==15:print("R1D_TRAIN",arm,step+1,flush=True)
        train_cpu=time.process_time_ns()-start
        finals={r:b.tensor_hash(b.model_state(params[r])) for r in ROLES}
        # Freeze weights before evaluating any held-out case.
        event({"type":"weights_frozen","arm":arm,"hashes":finals})
        t0=time.process_time_ns();pairs=[];dialogs=[];repeats=0;uninformative=0
        def gen(r,p,limit=32):
            nonlocal tokens
            g=n.generate(tk,models[r],n.SYSTEM,p,"TRAIN","candidate",limit)
            tokens+=len(g["input_tokens"])+len(g["output_tokens"]);return g["raw"].strip()
        for fixture in test:
            table=fixture["table"];root=fixture["root"];pair=[]
            for a in (False,True):
                rem,status=f.update(table,list(table),root,a,"VERIFIED");assert status=="VERIFIED"
                hist=[{"question":n.qtext(root),"verified_answer":"YES" if a else "NO"}]
                q=gen("question",qp(table,rem,hist));attr=n.parse(q,list(next(iter(table.values()))))
                repeats+=int(attr==root);uninformative+=int(attr is None or f.gain(table,rem,attr)==0)
                pair.append({"answer":a,"raw":q,"property":attr,"correct":attr==fixture["branches"][str(a).lower()]["unique_best"]})
            pairs.append({"seed":fixture["seed"],"branches":pair,"both_correct":all(x["correct"] for x in pair)})
        for fixture in test[:16]:
            table=fixture["table"];root=fixture["root"];secret=random.Random(fixture["seed"]).choice(list(table))
            rem=list(table);hist=[];asked=set();turns=[]
            for turn in range(3):
                q=n.qtext(root) if turn==0 else gen("question",qp(table,rem,hist))
                attr=n.parse(q,list(next(iter(table.values()))))
                repeats+=int(attr in asked);uninformative+=int(attr is None or f.gain(table,rem,attr)==0)
                if attr is None or attr in asked or not f.gain(table,rem,attr):
                    turns.append({"q":q,"valid":False});break
                asked.add(attr);expected="YES" if table[secret][attr] else "NO"
                prediction=len([h for h in rem if table[h][attr]])/len(rem)
                event({"type":"forecast_precommit","arm":arm,"seed":fixture["seed"],"q":q,"partition_yes":prediction,"source":"mathematical_reference_not_TACHYON"})
                answer=gen("answer",n.ap(table[secret],q),8)
                turns.append({"q":q,"answer":answer,"expected":expected,"valid":answer==expected})
                if answer!=expected:break
                rem,status=f.update(table,rem,attr,answer=="YES","VERIFIED");assert status=="VERIFIED"
                hist.append({"question":q,"verified_answer":answer})
                if len(rem)==1:break
            guess=gen("question",n.gp(rem,hist),24)
            dialogs.append({"seed":fixture["seed"],"secret":secret,"remaining":rem,"guess":guess,"native_exact":rem==[secret] and guess==secret,"turns":turns})
        retained={};meter=[]
        for r in ROLES:
            m=item_map(tk,models[r],retain,meter);m.update({"historical:"+k:v for k,v in item_map(tk,models[r],historical,meter).items()})
            retained[r]={"protected":len(protected[r]),"lost":sorted(k for k in protected[r] if not m.get(k,False))}
        tokens+=sum(meter)
        assert all(b.tensor_hash(b.model_state(params[r]))==finals[r] for r in ROLES)
        results[arm]={"paired":sum(x["both_correct"] for x in pairs),"native_exact":sum(x["native_exact"] for x in dialogs),"repeats":repeats,
           "uninformative":uninformative,"retention":retained,"cpu_ns":train_cpu+time.process_time_ns()-t0,"tokens":tokens,"verified_cross_replay":exchange,"hashes":finals,"pairs":pairs,"dialogues":dialogs}
        print("R1D_SCORE",arm,json.dumps({k:v for k,v in results[arm].items() if k not in ("pairs","dialogues")}),flush=True)
        if arm=="joint":candidate={r:b.model_state(params[r]) for r in ROLES}
        write(out/"ledger.json",ledger)
    j=results["joint"];i=results["isolated"];z=results["frozen"]
    gates={"causal_90pct":j["paired"]>=58,"zero_repeats":j["repeats"]==0,"zero_uninformative":j["uninformative"]==0,
        "retention_itemwise":all(not x["lost"] for x in j["retention"].values()),
        "native_exact_90pct":j["native_exact"]>=15,"joint_beats_isolated_and_frozen":j["paired"]>max(i["paired"],z["paired"]) and j["native_exact"]>max(i["native_exact"],z["native_exact"]),
        "cost_comparable":j["cpu_ns"]<=1.10*i["cpu_ns"] and j["tokens"]<=1.10*i["tokens"] and all(v["cpu_ns"]<=protocol["criteria"]["per_arm_cpu_ns_cap"] and v["tokens"]<=protocol["criteria"]["per_arm_token_cap"] for v in (j,i)),
        "real_verified_exchange":j["verified_cross_replay"]>0,"both_weights_changed":all(j["hashes"][r]!=protocol["parent_hash"][r] for r in ROLES)}
    local_pass=all(gates.values())
    # Independent EGO attestation is not provided by this same-author experiment.
    # No candidate weights are published unless local evidence passes, and even
    # then they are quarantined; protected parent and HOME are never modified.
    if local_pass:torch.save({"weights":candidate,"quarantine":True},out/"quarantined-candidate.pt")
    for r in ROLES:b.restore(params[r],parents[r])
    report={"version":"R1D","status":"LOCAL_PASS_EGO_HOLD" if local_pass else "SHADOW_FAIL","gates":gates,"independent_ego":False,
        "production_admission":False,"scientific_claim":"HOLD","home":"HOLD","gs_delta":0,"candidate_saved_quarantine":local_pass,
        "parent_restored":True,"arms":results,"protocol":protocol,"paid_api_calls":0,
        "limits":["original TRIFORCE, VOICE, TACHYON, EGO not integrated; relation counts and exact native identifier are narrow proxies","same-owner fixture generation, same-process two LoRA models","cost is measured per-arm CPU and counted model tokens including retention; shared caps and 10% one-sided overhead gate; not exact FLOP equality or entire runner setup cost","training uses verified cross-role replay rather than free dialogue; root question supplied in complete dialogue"]}
    write(out/"report.json",report);write(out/"ledger.json",ledger)
    print("R1D_RESULT",json.dumps({"status":report["status"],"gates":gates,"candidate_saved":local_pass}),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("brain","model","r14","r1b","r1c","out"):p.add_argument("--"+k,required=True)
    main(p.parse_args())
