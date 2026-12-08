"""INTELLECTUAL UNITY R1A: bounded native adapter experiment, not full organism."""
import argparse, hashlib, json, random, secrets, time
from pathlib import Path
from types import SimpleNamespace
import torch
import akinator_semantic_inquiry as native

ARMS = ("frozen", "question_only", "answer_only", "fixed_joint", "adaptive_joint")
CYCLES, STEPS = 3, 16
ROLES = ("question", "answer")
# Disjoint property vocabularies; no final test examples in the curriculum.
GROUPS = {
 "train": [("is magnetic", "has a label"), ("is edible", "has a shell"), ("is luminous", "has a switch")],
 "dev": [("is hollow", "has a lid"), ("is elastic", "has a strap")],
 "test": [("is soluble", "has a hinge"), ("is porous", "has a valve"), ("is spherical", "has a seal"), ("is reflective", "has a handle")],
 "retention": [("has wings", "has fur"), ("has flowers", "has thorns")],
}
def h(b): return hashlib.sha256(b).hexdigest()
def write(p, value):
    p.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))
def samples(split, seed):
    rng=random.Random(seed); out={k:[] for k in ROLES}
    for i,attrs in enumerate(GROUPS[split]):
        names=[f"{split[0]}{rng.randrange(1000000):06d}_{j}" for j in range(4)]
        table=native.facts((split,names,attrs),rng.randrange(2**31))
        for secret in names:
            # Two possible questions are valid; verifier accepts either when informative.
            out["question"].append((native.qp(table,names,[]), native.qtext(attrs[0]),table,names,attrs))
            for a in attrs:
                out["answer"].append((native.ap(table[secret],native.qtext(a)), "YES" if table[secret][a] else "NO",None,None,None))
    return out

def main(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(8102)
    tk,m,_,_=native.load(SimpleNamespace(brain=args.brain,model=args.model,r14=args.r14),True)
    # R15 is a research candidate, not a production-admitted model.
    r15=Path(args.r15); report=json.loads((r15/"report.json").read_text())
    assert report["weights_changed"] and report["parent"]==native.PARENT
    m.delete_adapter("candidate")
    m.load_adapter(str(r15/"adapter/candidate"),adapter_name="candidate",is_trainable=True)
    m.set_adapter("candidate")
    params=[(n,p) for n,p in m.named_parameters() if p.requires_grad]
    assert params and all(".candidate." in n and "lora_" in n for n,p in params)
    def sha():
        z=hashlib.sha256()
        for n,p in params:
            z.update(n.encode());z.update(p.detach().cpu().contiguous().numpy().tobytes())
        return z.hexdigest()
    parent=sha();assert parent==report["candidate"],(parent,report["candidate"])
    initial={n:p.detach().clone() for n,p in params}
    def restore(state):
        assert set(state)==set(initial)
        with torch.no_grad():
            for n,p in params:p.copy_(state[n])
    def loss(row,role):
        prompt,target,*_=row
        prefix=native.prefix(tk,native.SYSTEM,prompt,"TRAIN")
        suffix=tk(target+(tk.eos_token or ""),add_special_tokens=False,return_tensors="pt").input_ids
        ids=torch.cat([prefix,suffix],1); labels=torch.cat([torch.full_like(prefix,-100),suffix],1)
        return m(input_ids=ids,labels=labels,use_cache=False).loss
    def probe(rows,role):
        m.eval()
        with torch.no_grad():
            return sum(float(loss(row,role)) for row in rows[:4])/min(4,len(rows))
    def evaluate(data):
        rows=[]
        for role in ROLES:
            # Deduplicate identical question prompts to avoid pseudo-replication.
            seen=set()
            for prompt,target,table,names,attrs in data[role]:
                if prompt in seen:continue
                seen.add(prompt)
                gen=native.generate(tk,m,native.SYSTEM,prompt,"UNITY_"+role.upper(),"candidate",32 if role=="question" else 8)
                if role=="question":
                    a=native.parse(gen["raw"],attrs);ok=a is not None and native.informative(table,names,a)
                else:ok=gen["raw"].strip().upper()==target
                rows.append({"role":role,"prompt_sha":h(prompt.encode()),"raw":gen["raw"],"target":target,
                             "correct":bool(ok),"tokens":len(gen["input_tokens"])+len(gen["output_tokens"]),"cpu_ns":gen["cpu_ns"]})
        return rows
    train=samples("train",8103);dev=samples("dev",8104)
    outcomes={}; events=[]
    for arm in ARMS:
        restore(initial);assert sha()==parent
        torch.manual_seed(8102); rng=random.Random(8105)
        opt=torch.optim.AdamW([p for _,p in params],lr=1e-4)
        cycles=[];start=time.process_time_ns()
        for cycle in range(CYCLES):
            before=sha(); gaps={role:probe(dev[role],role) for role in ROLES}
            # The selector is authored experimental code, not native self-generated goals.
            chosen=max(ROLES,key=lambda role:gaps[role])
            order=[]
            for step in range(STEPS if arm!="frozen" else 0):
                if arm=="adaptive_joint": role=chosen
                elif arm=="fixed_joint": role=ROLES[step%2]
                else:role=arm.removesuffix("_only")
                row=rng.choice(train[role]);m.train();opt.zero_grad(set_to_none=True)
                l=loss(row,role);assert torch.isfinite(l);l.backward()
                torch.nn.utils.clip_grad_norm_([p for _,p in params],1.0);opt.step()
                order.append({"role":role,"loss":float(l.detach())})
            after=sha()
            # Persist exact adapter and optimizer state; verify same-process reload.
            checkpoint=out/f"{arm}-cycle-{cycle+1}.pt"
            torch.save({"weights":{n:p.detach().clone() for n,p in params},"optimizer":opt.state_dict()},checkpoint)
            state=torch.load(checkpoint,weights_only=True)
            restore(initial);restore(state["weights"]);opt.load_state_dict(state["optimizer"]);assert sha()==after
            e={"arm":arm,"cycle":cycle+1,"parent":before,"child":after,"dev_loss_before":gaps,"selected_role":chosen if arm=="adaptive_joint" else None,
               "updates":order,"checkpoint_sha256":h(checkpoint.read_bytes()),"reload_verified":True}
            e["previous_event"]=events[-1]["sha256"] if events else None
            e["sha256"]=h(json.dumps(e,sort_keys=True).encode());events.append(e);cycles.append(e)
        outcomes[arm]={"cycles":cycles,"final":sha(),"cpu_ns":time.process_time_ns()-start,
                       "checkpoint":str(checkpoint),"updates":sum(len(c["updates"]) for c in cycles)}
    # No test feedback enters any arm: new seed drawn after ALL checkpoints freeze.
    seed=secrets.randbits(63);test=samples("test",seed);retention=samples("retention",8106)
    write(out/"frozen_protocol.json",{"seed":seed,"arms":ARMS,"groups":GROUPS,"cycles":CYCLES,"steps":STEPS,"parent":parent,"r15_candidate_gate":report.get("candidate_gate"),"checkpoint_digests":{a:v["final"] for a,v in outcomes.items()}})
    for arm,v in outcomes.items():
        state=torch.load(v["checkpoint"],weights_only=True);restore(state["weights"]);assert sha()==v["final"]
        v["test"]=evaluate(test);v["retention"]=evaluate(retention)
        v["counts"]={split:{role:{"correct":sum(x["correct"] for x in v[split] if x["role"]==role),"total":sum(x["role"]==role for x in v[split])} for role in ROLES} for split in ("test","retention")}
        print("UNITY",arm,json.dumps(v["counts"]),flush=True)
    def score(a,split,role):return outcomes[a]["counts"][split][role]["correct"]
    gates={
      "adaptive_weights_changed":outcomes["adaptive_joint"]["final"]!=parent,
      "equal_update_budget":len({outcomes[a]["updates"] for a in ARMS if a!="frozen"})==1,
      "adaptive_beats_fixed_total":sum(score("adaptive_joint","test",r) for r in ROLES)>sum(score("fixed_joint","test",r) for r in ROLES),
      "beats_frozen_each_role":all(score("adaptive_joint","test",r)>score("frozen","test",r) for r in ROLES),
      "beats_single_role_controls":all(score("adaptive_joint","test",r)>=max(score(a,"test",r) for a in ("question_only","answer_only")) for r in ROLES),
      "retention":all(score("adaptive_joint","retention",r)>=score("frozen","retention",r) for r in ROLES),
      "three_reload_cycles":all(len(v["cycles"])==CYCLES and all(c["reload_verified"] for c in v["cycles"]) for v in outcomes.values()),
    }
    write(out/"ledger.json",events)
    write(out/"report.json",{"experiment":"INTELLECTUAL_UNITY_R1A","status":"SHADOW_PASS" if all(gates.values()) else "SHADOW_FAIL",
        "scientific_claim":"HOLD","gates":gates,"arms":outcomes,"parent":parent,"seed":seed,"r15_candidate_gate":report.get("candidate_gate"),
        "limitations":["authored curriculum selector","single shared inherited LoRA; not real multi-organ integration","same-process reload only","small synthetic test; no independent custody or EGO/SNAP runtime","equal updates not identical FLOPs"],"external_api_calls":0,"production_admission":False,"gs_delta":0})
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("brain","model","r14","r15","out"):p.add_argument("--"+k,required=True)
    main(p.parse_args())
