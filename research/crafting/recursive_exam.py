"""R1 cross-domain recursive control, two seeds, offline CPU."""
import argparse,hashlib,json,random,secrets,time,math
from pathlib import Path
import torch
from recursive_env import craft_case,inquiry_case,initialize,encode,advance,finished,teacher,score
from recursive_model import Controller,pack,trajectory_loss
from exam import LEVELS,catalog_case,evaluate,summarize,random_case
from model import Planner

MODES=("untrained","craft_only","inquiry_only","joint_reset","joint_memory")
STEPS=160
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False),encoding="utf-8")
def tensor_hash(s):
    h=hashlib.sha256()
    for k,v in s.items():h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def audit_craft(root):
    r=json.loads((root/"report.json").read_text());f=json.loads((root/"frozen-protocol.json").read_text())
    assert r["version"]=="CRAFT_R1" and r["status"]=="SHADOW_FAIL"
    states={}
    for tag,v in r["arms"].items():
        p=root/(tag+".pt");assert sha(p)==v["sha256"]
        states[tag]=torch.load(p,map_location="cpu",weights_only=True)["state"]
    return states,r,f
def audit_unity(root):
    r=json.loads((root/"report.json").read_text());events=json.loads((root/"ledger.json").read_text())
    assert r["version"]=="R1C" and r["status"]=="SHADOW_FAIL" and len(events)==132
    prev=None
    for ev in events:
        d=dict(ev);h=d.pop("sha256")
        assert d["previous"]==prev and hashlib.sha256(json.dumps(d,sort_keys=True,allow_nan=False).encode()).hexdigest()==h
        prev=h
    count=0
    for arm,v in r["arms"].items():
        for c in v["cycles"]:
            p=root/f"{arm}-cycle-{c['cycle']}.pt";assert sha(p)==c["checkpoint_sha256"]
            state=torch.load(p,map_location="cpu",weights_only=True)["weights"]
            for k,s in state.items():assert tensor_hash(s)==c["after"][k];count+=1
    return {"verified_events":len(events),"verified_tensor_states":count,"verified_checkpoints":12,
        "scope":"integrity audit only; no direct transfer of Qwen adapters into structured controller"}
@torch.no_grad()
def rollout(model,domain,case,reset=False):
    s=initialize(domain,case);memory=torch.zeros(1,64);trace=[]
    limit=len(case["names"]) if domain=="craft" else case["arity"]+1
    for t in range(limit):
        if finished(s):break
        logits,q,f,memory=model(*pack([encode(s)]),torch.zeros_like(memory) if reset else memory)
        i=int(logits[0].argmax());qty=int(torch.expm1(q[0,i]).clamp(0,10**7).round())
        forecast=float(f[0,i,0]);prob=float(f[0,i,1].sigmoid())
        future,y=advance(s,i,qty);trace.append({"action_index":i,"quantity":qty,"forecast":forecast,"observed":future,
             "answer_probability":prob,"answer_observed":y,"is_question":domain=="inquiry" and s["actions"][-1][0]=="ask",
             "state_hash":hashlib.sha256(json.dumps(s["actions"],sort_keys=True).encode()).hexdigest()})
    return {"domain":domain,"level":case.get("level",f"arity_{case.get('arity')}"),"case":case,
            "actions":s["actions"],"trace":trace,**score(s)}
def metrics(rows):
    groups=sorted({r["level"] for r in rows})
    out={}
    for key in ["craft","inquiry"]+groups:
        rr=[r for r in rows if r["domain"]==key or r["level"]==key]
        tt=[t for r in rr for t in r["trace"]];qq=[t for t in tt if t["is_question"]]
        out[key]={"exact":sum(r["exact"] for r in rr),"total":len(rr),"failed":sum(r["failed"] for r in rr),
                  "forecast_mae_log":sum(abs(t["forecast"]-t["observed"]) for t in tt)/max(1,len(tt)),
                  "forecast_questions":len(qq),"answer_brier":sum((t["answer_probability"]-t["answer_observed"])**2 for t in qq)/len(qq) if qq else None}
    return out
def main(args):
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    parents,prev,protocol=audit_craft(Path(args.craft));unity=audit_unity(Path(args.unity))
    cat=json.loads(Path(args.catalog).read_text())
    assert sha(Path(args.catalog))==protocol["catalog_sha256"]
    write(out/"lineage.json",{"craft_checkpoints":len(parents),"unity":unity,
         "craft_parent_hashes":{str(s):tensor_hash(parents[f"{s}-graph"]) for s in (7101,7102)}})
    print("LINEAGE",json.dumps(unity),flush=True)
    rng=random.Random(8500)
    craft=[teacher("craft",craft_case(rng,l)) for l in LEVELS for _ in range(96)]
    inquiry=[teacher("inquiry",inquiry_case(rng)) for _ in range(384)]
    write(out/"curriculum.json",{"craft":craft,"inquiry":inquiry})
    arms={}
    for seed in (7101,7102):
        parent=parents[f"{seed}-graph"];initial=tensor_hash(parent)
        for mode in MODES:
            torch.manual_seed(seed+3000);rng=random.Random(seed+4000)
            model=Controller(parent,memory=mode!="joint_reset")
            params=[p for p in model.parameters() if p.requires_grad]
            opt=torch.optim.AdamW(params,lr=.0015);before=tensor_hash(model.state_dict());trace=[]
            for step in range(0 if mode=="untrained" else STEPS):
                if mode=="craft_only":episodes=rng.choices(craft,k=4)
                elif mode=="inquiry_only":episodes=rng.choices(inquiry,k=4)
                else:episodes=rng.choices(craft,k=2)+rng.choices(inquiry,k=2);rng.shuffle(episodes)
                model.train();opt.zero_grad(set_to_none=True);l=trajectory_loss(model,episodes);assert torch.isfinite(l)
                l.backward();torch.nn.utils.clip_grad_norm_(params,1.);opt.step()
                if (step+1)%40==0:trace.append(float(l.detach()));print("RECURSIVE_TRAIN",seed,mode,step+1,trace[-1],flush=True)
            assert tensor_hash(model.core.state_dict())==initial
            changed=tensor_hash(model.state_dict())!=before;assert changed==(mode!="untrained")
            tag=f"{seed}-{mode}";p=out/(tag+".pt")
            torch.save({"state":model.state_dict(),"memory":model.memory,"seed":seed},p)
            arms[tag]={"sha256":sha(p),"weights_changed":changed,"parent_exact":True,
                       "updates":0 if mode=="untrained" else STEPS,"trainable_parameters":sum(p.numel() for p in params),"loss_trace":trace}
    test_seed=secrets.randbits(63);rng=random.Random(test_seed)
    held=[("craft",craft_case(rng,l,True)) for l in LEVELS for _ in range(24)]
    held += [("inquiry",inquiry_case(rng,True)) for _ in range(96)]
    held += [("craft",catalog_case(cat,r["name"],rng,i)) for i,r in enumerate(cat["recipes"])]
    write(out/"frozen-protocol.json",{"test_seed":test_seed,"arms":arms,"held":held,"curriculum_sha256":sha(out/"curriculum.json")})
    for tag,v in arms.items():
        seed=int(tag.split("-")[0]);p=out/(tag+".pt");assert sha(p)==v["sha256"]
        ck=torch.load(p,weights_only=True,map_location="cpu");model=Controller(parents[f"{seed}-graph"],ck["memory"]);model.load_state_dict(ck["state"],strict=True);model.eval()
        rows=[rollout(model,d,c) for d,c in held];v["metrics"]=metrics(rows);write(out/(tag+".json"),rows)
        if tag.endswith("joint_memory"):
            reset=[rollout(model,d,c,True) for d,c in held];v["reset_metrics"]=metrics(reset);write(out/(tag+"-reset.json"),reset)
        print("RECURSIVE_SCORE",tag,json.dumps(v["metrics"]),flush=True)
    # Parent direct graph model evaluated on exactly the new craft tasks.
    direct={}
    for seed in (7101,7102):
        m=Planner();m.load_state_dict(parents[f"{seed}-graph"]);rr=evaluate(m,[c for d,c in held if d=="craft"])
        direct[str(seed)]=summarize(rr)
    gates={}
    for seed in (7101,7102):
        a={m:arms[f"{seed}-{m}"] for m in MODES};j=a["joint_memory"]["metrics"]
        def val(m,d):return a[m]["metrics"][d]["exact"]
        gates[f"{seed}-craft_recursion"]=j["R1.1"]["exact"]>=12 and j["R1.1"]["exact"]>direct[str(seed)]["R1.1"]["exact"]
        gates[f"{seed}-inquiry_composition"]=j["inquiry"]["exact"]>=48 and j["arity_4"]["exact"]>0
        gates[f"{seed}-memory_both"]=all(j[d]["exact"]>max(val("joint_reset",d),a["joint_memory"]["reset_metrics"][d]["exact"]) for d in ("craft","inquiry"))
        gates[f"{seed}-cross_transfer"]=val("craft_only","inquiry")>val("untrained","inquiry") and val("inquiry_only","craft")>val("untrained","craft")
        gates[f"{seed}-joint_not_worse"]=j["craft"]["exact"]>=val("craft_only","craft") and j["inquiry"]["exact"]>=val("inquiry_only","inquiry")
    report={"version":"RECURSIVE_R1","status":"SHADOW_PASS" if all(gates.values()) else "SHADOW_FAIL","gates":gates,
       "scientific_claim":"HOLD","production_admission":False,"gs_delta":0,"external_model_api_calls":0,
       "arms":arms,"direct_parent":direct,"held_cases":len(held),"training_trajectories":len(craft)+len(inquiry),
       "limitations":["structured simulated inquiry peer, not native R1C language agent",
       "original TRIFORCE not integrated","same-owner synthetic custody","teacher-forced supervised trajectories, rollout not corrected",
       "frozen CRAFT parent; no direct Qwen adapter transfer","equal optimizer steps, not FLOPs or per-domain exposure",
       "forecast diagnostic; no original TACHYON runtime"]}
    write(out/"report.json",report);print("RECURSIVE_RESULT",json.dumps({"status":report["status"],"gates":gates,"direct_parent":direct}),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("craft","unity","catalog","out"):p.add_argument("--"+k,required=True)
    main(p.parse_args())
