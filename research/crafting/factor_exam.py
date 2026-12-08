"""R1.1 factorization: exact historical retention, new held tests and matched controls."""
import argparse,hashlib,json,random,secrets,math
from pathlib import Path
import torch
from factor_model import Factor,Numeric,load_controller,objective,pack
from recursive_env import initialize,encode,advance,finished,score,teacher,craft_case,inquiry_case
from recursive_exam import rollout,metrics,tensor_hash,sha,write
from exam import LEVELS,catalog_case
MODES=("separate","shared_reset","shared")
STEPS=240
NUM_STEPS=600
def audit(root):
    r=json.loads((root/"report.json").read_text());f=json.loads((root/"frozen-protocol.json").read_text())
    assert r["version"]=="RECURSIVE_R1" and r["status"]=="SHADOW_FAIL"
    states={}
    for tag,v in r["arms"].items():
        p=root/(tag+".pt");assert sha(p)==v["sha256"]
        ck=torch.load(p,weights_only=True,map_location="cpu")
        states[tag]=ck["state"]
    assert len(states)==10 and r["arms"]["7102-joint_memory"]["metrics"]["inquiry"]["exact"]==76
    return r,f,states
def arithmetic(rng,n):
    xs=[];ys=[]
    for _ in range(n):
        craft=rng.random()<.7;y=rng.randint(1,32) if craft else 1
        q=rng.randint(0,32) if rng.random()<.7 else rng.randint(0,320)
        stock=rng.randint(0,40);d=stock+q*y-rng.randrange(y) if q else rng.randint(0,stock)
        xs.append([float(craft),math.log1p(d),math.log1p(stock),math.log1p(y if craft else 0),math.log1p(rng.randint(0,60) if craft else 0)])
        ys.append(q)
    return torch.tensor(xs),torch.tensor(ys)
@torch.no_grad()
def play(model,domain,case,protected=False,reset=False):
    # Protected path calls the original immutable inquiry policy exactly.
    if domain=="inquiry" and protected:return rollout(model.inquiry,domain,case)
    s=initialize(domain,case);memory=torch.zeros(1,128);trace=[]
    limit=len(case["names"]) if domain=="craft" else case["arity"]+1
    for t in range(limit):
        if finished(s):break
        if reset:memory=torch.cat([memory[:,:64],torch.zeros_like(memory[:,64:])],-1)
        logits,q,f,memory,_=model(*pack([encode(s)]),memory)
        i=int(logits[0].argmax());qty=int(torch.expm1(q[0,i]).clamp(0,10**7).round())
        forecast=float(f[0,i,0]);prob=float(f[0,i,1].sigmoid())
        future,y=advance(s,i,qty)
        trace.append({"action_index":i,"quantity":qty,"forecast":forecast,"observed":future,"answer_probability":prob,"answer_observed":y,
            "is_question":domain=="inquiry" and s["actions"][-1][0]=="ask",
            "state_hash":hashlib.sha256(json.dumps(s["actions"],sort_keys=True).encode()).hexdigest()})
    return {"domain":domain,"level":case.get("level",f"arity_{case.get('arity')}"),"case":case,"actions":s["actions"],"trace":trace,**score(s)}
def main(args):
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    root=Path(args.parent);out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    prev,protocol,states=audit(root);historical=protocol["held"]
    catalog=json.loads(Path(args.catalog).read_text())
    rng=random.Random(9100)
    # Train-only trajectories: gradually introduce longer dependency chains.
    short=[teacher("craft",craft_case(rng,"R1.0")) for _ in range(192)]
    long=[teacher("craft",craft_case(rng,l)) for l in LEVELS[1:] for _ in range(128)]
    inquiry=[teacher("inquiry",inquiry_case(rng)) for _ in range(384)]
    write(out/"curriculum.json",{"short":short,"long":long,"inquiry":inquiry})
    arms={};parents={};numeric_receipts={}
    for seed in (7101,7102):
        craft=states[f"{seed}-craft_only"];inq=states[f"{seed}-joint_memory"]
        parents[str(seed)]={"craft":tensor_hash(craft),"inquiry":tensor_hash(inq)}
        original=load_controller(inq)
        hist=[rollout(original,d,c) for d,c in historical if d=="inquiry"]
        expected=prev["arms"][f"{seed}-joint_memory"]["metrics"]["inquiry"]["exact"]
        assert sum(x["exact"] for x in hist)==expected
        print("PARENT_RETENTION",seed,expected,flush=True)
        # Train dedicated numerical submodule; same frozen instance copied to all controls.
        torch.manual_seed(seed+900);arng=random.Random(seed+901);num=Numeric();opt=torch.optim.AdamW(num.parameters(),lr=.003)
        n_before=tensor_hash(num.state_dict());losses=[]
        for step in range(NUM_STEPS):
            x,y=arithmetic(arng,128);opt.zero_grad(set_to_none=True);l=num.objective(x,y);assert torch.isfinite(l);l.backward();opt.step()
            if (step+1)%150==0:losses.append(float(l.detach()));print("NUMERIC_TRAIN",seed,step+1,losses[-1],flush=True)
        n_state={k:v.detach().clone() for k,v in num.state_dict().items()}
        assert tensor_hash(n_state)!=n_before
        np=out/f"{seed}-numeric.pt";torch.save(n_state,np)
        numeric_receipts[str(seed)]={"sha256":sha(np),"tensor_hash":tensor_hash(n_state),"updates":NUM_STEPS,"losses":losses}
        for mode in MODES:
            torch.manual_seed(seed+902);rng=random.Random(seed+903)
            model=Factor(craft,inq,n_state,mode);params=[p for p in model.parameters() if p.requires_grad]
            opt=torch.optim.AdamW(params,lr=.0015);before=tensor_hash(model.state_dict());losses=[]
            for step in range(STEPS):
                c=rng.choices(short,k=2) if step<STEPS//3 else [rng.choice(short),rng.choice(long)] if step<2*STEPS//3 else rng.choices(long,k=2)
                eps=c+rng.choices(inquiry,k=2);rng.shuffle(eps)
                opt.zero_grad(set_to_none=True);l=objective(model,eps);assert torch.isfinite(l);l.backward()
                torch.nn.utils.clip_grad_norm_(params,1.);opt.step()
                if (step+1)%60==0:losses.append(float(l.detach()));print("FACTOR_TRAIN",seed,mode,step+1,losses[-1],flush=True)
            assert tensor_hash(model.craft.state_dict())==parents[str(seed)]["craft"]
            assert tensor_hash(model.inquiry.state_dict())==parents[str(seed)]["inquiry"]
            assert tensor_hash(model.numeric.state_dict())==numeric_receipts[str(seed)]["tensor_hash"]
            assert tensor_hash(model.state_dict())!=before
            tag=f"{seed}-{mode}";p=out/(tag+".pt");torch.save({"state":model.state_dict(),"mode":mode},p)
            arms[tag]={"sha256":sha(p),"updates":STEPS,"losses":losses,"trainable_parameters":sum(p.numel() for p in params),
                "parents_exact":True,"numeric_exact":True}
    seed=secrets.randbits(63);rng=random.Random(seed)
    fresh=[("craft",craft_case(rng,l,True)) for l in LEVELS for _ in range(24)]
    fresh += [("inquiry",inquiry_case(rng,True)) for _ in range(96)]
    fresh += [("craft",catalog_case(catalog,r["name"],rng,i)) for i,r in enumerate(catalog["recipes"])]
    write(out/"frozen-protocol.json",{"test_seed":seed,"fresh":fresh,"arms":arms,"numeric":numeric_receipts,
          "parent_protocol_sha256":sha(root/"frozen-protocol.json"),"curriculum_sha256":sha(out/"curriculum.json")})
    # Evaluate arithmetic independently on fresh random local transitions.
    for s,v in numeric_receipts.items():
        p=out/f"{s}-numeric.pt";assert sha(p)==v["sha256"];m=Numeric();m.load_state_dict(torch.load(p,weights_only=True));m.eval()
        x,y=arithmetic(random.Random(seed),2048)
        with torch.no_grad():pred=torch.expm1(m.decode(x)).round().long()
        v["test"]={"exact":int((pred==y).sum()),"total":len(y),"mae":float((pred-y).abs().float().mean()),
          "small_exact":int(((pred==y)&(y<=32)).sum()),"small_total":int((y<=32).sum())}
    baselines={}
    for s in (7101,7102):
        craft=states[f"{s}-craft_only"];inq=states[f"{s}-joint_memory"]
        c=load_controller(craft);i=load_controller(inq)
        baselines[str(s)]=metrics([rollout(c if d=="craft" else i,d,k) for d,k in fresh])
    for tag,v in arms.items():
        s=int(tag.split("-")[0]);p=out/(tag+".pt");assert sha(p)==v["sha256"];ck=torch.load(p,weights_only=True,map_location="cpu")
        nstate=torch.load(out/f"{s}-numeric.pt",weights_only=True)
        model=Factor(states[f"{s}-craft_only"],states[f"{s}-joint_memory"],nstate,ck["mode"]);model.load_state_dict(ck["state"],strict=True);model.eval()
        for label,cases in (("historical",historical),("fresh",fresh)):
            rows=[play(model,d,k) for d,k in cases];v[label]=metrics(rows);write(out/f"{tag}-{label}.json",rows)
            if label=="historical":
                protected=[play(model,d,k,protected=True) for d,k in cases if d=="inquiry"]
                v["protected_retention"]=metrics(protected)["inquiry"]
                assert v["protected_retention"]["exact"]==prev["arms"][f"{s}-joint_memory"]["metrics"]["inquiry"]["exact"]
            if label=="fresh" and ck["mode"]=="shared":
                reset=[play(model,d,k,reset=True) for d,k in cases];v["ablation"]=metrics(reset);write(out/f"{tag}-reset.json",reset)
        print("FACTOR_SCORE",tag,json.dumps({k:v[k] for k in ("historical","fresh","protected_retention")}),flush=True)
    gates={}
    for s in (7101,7102):
        a=arms[f"{s}-shared"];b=arms[f"{s}-separate"];r=arms[f"{s}-shared_reset"];base=baselines[str(s)]
        old=prev["arms"][f"{s}-joint_memory"]["metrics"]["inquiry"]["exact"]
        def q(v,d):return v["fresh"][d]["exact"]
        gates[f"{s}-historical_retention"]=a["historical"]["inquiry"]["exact"]>=old
        gates[f"{s}-fresh_inquiry"]=q(a,"inquiry")>=base["inquiry"]["exact"]
        gates[f"{s}-recursive_craft"]=q(a,"R1.1")>=12 and q(a,"craft")>=base["craft"]["exact"]
        gates[f"{s}-shared_advantage"]=all(q(a,d)>=q(b,d) for d in ("craft","inquiry")) and any(q(a,d)>q(b,d) for d in ("craft","inquiry"))
        gates[f"{s}-memory_advantage"]=all(q(a,d)>=max(q(r,d),a["ablation"][d]["exact"]) for d in ("craft","inquiry")) and any(q(a,d)>max(q(r,d),a["ablation"][d]["exact"]) for d in ("craft","inquiry"))
        gates[f"{s}-numeric"]=numeric_receipts[str(s)]["test"]["exact"]>=1536
    result={"version":"RECURSIVE_FACTORIZATION_R1.1","status":"SHADOW_PASS" if all(gates.values()) else "SHADOW_FAIL","gates":gates,
      "scientific_claim":"HOLD","gs_delta":0,"production_admission":False,"external_model_api_calls":0,"arms":arms,"parents":parents,
      "numeric":numeric_receipts,"baselines_fresh":baselines,"held_cases":len(fresh),"historical_cases":len(historical),
      "limitations":["original TRIFORCE not integrated; structured inquiry only","protected bypass preserves inquiry but does not establish shared competence",
      "shared versus separate differs in parameter count; matched data and updates not FLOPs","numeric head supervised, bounded 0-256 exact classes plus learned overflow regression",
      "historical retention is not independent test; fresh same-owner synthetic exam","explicit environment identity, not learned routing"]}
    write(out/"report.json",result)
    print("FACTOR_RESULT",json.dumps({"status":result["status"],"gates":gates,"numeric":numeric_receipts,"baselines_fresh":baselines}),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("parent","catalog","out"):p.add_argument("--"+k,required=True)
    main(p.parse_args())
