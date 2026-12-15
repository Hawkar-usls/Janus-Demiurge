"""R1.0-R1.3 shadow experiment. Synthetic held graphs and supplied catalog transfer."""
import argparse,hashlib,json,random,secrets,time
from pathlib import Path
import torch
from model import Planner,loss,decode
from oracle import solve,replay,tests
LEVELS=("R1.0","R1.1","R1.2","R1.3")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False),encoding="utf-8")
def random_case(rng,level,held=False):
    base=[f"b{i}" for i in range(3)]
    n=1 if level=="R1.0" else rng.randint(5,8) if held else rng.randint(3,6)
    recipes=[];names=base[:]
    for i in range(n):
        name=f"c{i}";children=rng.sample(names,min(len(names),rng.randint(1,3)))
        if i and level!="R1.0" and names[-1] not in children:children[-1]=names[-1]
        recipes.append({"name":name,"id":name,"yield":rng.randint(1,4),"mp":rng.randint(1,9),
                         "ingredients":{k:rng.randint(1,3) for k in children}})
        names.append(name)
    goals={names[-1]:rng.randint(1,5)}
    if level=="R1.3":goals[names[-2]]=rng.randint(1,5)
    stock={k:rng.randint(0,4) for k in names} if level in ("R1.2","R1.3") else {}
    return {"recipes":recipes,"goals":goals,"stock":stock,"prices":{k:rng.randint(1,9) for k in base},"level":level,"names":rng.sample(names,len(names))}
def catalog_case(catalog,name,rng,i):
    rs={r["name"]:r for r in catalog["recipes"]};seen=set();todo=[name];recipes=[]
    while todo:
        x=todo.pop()
        if x in seen:continue
        seen.add(x)
        if x in rs:recipes.append(rs[x]);todo.extend(rs[x]["ingredients"])
    names=sorted(seen);rng.shuffle(names)
    return {"recipes":recipes,"goals":{name:1+(i%3)},"stock":{},"prices":catalog["prices"],"level":"CATALOG_TRANSFER","names":names}
def batch(cases,labels=True):
    size=max(len(c["names"]) for c in cases);bs=len(cases)
    x=torch.zeros(bs,size,5);edges=torch.zeros(bs,size,size);mask=torch.zeros(bs,size,dtype=torch.bool);target=torch.zeros(bs,size,2)
    for i,c in enumerate(cases):
        names=c["names"];idx={n:j for j,n in enumerate(names)};rs={r["name"]:r for r in c["recipes"]}
        for name,j in idx.items():
            r=rs.get(name);x[i,j]=torch.tensor([float(r is not None),c["goals"].get(name,0),c["stock"].get(name,0),r["yield"] if r else 0,r["mp"] if r else 0])
            for k,q in (r["ingredients"].items() if r else []):edges[i,j,idx[k]]=q
        mask[i,:len(names)]=True
        if labels:
            plan=solve(c["recipes"],c["goals"],c["stock"],c["prices"])
            for k,j in idx.items():target[i,j]=torch.tensor([plan["clicks"].get(k,0),plan["buy"].get(k,0)])
    x[...,1:]=torch.log1p(x[...,1:])
    return x,edges,mask,target
@torch.no_grad()
def evaluate(model,cases):
    model.eval();rows=[]
    for start in range(0,len(cases),16):
        group=cases[start:start+16];x,e,m,y=batch(group);pred=decode(model(x,e,m))
        for i,c in enumerate(group):
            k=len(c["names"]);p=pred[i,:k];t=y[i,:k].long();eq=p==t
            plan=solve(c["recipes"],c["goals"],c["stock"],c["prices"])
            predicted_plan={**plan,"clicks":{name:int(p[j,0]) for j,name in enumerate(c["names"]) if name in plan["clicks"]},
                            "buy":{name:int(p[j,1]) for j,name in enumerate(c["names"]) if name in plan["buy"]}}
            # Oracle supplies order ONLY for post-inference feasibility audit.
            # Wrong-channel positive values count as errors, never corrected.
            wrong_channel=any(int(p[j,0]) and name not in plan["clicks"] or int(p[j,1]) and name not in plan["buy"] for j,name in enumerate(c["names"]))
            feasible=not wrong_channel and replay(c["recipes"],c["goals"],c["stock"],predicted_plan)
            rows.append({"level":c["level"],"case":c,"prediction":p.tolist(),"target":t.tolist(),
                         "exact":bool(eq.all()),"correct_cells":int(eq.sum()),"cells":eq.numel(),
                         "abs_error":int((p-t).abs().sum()),"feasible":feasible})
    return rows
def summarize(rows):
    return {level:{"exact":sum(r["exact"] for r in rr),"total":len(rr),"feasible":sum(r["feasible"] for r in rr),
                   "correct_cells":sum(r["correct_cells"] for r in rr),"cells":sum(r["cells"] for r in rr),
                   "mae":sum(r["abs_error"] for r in rr)/sum(r["cells"] for r in rr)}
            for level in (*LEVELS,"CATALOG_TRANSFER") if (rr:=[r for r in rows if r["level"]==level])}
def main(args):
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    catalog=json.loads(Path(args.catalog).read_text())
    unit=tests(catalog);write(out/"oracle-tests.json",unit);print("ORACLE",json.dumps(unit),flush=True)
    rng=random.Random(7100)
    train=[random_case(rng,l) for l in LEVELS for _ in range(256)]
    # Train only on synthetic graphs; supplied catalog remains transfer-only.
    write(out/"train.json",train)
    arms={}
    for seed in (7101,7102):
        for mode in ("untrained","isolated","graph"):
            torch.manual_seed(seed);model=Planner(exchange=mode!="isolated");opt=torch.optim.AdamW(model.parameters(),lr=.002)
            before={k:v.clone() for k,v in model.state_dict().items()}
            rng=random.Random(seed+100);trace=[]
            for step in range(320 if mode!="untrained" else 0):
                model.train();c=[rng.choice(train) for _ in range(16)]
                x,e,m,y=batch(c);opt.zero_grad(set_to_none=True)
                l=loss(model(x,e,m),y,m);assert torch.isfinite(l);l.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
                if (step+1)%80==0:trace.append({"step":step+1,"loss":float(l.detach())});print("TRAIN",seed,mode,trace[-1],flush=True)
            changed=any(not torch.equal(v,before[k]) for k,v in model.state_dict().items());assert changed==(mode!="untrained")
            tag=f"{seed}-{mode}";p=out/(tag+".pt")
            torch.save({"state":model.state_dict(),"exchange":mode!="isolated","seed":seed,"mode":mode},p)
            arms[tag]={"sha256":sha(p),"steps":320 if mode!="untrained" else 0,"weights_changed":changed,"trace":trace,
                       "parameters":sum(p.numel() for p in model.parameters())}
    # All models freeze before final held seed. No owner-independent custody.
    test_seed=secrets.randbits(63);rng=random.Random(test_seed)
    held=[random_case(rng,l,True) for l in LEVELS for _ in range(64)]
    held+=[catalog_case(catalog,r["name"],rng,i) for i,r in enumerate(catalog["recipes"])]
    write(out/"frozen-protocol.json",{"test_seed":test_seed,"arms":arms,"train_sha256":sha(out/"train.json"),
           "held_cases":held,"catalog_sha256":sha(Path(args.catalog)),"independent_custody":False})
    for tag,v in arms.items():
        p=out/(tag+".pt");assert sha(p)==v["sha256"];state=torch.load(p,weights_only=True,map_location="cpu")
        model=Planner(exchange=state["exchange"]);model.load_state_dict(state["state"],strict=True)
        rows=evaluate(model,held);v["metrics"]=summarize(rows);write(out/(tag+".json"),rows)
        print("EXAM",tag,json.dumps(v["metrics"]),flush=True)
    gates={}
    for seed in (7101,7102):
        g=arms[f"{seed}-graph"]["metrics"];i=arms[f"{seed}-isolated"]["metrics"];u=arms[f"{seed}-untrained"]["metrics"]
        for l in LEVELS:
            gates[f"{seed}-{l}"]=g[l]["exact"]>=48 and g[l]["exact"]>max(i[l]["exact"],u[l]["exact"])
    report={"version":"CRAFT_R1","status":"SHADOW_PASS" if all(gates.values()) else "SHADOW_FAIL","gates":gates,"arms":arms,
            "train_cases":len(train),"held_cases":len(held),"oracle":unit,"scientific_claim":"HOLD","gs_delta":0,"production_admission":False,
            "independent_custody":False,"external_model_api_calls":0,"limitations":["fresh small graph planner, not inherited JANUS neural core",
            "numeric structured output not native language","synthetic supervision, same-owner test","R1.4-R2.0 not learned in this experiment",
            "catalog prices unverified","one recipe per output only for oracle alternatives"]}
    write(out/"report.json",report);print("CRAFT_RESULT",json.dumps(report),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--catalog",required=True);p.add_argument("--out",required=True);main(p.parse_args())
