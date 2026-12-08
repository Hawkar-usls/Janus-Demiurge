"""R1.2: two seeds, arithmetic transition controls, inherited active inquiry route."""
import argparse,hashlib,json,random,secrets,math
from pathlib import Path
import torch
from digit_arithmetic import DigitCell,DecimalEngine,ArithmeticErrorLearned,elementary
from factor_model import Factor
from factor_exam import play
from recursive_env import initialize,encode,advance,finished,score,craft_case,inquiry_case
from recursive_model import pack
from recursive_exam import sha,write,tensor_hash,metrics
from exam import LEVELS,catalog_case
STEPS=1200
MODES=("untrained","shuffled","learned")
PARENTS={7101:"7101-separate",7102:"7102-shared"}

def audit(root):
    r=json.loads((root/"report.json").read_text());f=json.loads((root/"frozen-protocol.json").read_text())
    assert r["version"]=="RECURSIVE_FACTORIZATION_R1.1" and r["status"]=="SHADOW_FAIL"
    states={}
    for tag,v in r["arms"].items():
        p=root/(tag+".pt");assert sha(p)==v["sha256"]
        states[tag]=torch.load(p,weights_only=True,map_location="cpu")
    for seed,v in r["numeric"].items():
        p=root/(seed+"-numeric.pt");assert sha(p)==v["sha256"]
        assert tensor_hash(torch.load(p,weights_only=True,map_location="cpu"))==v["tensor_hash"]
    assert len(states)==6
    return r,f,states

def restore(ck):
    state=ck["state"]
    def section(k):return {n[len(k)+1:]:v for n,v in state.items() if n.startswith(k+".")}
    m=Factor(section("craft"),section("inquiry"),section("numeric"),ck["mode"])
    m.load_state_dict(state,strict=True);m.requires_grad_(False);m.eval()
    assert tensor_hash(m.state_dict())==tensor_hash(state)
    return m

def quantity_reference(d,s,y):
    return (max(0,d-s)+y-1)//y

def arithmetic_cases(seed):
    rng=random.Random(seed);rows=[]
    for name,lo,hi in (("small",0,32),("medium",33,320),("large",321,10**6),("long",10**6+1,10**12)):
        for j in range(512):
            q=rng.randint(lo,hi);y=rng.randint(1,32) if j%2==0 else rng.randint(33,999)
            s=rng.randint(0,10**6 if name in ("large","long") else 40)
            d=s+q*y-rng.randrange(y) if q else rng.randint(0,s)
            assert quantity_reference(d,s,y)==q
            rows.append({"range":name,"demand":d,"stock":s,"yield":y,"target":q})
    return rows

@torch.no_grad()
def arithmetic_eval(engine,parent,cases):
    rows=[]
    for c in cases:
        d,s,y=c["demand"],c["stock"],c["yield"];pred=None
        try:
            if engine is None:
                x=torch.tensor([[1.,math.log1p(d),math.log1p(s),math.log1p(y),0.]])
                pred=int(torch.expm1(parent.numeric.decode(x)).clamp(0,10**15).round().item())
            else:pred=engine.quantity(d,s,y)
        except ArithmeticErrorLearned:pass
        rows.append({**c,"prediction":pred,"exact":pred==c["target"]})
    return rows

def arith_summary(rows):
    return {k:{"exact":sum(r["exact"] for r in rr),"total":len(rr),"invalid":sum(r["prediction"] is None for r in rr)}
        for k in ("small","medium","large","long","all") if (rr:=[r for r in rows if k=="all" or r["range"]==k])}

@torch.no_grad()
def craft_play(model,case,engine=None,diagnostic=False):
    s=initialize("craft",case);memory=torch.zeros(1,128);trace=[]
    for t in range(len(case["names"])):
        if finished(s):break
        logits,q,f,memory,_=model(*pack([encode(s)]),memory)
        i=int(logits[0].argmax());n=s["names"][i];r=s["rs"].get(n)
        d=s["demand"][n];stock=case["stock"].get(n,0);y=r["yield"] if r else 1
        forecast=float(f[0,i,0]);pred=None
        # Only the deliberately labelled oracle diagnostic receives exact quantity.
        # No policy repair, including in that arm.
        if diagnostic:pred=quantity_reference(d,stock,y)
        elif engine is None:pred=int(torch.expm1(q[0,i]).clamp(0,10**7).round())
        else:
            try:pred=engine.quantity(d,stock,y)
            except ArithmeticErrorLearned:pass
        target=quantity_reference(d,stock,y) # post-inference local audit only
        if pred is None or not 0<=pred<=10**7:
            s["failed"]=True
            trace.append({"action_index":i,"node":n,"quantity":pred,"local_target":target,"local_exact":False,"forecast":forecast,"observed":None,"late_dependency":False})
            break
        late=bool(r and pred and any(k in s["done"] for k in r["ingredients"]))
        future,_=advance(s,i,pred)
        trace.append({"action_index":i,"node":n,"quantity":pred,"local_target":target,"local_exact":pred==target,
                      "forecast":forecast,"observed":future,"late_dependency":late})
    result=score(s);first=next((i for i,t in enumerate(trace) if not t["local_exact"]),None)
    return {"domain":"craft","level":case["level"],"case":case,"actions":s["actions"],"trace":trace,
            "first_numeric_error":first,"late_dependency":any(t["late_dependency"] for t in trace),**result}
def craft_summary(rows):
    out={}
    for k in (*LEVELS,"CATALOG_TRANSFER","all"):
        rr=[x for x in rows if k=="all" or x["level"]==k]
        tt=[t for x in rr for t in x["trace"]];valid=[t for t in tt if t["observed"] is not None]
        out[k]={"exact":sum(x["exact"] for x in rr),"total":len(rr),"failed":sum(x["failed"] for x in rr),
            "local_exact":sum(t["local_exact"] for t in tt),"local_total":len(tt),
            "late_dependency":sum(x["late_dependency"] for x in rr),
            "forecast_mae_log":sum(abs(t["forecast"]-t["observed"]) for t in valid)/max(1,len(valid))}
    return out

def main(args):
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    root=Path(args.parent);out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    prev,protocol,states=audit(root);cat=json.loads(Path(args.catalog).read_text())
    x,y=elementary();assert len(x)==400
    write(out/"elementary-train.json",{"inputs":x.tolist(),"labels":y.tolist(),"scope":"complete finite digit transition alphabet; generalization evaluated on multi-digit compositions"})
    arms={};parent_hashes={}
    for seed,tag in PARENTS.items():
        parent_hashes[str(seed)]=tensor_hash(states[tag]["state"])
        for mode in MODES:
            torch.manual_seed(seed+1200);m=DigitCell();before=tensor_hash(m.state_dict())
            g=torch.Generator().manual_seed(seed+1201)
            labels=y[torch.randperm(len(y),generator=g)] if mode=="shuffled" else y
            # Same sampling order for both trained arms; start with addition,
            # then subtraction, then mix the entire elementary alphabet.
            g.manual_seed(seed+1202);opt=torch.optim.AdamW(m.parameters(),lr=.003);trace=[]
            for step in range(0 if mode=="untrained" else STEPS):
                low,high=(0,200) if step<300 else (200,400) if step<600 else (0,400)
                ids=torch.randint(low,high,(128,),generator=g)
                opt.zero_grad(set_to_none=True);loss=torch.nn.functional.cross_entropy(m(x[ids]),labels[ids])
                assert torch.isfinite(loss);loss.backward();opt.step()
                if (step+1)%300==0:
                    trace.append(float(loss.detach()));print("DIGIT_TRAIN",seed,mode,step+1,trace[-1],flush=True)
            changed=tensor_hash(m.state_dict())!=before;assert changed==(mode!="untrained")
            p=out/f"{seed}-{mode}.pt";torch.save(m.state_dict(),p)
            with torch.no_grad():pred=m(x).argmax(-1)
            arms[f"{seed}-{mode}"]={"sha256":sha(p),"tensor_hash":tensor_hash(m.state_dict()),"updates":0 if mode=="untrained" else STEPS,
                  "weights_changed":changed,"elementary_exact":int((pred==y).sum()),"elementary_total":400,"losses":trace}
    # Freeze all new weights before drawing new test seed.
    seed=secrets.randbits(63);rng=random.Random(seed)
    fresh=[craft_case(rng,l,True) for l in LEVELS for _ in range(24)]
    fresh += [catalog_case(cat,r["name"],rng,i) for i,r in enumerate(cat["recipes"])]
    arithmetic=arithmetic_cases(seed)
    fresh_inquiry=[inquiry_case(rng,True) for _ in range(96)]
    write(out/"frozen-protocol.json",{"seed":seed,"arms":arms,"parents":parent_hashes,"arithmetic":arithmetic,
          "fresh_craft":fresh,"fresh_inquiry":fresh_inquiry,"training_sha256":sha(out/"elementary-train.json"),
          "parent_protocol_sha256":sha(root/"frozen-protocol.json")})
    reports={};retention={};gates={}
    hist_craft=[c for d,c in protocol["fresh"] if d=="craft"]
    hist_inq=[c for d,c in protocol["fresh"] if d=="inquiry"]
    for s,tag in PARENTS.items():
        parent=restore(states[tag]);before=tensor_hash(parent.state_dict())
        historical=[play(parent,"inquiry",c) for c in hist_inq]
        new_inquiry=[play(parent,"inquiry",c) for c in fresh_inquiry]
        expected=prev["arms"][tag]["fresh"]["inquiry"]["exact"]
        assert sum(x["exact"] for x in historical)==expected
        retention[str(s)]={"historical":metrics(historical)["inquiry"],"fresh":metrics(new_inquiry)["inquiry"],"expected":expected,
            "scope":"original active R1.1 route reused unchanged; not proof of joint transfer"}
        write(out/f"{s}-inquiry-historical.json",historical);write(out/f"{s}-inquiry-fresh.json",new_inquiry)
        for mode in ("baseline",*MODES,"oracle_quantity_diagnostic"):
            engine=None
            if mode in MODES:
                p=out/f"{s}-{mode}.pt";assert sha(p)==arms[f"{s}-{mode}"]["sha256"]
                m=DigitCell();m.load_state_dict(torch.load(p,weights_only=True,map_location="cpu"));m.eval()
                engine=DecimalEngine(m)
            key=f"{s}-{mode}";v={}
            if mode!="oracle_quantity_diagnostic":
                rows=arithmetic_eval(engine,parent,arithmetic);v["arithmetic"]=arith_summary(rows);write(out/(key+"-arithmetic.json"),rows)
            for label,cases in (("historical",hist_craft),("fresh",fresh)):
                rows=[craft_play(parent,c,engine,mode=="oracle_quantity_diagnostic") for c in cases]
                v[label]=craft_summary(rows);write(out/(key+"-"+label+".json"),rows)
            reports[key]=v
            assert tensor_hash(parent.state_dict())==before
            print("DIGIT_SCORE",key,json.dumps(v),flush=True)
        a=reports[f"{s}-learned"];b=reports[f"{s}-baseline"];u=reports[f"{s}-untrained"];c=reports[f"{s}-shuffled"]
        gates[f"{s}-elementary"]=arms[f"{s}-learned"]["elementary_exact"]==400
        gates[f"{s}-compositional_numeric"]=all(a["arithmetic"][k]["exact"]>=500 for k in ("small","medium","large","long"))
        gates[f"{s}-controls"]=a["arithmetic"]["all"]["exact"]>max(b["arithmetic"]["all"]["exact"],u["arithmetic"]["all"]["exact"],c["arithmetic"]["all"]["exact"])
        gates[f"{s}-recursive_craft"]=a["fresh"]["R1.1"]["exact"]>=12 and a["fresh"]["all"]["exact"]>b["fresh"]["all"]["exact"]
        gates[f"{s}-craft_retention"]=all(a["historical"][l]["exact"]>=b["historical"][l]["exact"] for l in (*LEVELS,"CATALOG_TRANSFER"))
        gates[f"{s}-inquiry_retention"]=retention[str(s)]["historical"]["exact"]==expected
    result={"version":"EXACT_NUMERICAL_R1.2","status":"SHADOW_PASS" if all(gates.values()) else "SHADOW_FAIL",
         "gates":gates,"arms":arms,"reports":reports,"retention":retention,"parents":parent_hashes,"scientific_claim":"HOLD",
         "gs_delta":0,"production_admission":False,"external_model_api_calls":0,
         "limitations":["neuro-symbolic decimal scaffold, not purely neural division; complete elementary alphabet is supervised",
          "integer encoding and bounded long division are programmed; learned carry/borrow outputs are not corrected",
          "original TRIFORCE and TACHYON not integrated; inherited forecast used for diagnostic only",
          "active inquiry route unchanged, no cross-domain transfer claim","same-owner synthetic test; diagnostic oracle quantity excluded from gates",
          "numerical weights new; parent controllers frozen"]}
    write(out/"report.json",result);print("DIGIT_RESULT",json.dumps({"status":result["status"],"gates":gates,"arms":arms,"retention":retention}),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("parent","catalog","out"):p.add_argument("--"+k,required=True)
    main(p.parse_args())
