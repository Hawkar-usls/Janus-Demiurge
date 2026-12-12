"""R2A: retrospective marginal-learning-value forecast on sealed SPAWNCH R79 cohorts.
No allocation, no new candidate training, no provider, no production authority.
First two measured steps are the only loss features; outcomes are final paired gains.
"""
import json, math, os, statistics, subprocess
from pathlib import Path
import torch
from janus_model.extensions.temporal_address import seal, verified

SRC=Path("janus_model/state/population-r79/49018908116")
DEST=Path("demiurge/conductor/state/R2_ANTI_DOMINANCE")
SOURCE="fe3ff55290a2c17bb1418a1632ba6d4e9e6de3335195e84998a996fb40ee7291"
TRAIN=set(range(12))
TEST=set(range(12,16))
SEED=91212
EPOCHS=40

def need(ok,reason):
    if not ok: raise ValueError(reason)

def load(path,limit):
    need(path.is_file() and not path.is_symlink() and path.stat().st_size<=limit,"R2_SOURCE_SIZE")
    return json.loads(path.read_bytes())

def data():
    report=load(SRC/"result.json",100000)
    need(verified(report) and report["sha256"]==SOURCE and report["authority"] is False,"R2_SOURCE")
    shards=load(SRC/"shards.json",33554432)
    need(len(shards)==16 and {s["shard"] for s in shards}==TRAIN|TEST,"R2_SHARDS")
    need(sorted(s["sha256"] for s in shards)==sorted(report["shard_seals"]),"R2_SHARD_LIST")
    groups=[]; ids=set(); tensors=set()
    for s in sorted(shards,key=lambda v:v["shard"]):
        need(verified(s) and s["run"]==report["run"] and s["source_commit"]==report["source_commit"] and s["authority"] is False,"R2_SHARD")
        for worker in s["records"]:
            for g in worker["groups"]:
                rows=g["rows"]; labels=g["labels"]
                need(len(rows)==5 and len(labels)==4 and rows[0]["document"] is None,"R2_COHORT")
                a=g["agent"];need(a in ("SCOUT_GENESIS_17","SCOUT_HRAIN_02"),"R2_AGENT")
                for r in rows:
                    need(r["id"] not in ids and r["tensor"] not in tensors and r["updates"]==8 and r["offset"]==36 and len(r["trace"])==8,"R2_TRACE")
                    ids.add(r["id"]);tensors.add(r["tensor"])
                def early(r):
                    need([v["step"] for v in r["trace"]]==list(range(1,9)),"R2_STEPS")
                    v=[float.fromhex(z["loss_hex"]) for z in r["trace"][:2]]
                    need(all(math.isfinite(z) and z>=0 for z in v),"R2_LOSS")
                    return v
                base=early(rows[0]); cases=[]
                for i,(r,z) in enumerate(zip(rows[1:],labels)):
                    need(r["document"]==i==z["doc"] and r["parent"]==rows[0]["parent"],"R2_PAIR")
                    e=early(r);y=z["gain"]
                    need(math.isfinite(y),"R2_TARGET")
                    features=[*base,*e,e[0]-base[0],e[1]-base[1],float(a=="SCOUT_GENESIS_17"),*[float(i==k) for k in range(4)]]
                    cases.append({"x":features,"y":y,"agent":a,"doc":i,"gate":r["local_gate"],"id":r["id"]})
                groups.append({"shard":s["shard"],"group":rows[0]["id"],"cases":cases})
    need(len(ids)==report["completed_candidates"]==1280 and len(groups)==256 and sum(len(g["cases"]) for g in groups)==report["document_labels"]==1024,"R2_ACCOUNTING")
    return report,groups

def avg(v): return statistics.mean(v)
def main():
    need(os.environ["GITHUB_REPOSITORY"]=="Hawkar-usls/Janus-Demiurge" and os.environ["GITHUB_REF"]=="refs/heads/main","R2_SCOPE")
    dest=DEST/SOURCE/"result.json"
    if dest.exists():
        old=load(dest,2000000);need(verified(old) and old["source_seal"]==SOURCE and old["authority"] is False,"R2_EXISTING")
        print("R2_ALREADY_EXAMINED",old["sha256"],flush=True);return
    torch.set_num_threads(1);torch.manual_seed(SEED)
    report,groups=data()
    train=[r for g in groups if g["shard"] in TRAIN for r in g["cases"]]
    test=[r for g in groups if g["shard"] in TEST for r in g["cases"]]
    need(len(train)==768 and len(test)==256,"R2_SPLIT")
    x=torch.tensor([r["x"] for r in train],dtype=torch.float64)
    y=torch.tensor([r["y"] for r in train],dtype=torch.float64)
    xt=torch.tensor([r["x"] for r in test],dtype=torch.float64)
    mu=x.mean(0);sd=x.std(0,unbiased=False).clamp_min(1e-8)
    ym=y.mean();ys=y.std(unbiased=False).clamp_min(1e-8)
    x=(x-mu)/sd;xt=(xt-mu)/sd;yn=(y-ym)/ys
    model=torch.nn.Sequential(torch.nn.Linear(x.shape[1],12),torch.nn.Tanh(),torch.nn.Linear(12,1)).double()
    opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.001)
    start=[p.detach().clone() for p in model.parameters()]
    trace=[];rng=torch.Generator().manual_seed(SEED+1)
    for epoch in range(EPOCHS):
        for ix in torch.randperm(len(x),generator=rng).split(64):
            opt.zero_grad(set_to_none=True)
            loss=(model(x[ix]).squeeze(1)-yn[ix]).square().mean()
            need(torch.isfinite(loss).item(),"R2_LOSS_NONFINITE");loss.backward()
            need(all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in model.parameters()),"R2_GRADIENT")
            opt.step();trace.append(float(loss.detach()))
    need(any(not torch.equal(a,b) for a,b in zip(start,model.parameters())),"R2_NO_WEIGHT_CHANGE")
    # Stronger transparent baselines: train-only conditional mean and ridge.
    means={(a,d):avg([r["y"] for r in train if r["agent"]==a and r["doc"]==d]) for a in ("SCOUT_GENESIS_17","SCOUT_HRAIN_02") for d in range(4)}
    xa=torch.cat([torch.ones((len(x),1),dtype=x.dtype),x],1)
    ta=torch.cat([torch.ones((len(xt),1),dtype=x.dtype),xt],1)
    reg=torch.eye(xa.shape[1],dtype=x.dtype)*1.;reg[0,0]=0.
    beta=torch.linalg.solve(xa.T@xa+reg,xa.T@yn)
    with torch.no_grad():
        pred={"MLP":(model(xt).squeeze(1)*ys+ym).tolist(),"RIDGE":((ta@beta)*ys+ym).tolist(),
              "CONDITIONAL_MEAN":[means[r["agent"],r["doc"]] for r in test],
              "GLOBAL_MEAN":[float(ym)]*len(test)}
    actual=[r["y"] for r in test]
    metrics={k:{"mae":avg([abs(a-b) for a,b in zip(v,actual)])} for k,v in pred.items()}
    # One continuation per matched cohort, after equal sunk pilot budget.
    # This replays measured outcomes; it does not assert new causal training.
    group_reports=[]
    for i in range(0,len(test),4):
        rr=test[i:i+4];values=actual[i:i+4]
        chosen={k:max(range(4),key=lambda j:v[i+j]) for k,v in pred.items()}
        group_reports.append({"group":rr[0]["id"],"actual":values,
                              "equal_random_expected_gain":avg(values),"oracle_gain":max(values),
                              "choices":{k:{"doc":j,"gain":values[j],"local_gate":rr[j]["gate"]} for k,j in chosen.items()}})
    for k in pred:
        metrics[k]["selected_gain"]=avg([g["choices"][k]["gain"] for g in group_reports])
        metrics[k]["local_gate_pass"]=sum(g["choices"][k]["local_gate"] is True for g in group_reports)
        metrics[k]["selected_doc_counts"]=[sum(g["choices"][k]["doc"]==d for g in group_reports) for d in range(4)]
    baseline=avg([g["equal_random_expected_gain"] for g in group_reports])
    passes=metrics["MLP"]["mae"]<min(metrics[k]["mae"] for k in pred if k!="MLP") and metrics["MLP"]["selected_gain"]>max(baseline,*(metrics[k]["selected_gain"] for k in pred if k!="MLP")) and metrics["MLP"]["local_gate_pass"]==len(group_reports)
    result=seal({"schema":"janus.anti_dominance.r2a.retrospective.v1","source_seal":SOURCE,
       "source_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),"run":os.environ["GITHUB_RUN_ID"],
       "train_shards":sorted(TRAIN),"test_shards":sorted(TEST),"train_labels":len(train),"held_labels":len(test),
       "held_cohorts":len(group_reports),"predictor_parameters":sum(p.numel() for p in model.parameters()),
       "predictor_gradient_updates":len(trace),"loss_first":trace[0],"loss_last":trace[-1],"metrics":metrics,
       "equal_random_expected_gain":baseline,"oracle_gain":avg([g["oracle_gain"] for g in group_reports]),
       "retrospective_screen":"PASS" if passes else "FAIL",
       "weights":{k:v.detach().tolist() for k,v in model.state_dict().items()},
       "normalization":{"x_mean":mu.tolist(),"x_std":sd.tolist(),"y_mean":float(ym),"y_std":float(ys)},
       "held_predictions":pred,"held_actual":actual,"held_decisions":group_reports,
       "authority":False,"production_promotion":False,"independent_ego":False,"prospective_exam":False,
       "new_agent_gradient_updates":0,"provider_calls":0,"gs_delta":0,
       "limitations":["same two G3 parent lineages and same four documents across shard split",
       "held shards not independent unseen tasks or machine attestations",
       "early loss uses two actual gradient steps from all five arms; no prospective scheduling trial",
       "target is document marginal value against matched control, not observed dominance over time",
       "no new resident agents or proof of anti-dominance homeostasis"]})
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("x") as f: json.dump(result,f,sort_keys=True,indent=2,allow_nan=False);f.write("\n")
    print("ANTI_DOMINANCE_R2A",json.dumps({k:v for k,v in result.items() if k not in ("weights","normalization","held_predictions","held_actual","held_decisions")},sort_keys=True),flush=True)
if __name__=="__main__":main()
