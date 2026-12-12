"""R7.3A: learned shadow prediction of a narrow typed knowledge intervention.
Train on original R54B matched measurements, freeze before a fresh G3 pair.
No active agent pointer changes, no new authority, no general knowledge claim.
"""
import json,math,os,statistics,time
from pathlib import Path
import torch
from tools import demiurge_population_r7 as pop,demiurge_agent_r54b as pair,demiurge_agent_r52a as p,demiurge_agent_r53 as r
from janus_model import train_registry as n
from janus_model.extensions.temporal_address import seal,verified,digest
A,B=p.AGENTS
OUT=Path("runtime/r73")
TARGET="c315d70804548b8c3e5dbb07d678fdf7eb52407b1c39cfbcaba8d3e6dbf0422b"
ARMS=("OWN_MATCHED","PROTECTED_TRANSFER")
SEEDS=(55001,55002,55003)
def need(ok,msg):
    if not ok:raise ValueError(msg)
def features(a,arm,base):
    peer=B if a==A else A
    return [float(a==A),float(arm==ARMS[1]),base[a],base[peer],base["anchor"]]
def metrics(a,base,after,cpu,own_cpu):
    peer=B if a==A else A
    return [(base[a]-after[a])/base[a],cpu/own_cpu,max(0.,after[peer]/base[peer]-1,after["anchor"]/base["anchor"]-1)]
def fit(train,test,seed):
    x=torch.tensor([v["x"] for v in train],dtype=torch.float64);y=torch.tensor([v["y"] for v in train],dtype=torch.float64)
    xm=x.mean(0);xs=x.std(0,unbiased=False).clamp_min(.00001);ym=y.mean(0);ys=y.std(0,unbiased=False).clamp_min(.00001)
    torch.manual_seed(seed)
    model=torch.nn.Sequential(torch.nn.Linear(5,8),torch.nn.Tanh(),torch.nn.Linear(8,3)).double()
    opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.01)
    for _ in range(80):
        loss=((model((x-xm)/xs)-(y-ym)/ys)**2).mean()
        need(torch.isfinite(loss).item(),"R73_FIT");opt.zero_grad();loss.backward();opt.step()
    def predict(v):
        with torch.no_grad():return (model((torch.tensor(v,dtype=torch.float64)-xm)/xs)*ys+ym).tolist()
    scores=[]
    for v in test:
        est=predict(v["x"]);same=[q["y"] for q in train if q["agent"]==v["agent"] and q["arm"]==v["arm"]]
        naive=[statistics.mean(q[i] for q in same) for i in range(3)]
        scores.append({"agent":v["agent"],"arm":v["arm"],"seed":v["seed"],"actual":v["y"],"predicted":est,"baseline":naive,"model_abs":[abs(a-b) for a,b in zip(est,v["y"])],"baseline_abs":[abs(a-b) for a,b in zip(naive,v["y"])]})
    state={"weights":{k:v.tolist() for k,v in model.state_dict().items()},"xm":xm.tolist(),"xs":xs.tolist(),"ym":ym.tolist(),"ys":ys.tolist(),"steps":80}
    return predict,scores,state
def main():
    need(os.environ["GITHUB_REPOSITORY"]=="Hawkar-usls/Janus-Demiurge" and os.environ["GITHUB_REF"]=="refs/heads/main" and os.environ["GITHUB_RUN_ATTEMPT"]=="1","R73_SCOPE")
    out=Path("janus_model/state/population-r73")/TARGET
    if (out/"result.json").exists():
        print("R73_HOLD_ALREADY_OBSERVED",flush=True);return
    current=pop.head();need(current and current["cycle"]==3 and current["sha256"]==TARGET,"R73_G3")
    meta=Path("registry/agent-observatory/population-feedback-r72")
    fp=meta/(TARGET+".json");pp=meta/("proposal-"+TARGET+".json")
    if not fp.is_file() or not pp.is_file():
        print("R73_HOLD_REGISTRY_RETURN_NOT_DURABLE",flush=True);return
    feedback=pop.check(pop.read(fp));proposal=pop.check(pop.read(pp))
    need(feedback["source_result_sha256"]==proposal["source_result_sha256"]==TARGET and feedback["cycle"]==3 and proposal["status"]=="REVIEW_REQUIRED_NOT_ACTIVE","R73_REGISTRY_BIND")
    need(set(feedback["agents"])==set(proposal["agents"])==set(p.AGENTS),"R73_AGENT_BIND")
    for a in p.AGENTS:
        need(feedback["agents"][a]["candidate_tensor"]==current["agents"][a]["candidate"]["tensor_sha256"],"R73_REGISTRY_TENSOR")
    hist=pop.read(Path("prior-r54b/report.json"))
    need(hist["schema"]=="janus.demiurge.r54b.protected_symbiosis.v1" and hist["run"]=="48884297082" and hist["source"]=="89c3cd280fcbbad65d876b852dac6577959cd7a6" and hist["parents"]==pair.old.G2 and hist["production_promotion"] is False,"R73_HISTORY")
    need(tuple(row["seed"] for row in hist["rows"])==SEEDS,"R73_SEEDS")
    rows=[]
    for row in hist["rows"]:
        for a in p.AGENTS:
            arms=row["agents"][a];base=hist["base"][a]
            need(set(arms)==set(ARMS) and all(len(arms[k]["trace"])==12 for k in ARMS),"R73_HISTORY_STEPS")
            need([v["batch"] for v in arms[ARMS[0]]["trace"]]==[v["batch"] for v in arms[ARMS[1]]["trace"]],"R73_MATCH")
            for arm in ARMS:
                v=arms[arm];y=metrics(a,base,v["after"],v["cpu_seconds"],arms[ARMS[0]]["cpu_seconds"])
                need(all(math.isfinite(z) for z in y),"R73_LABEL")
                rows.append({"seed":row["seed"],"agent":a,"arm":arm,"x":features(a,arm,base),"y":y})
    need(len(rows)==12,"R73_ROWS")
    pop.c.configure();OUT.mkdir(parents=True,exist_ok=True);p.OUT=OUT
    datasets={a:p.build(a) for a in p.AGENTS}
    pilot=pop.read(Path("demiurge/conductor/evidence/AGENT_R52A_48880678250.json"))
    for a in p.AGENTS:need(datasets[a][1]["stream_sha256"]==pilot["corpora"][a]["stream_sha256"],"R73_CORPUS")
    models={}
    for a in p.AGENTS:
        entry=current["agents"][a]["working"];need(entry is not None,"R73_WORKING")
        models[a],_,_=pop.unpack(pop.ROOT,entry,OUT/(a+"-parent"))
    anchor=n.tokens(n.DEFAULT_ANCHOR)
    base={a:r.evaluate(models[a],datasets,anchor) for a in p.AGENTS}
    predictions=[];cv=[];states=[]
    for i,seed in enumerate(SEEDS):
        predict,scores,state=fit([v for v in rows if v["seed"]!=seed],[v for v in rows if v["seed"]==seed],73100+i)
        predictions.append({a:{arm:predict(features(a,arm,base[a])) for arm in ARMS} for a in p.AGENTS});cv.extend(scores);states.append(state)
    model_error=[statistics.mean(v["model_abs"][i] for v in cv) for i in range(3)]
    naive_error=[statistics.mean(v["baseline_abs"][i] for v in cv) for i in range(3)]
    forecasts={}
    for a in p.AGENTS:
        forecasts[a]={}
        for arm in ARMS:
            ys=[v[a][arm] for v in predictions]
            mu=[statistics.mean(z[i] for z in ys) for i in range(3)];sigma=[statistics.stdev(z[i] for z in ys) for i in range(3)]
            value=(mu[0]-sigma[0])/(max(1.,mu[1])+1e-6)-max(0.,mu[2]+sigma[2])
            forecasts[a][arm]={"mean":mu,"ensemble_spread":sigma,"value":value}
    plan=seal({"schema":"janus.population.curiosity.r73.plan.v1","run":os.environ["GITHUB_RUN_ID"],"parent_result":TARGET,"registry_feedback":feedback["sha256"],"registry_proposal":proposal["sha256"],"historical_report_sha256":pop.c.filehash(Path("prior-r54b/report.json")),"historical_rows":rows,"predictor_parameters":75,"predictor_updates":240,"fold_models":states,"cv":cv,"cv_mae":{"neural":model_error,"mean_baseline":naive_error},"forecasts":forecasts,"shadow_choices":{a:max(ARMS,key=lambda arm:forecasts[a][arm]["value"]) for a in p.AGENTS},"selection_authority":False,"future_seed":57301,"scope":"same historical documents, two typed methods, three seed groups; ensemble spread is not calibrated uncertainty; no autonomous document search","authority":False})
    pop.write(OUT/"plan.json",plan);print("R73_FORECAST",json.dumps({"sha256":plan["sha256"],"cv_mae":plan["cv_mae"],"choices":plan["shadow_choices"]},sort_keys=True),flush=True)
    results={}
    for a in p.AGENTS:
        arms={}
        for arm in ARMS:
            start=time.process_time()
            candidate,trace=pair.compare_arm(models,datasets,a,57301,arm==ARMS[1])
            after=r.evaluate(candidate,datasets,anchor);elapsed=time.process_time()-start
            gate=n.promotion_gate(candidate_loss=after[a],incumbent_loss=base[a][a],candidate_anchor_loss=after["anchor"],incumbent_anchor_loss=base[a]["anchor"])
            arms[arm]={"after":after,"trace":trace,"cpu_seconds":elapsed,"gate":gate,"tensor_sha256":r.tensors(candidate),"gradient_updates":len(trace)}
        need([x["batch"] for x in arms[ARMS[0]]["trace"]]==[x["batch"] for x in arms[ARMS[1]]["trace"]],"R73_FUTURE_MATCH")
        for arm in ARMS:
            v=arms[arm];y=metrics(a,base[a],v["after"],v["cpu_seconds"],arms[ARMS[0]]["cpu_seconds"]);v["observed_metrics"]=y;v["observed_value"]=y[0]/(max(1.,y[1])+1e-6)-y[2]
        observed=max(ARMS,key=lambda arm:arms[arm]["observed_value"])
        results[a]={"base":base[a],"arms":arms,"observed_best":observed,"shadow_choice":plan["shadow_choices"][a],"choice_matches":observed==plan["shadow_choices"][a],"accepted_transfer_steps":sum(z["coefficient"]>0 for z in arms[ARMS[1]]["trace"])}
    need(pop.head()["sha256"]==TARGET,"R73_PARENT_UNCHANGED")
    result=seal({"schema":"janus.population.curiosity.r73.result.v1","run":plan["run"],"plan_sha256":plan["sha256"],"parent_result":TARGET,"predictor_updates":240,"agent_gradient_updates":sum(v["gradient_updates"] for a in results.values() for v in a["arms"].values()),"agents":results,"scope":"prospective matched intervention on G3; reset optimizer equally in both research arms, no inherited working state update, no independent novel knowledge exam","production_promotion":False,"resident_admission":False,"authority":False,"gs_delta":0})
    need(result["agent_gradient_updates"]==48,"R73_UPDATES")
    out.mkdir(parents=True,exist_ok=False);pop.write(out/"plan.json",plan);pop.write(out/"result.json",result)
    print("R73_RESULT",json.dumps({k:v for k,v in result.items() if k!="agents"},sort_keys=True),flush=True)
if __name__=="__main__":main()
