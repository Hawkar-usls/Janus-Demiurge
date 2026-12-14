"""Learned permutation-invariant coalition scoring on existing G3/G4 receipts.
Deep Sets and attention-pooling inspired, not a full Set Transformer.
G3 fit; G4 retrospective replay, never an independent prospective exam.
"""
import itertools,math,os,subprocess,time
from pathlib import Path
from tools import conductor_closed_learning as lane
from tools import conductor_hereditary_civilization_r1 as g1
from janus_model.extensions.temporal_address import verified

ROOT=lane.STATE/"EXTERNAL_EVOLUTION_COALITIONS_R4"
DEST=lane.STATE/"ATLAS_R9_COALITION_SET_R1"
SOURCES=((3,"49266638351","29ee525dcac3b9e8d654899b083d491b6829a08ef44eb1e40a6ef73a902a3833","805ed63e51dcdbc2c4434dae0a3bc36f236156864fdeb06f6b505c759bf08dde"),
         (4,"49268339826","27fa319b9a80d589ef3813504317e18bded3c1932b6fe051d0e89c6171b9a44a","88af47836be5c6cb74fca137af85d2a662bc4d22da778031b403f11a257b8384"))
AGENTS=("SCOUT_DEMIHEAD_08","SCOUT_GENESIS_17","SCOUT_HRAIN_02")
ARMS=("bounded_cold","bounded_history")
STEPS=32
SCALE=1000.
def need(ok,msg):
    if not ok:raise ValueError(msg)
def source(index,kind):
    g,run,p,r=SOURCES[index]
    x=lane.published(ROOT/run/f"g{g}"/(kind+".json"))
    need(verified(x) and x["sha256"]==(p if kind=="plan" else r)
         and x["generation"]==g and x["run"]==run and x["authority"] is False,"SET_SOURCE")
    if kind=="result":
        need(x["plan"]==p and x["production_promotion"] is False and x["independent_exam"] is False,"SET_RESULT_BIND")
    return x

def features(plan):
    """Use only formation-time data, before examination."""
    out=[]
    for arm in ARMS:
        bids=plan["arms"][arm]["bids"]
        need(set(bids)==set(AGENTS),"SET_AGENTS")
        for a in AGENTS:
            for name,b in sorted(bids[a]["bids"].items()):
                team=tuple(sorted(name.split("+")))
                need(a in team and set(team)<=set(AGENTS) and len(set(team))==len(team),"SET_TEAM")
                members=[]
                for member in team:
                    # Each agent's own bid for the same coalition is known.
                    z=bids[member]["bids"][name]
                    need(all(math.isfinite(z[k]) for k in ("gain","risk","consulted")),"SET_BID")
                    members.append([float(member==a),z["gain"]*SCALE,z["risk"]*SCALE,
                                    math.log1p(z["consulted"])/10,float(z["eligible"])])
                out.append({"arm":arm,"recipient":a,"team":list(team),"key":name,
                            "members":members,"affinity":b["gain"],
                            "eligible":all(bids[m]["bids"][name]["eligible"] for m in team)})
    need(len(out)==24,"SET_ROWS")
    return out

def labels(rows,result):
    values=[]
    for row in rows:
        docs=result["reports"][row["arm"]]["outcomes"][row["recipient"]]["documents"]
        need(len(docs)==2 and all(d["targets"]>0 for d in docs),"SET_DOCS")
        y=[d["coalitions"][row["recipient"]]-d["coalitions"][row["key"]] for d in docs]
        need(all(math.isfinite(v) for v in y),"SET_TARGET")
        values.append(math.fsum(y)/len(y))
    return values

def run(parent_result):
    # The open-team diagnostic can run on the same real historical receipts
    # even if this neural head is held. Neither lane changes live formation.
    try:
        from tools.atlas_coalition_open_r9 import run as open_team
        open_team(parent_result)
    except (ValueError,OSError,RuntimeError,subprocess.SubprocessError) as exc:
        print("ATLAS_COALITION_OPEN HOLD",type(exc).__name__,str(exc)[:160],flush=True)
    import torch
    from torch import nn
    target=DEST/(parent_result["sha256"]+".json")
    if target.is_file():
        r=lane.published(target);lane.verify(r)
        need(r["parent_g1_reference"]==parent_result["sha256"] and r["authority"] is False
             and r["fit_result"]==SOURCES[0][3] and r["eval_result"]==SOURCES[1][3],"SET_PREVIOUS")
        return
    fit_plan=source(0,"plan");fit_result=source(0,"result")
    eval_plan=source(1,"plan")
    need(eval_plan["parent"]==fit_result["sha256"],"SET_LINEAGE")
    train=features(fit_plan);test=features(eval_plan)
    targets=labels(train,fit_result)
    class SetModel(nn.Module):
        def __init__(self,attention):
            super().__init__()
            self.phi=nn.Sequential(nn.Linear(5,12),nn.Tanh(),nn.Linear(12,8))
            self.query=nn.Linear(8,1,bias=False) if attention else None
            self.rho=nn.Sequential(nn.Linear(9,8),nn.Tanh(),nn.Linear(8,1))
        def forward(self,x):
            z=self.phi(x)
            pooled=z.sum(0) if self.query is None else (z*self.query(z).softmax(0)).sum(0)
            return self.rho(torch.cat((pooled,x.new_tensor([len(x)/3])))).squeeze()
    xs=[torch.tensor(r["members"],dtype=torch.float32) for r in train]
    ys=torch.tensor(targets,dtype=torch.float32)*SCALE
    probes=[torch.tensor(r["members"],dtype=torch.float32) for r in test]
    predicted={"AFFINITY":[r["affinity"] for r in test],"SOLO_ZERO":[0. for r in test]}
    metrics={}
    for name,attn in (("DEEP_SETS",False),("ATTENTION_POOL",True)):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261214)
            m=SetModel(attn);opt=torch.optim.AdamW(m.parameters(),lr=.01)
            start=time.process_time_ns()
            with torch.enable_grad():
                for _ in range(STEPS):
                    opt.zero_grad(set_to_none=True)
                    loss=(torch.stack([m(x) for x in xs])-ys).square().mean()
                    need(bool(torch.isfinite(loss)),"SET_FINITE")
                    loss.backward()
                    need(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in m.parameters()),"SET_GRAD")
                    opt.step()
            cpu=max(1,time.process_time_ns()-start)
            with torch.no_grad():
                preds=[];permutation_error=0.
                for x in probes:
                    p=float(m(x))/SCALE;preds.append(p)
                    for order in itertools.permutations(range(len(x))):
                        permutation_error=max(permutation_error,abs(p-float(m(x[list(order)]))/SCALE))
                need(permutation_error<=1e-7,"SET_PERMUTATION")
                predicted[name]=preds
                metrics[name]={"steps":STEPS,"cpu_ns":cpu,"max_permutation_error":permutation_error,
                               "weights":{k:v.detach().tolist() for k,v in m.state_dict().items()}}
    # Freeze the complete policy in memory before opening known G4 outcomes.
    # This separation is retrospective, not a publication-time blind test.
    picks={}
    for method,values in predicted.items():
        picks[method]={}
        for arm in ARMS:
            for a in AGENTS:
                ids=[i for i,r in enumerate(test) if r["arm"]==arm and r["recipient"]==a and r["eligible"]]
                solo=next(i for i in ids if test[i]["team"]==[a])
                best=max(ids,key=lambda i:(values[i],-len(test[i]["team"]),test[i]["key"]))
                picks[method][arm+":"+a]=best if values[best]>max(0.,values[solo]) else solo
    eval_result=source(1,"result");actual=labels(test,eval_result)
    results={}
    for method,values in predicted.items():
        selected=[actual[i] for i in picks[method].values()]
        results[method]={"mae":math.fsum(abs(x-y) for x,y in zip(values,actual,strict=True))/len(actual),
                         "selected_mean_gain":math.fsum(selected)/len(selected),
                         "negative_selections":sum(x<0 for x in selected),
                         "selected":{k:{"team":test[i]["team"],"predicted":values[i],"observed":actual[i]}
                                     for k,i in picks[method].items()}}
    DEST.mkdir(parents=True,exist_ok=True)
    g1.save_json(target,{"schema":"janus.atlas.r9.coalition.set.r1","run":os.environ["GITHUB_RUN_ID"],
        "parent_g1_reference":parent_result["sha256"],"fit_plan":fit_plan["sha256"],"fit_result":fit_result["sha256"],
        "eval_plan":eval_plan["sha256"],"eval_result":eval_result["sha256"],"fit_rows":len(train),"eval_rows":len(test),
        "correlated_recipient_policy_groups":6,"fit_features":train,"fit_targets":targets,
        "eval_features":test,"predicted":predicted,"observed":actual,"models":metrics,"results":results,
        "research_head_updates":2*STEPS,"gradient_updates_new":0,
        "scope":"RETROSPECTIVE_G3_TO_G4__RECIPIENT_LOCAL_TEAM_RANKING_NOT_GLOBAL_PARTITION_OR_FUTURE_GENERALIZATION",
        "authority":False,"production_promotion":False,"independent_exam":False,"gs_delta":0})
    print("ATLAS_COALITION_SET COMPLETE",flush=True)
