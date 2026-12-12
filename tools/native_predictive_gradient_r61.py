"""R6.1 frozen pre-step layer predictor, trained only on sealed R6.0 observations.

The label is g_memory dot actual AdamW parameter change, not exact loss.
No production admission. Group by whole seed in historical cross-validation.
A conservative router can decline to deviate from fixed REPLAY.
"""
import math
import torch
from janus_model.extensions import native_portable as p
from tools import native_hereditary_optimization_r58 as h

GROUPS=("token","pos","blocks.layers.0","blocks.layers.1","norm")
ACTIONS=("identity","projection","replay")
HIST={"ADAPTIVE_LOW_LR":"identity","PROJECTION":"projection","REPLAY":"replay"}
EPOCHS=160

def features(group, geom, obs, action):
    return [float(geom["cosine"] or 0.0),math.log1p(geom["new_norm"]),
            math.log1p(geom["memory_norm"]),float(obs["step"])/12,
            float(obs["memory_loss"]),float(obs["new_loss"])] + [
            float(group==k) for k in GROUPS]+[float(action==k) for k in ACTIONS]

def tensor(rows):
    return torch.tensor(rows,dtype=torch.float32)

def fit(rows):
    x=tensor([r["x"] for r in rows])
    scale={g:max(1e-9,sum(abs(r["y"]) for r in rows if r["group"]==g)/sum(r["group"]==g for r in rows)) for g in GROUPS}
    y=tensor([r["y"]/scale[r["group"]] for r in rows]).reshape(-1,1)
    mu=x.mean(0);sigma=x.std(0,unbiased=False).clamp_min(1e-5)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(611)
        model=torch.nn.Sequential(torch.nn.Linear(x.shape[1],16),torch.nn.Tanh(),torch.nn.Linear(16,1))
        opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.01)
        for _ in range(EPOCHS):
            opt.zero_grad(set_to_none=True)
            loss=torch.nn.functional.smooth_l1_loss(model((x-mu)/sigma),y)
            h.need(bool(torch.isfinite(loss)),"R61_PREDICTOR_FINITE")
            loss.backward();opt.step()
    return model.eval(),mu,sigma,scale

@torch.no_grad()
def predict(fit_state, x, group):
    model,mu,sigma,scale=fit_state
    value=float(model((tensor(x)-mu)/sigma).item())*scale[group]
    h.need(math.isfinite(value),"R61_PREDICTION_FINITE")
    return value

class Router:
    @classmethod
    def from_archive(cls, root):
        plan=h.read(root/"plan.json");result=h.read(root/"result.json")
        h.need(p.verify(plan) and p.verify(result) and result["plan_sha256"]==plan["sha256"] and result["gradient_updates"]==120 and result["memory_gradient_evaluations"]==120 and result["eligible_across_both_seeds"]==["REPLAY"] and result["authority"] is False,"R61_SOURCE")
        rows=[];sources=[]
        for summary in result["arms"]:
            name=summary["arm"];seed=summary["seed"]
            if name not in HIST:continue
            r=h.read(root/(str(seed)+"-"+name+".json"))
            h.need(p.verify(r) and r["sha256"]==summary["sha256"] and r["plan_sha256"]==plan["sha256"] and r["gradient_updates"]==12 and r["lr"]==.0000075 and r["policy"]==HIST[name] and r["authority"] is False,"R61_ROW")
            sources.append(r["sha256"])
            for i,obs in enumerate(r["measurements"],1):
                h.need(obs["step"]==i and set(obs["layers"])==set(GROUPS),"R61_MEASUREMENT")
                for g,layer in obs["layers"].items():
                    y=float(layer["actual_memory_first_order_delta"])
                    x=features(g,layer["before"],obs,HIST[name])
                    h.need(all(math.isfinite(v) for v in x+[y]),"R61_MEASUREMENT_FINITE")
                    rows.append({"x":x,"y":y,"group":g,"action":HIST[name],"seed":seed})
        seeds=sorted({r["seed"] for r in rows})
        h.need(seeds==[20261215,20261216] and len(rows)==360 and len(set(sources))==6,"R61_DATA_COUNT")
        errors={(g,a):[] for g in GROUPS for a in ACTIONS}
        folds=[]
        for seed in seeds:
            tr=[r for r in rows if r["seed"]!=seed];te=[r for r in rows if r["seed"]==seed]
            f=fit(tr);scale=f[3]
            means={(g,a):sum(r["y"] for r in tr if r["group"]==g and r["action"]==a)/sum(r["group"]==g and r["action"]==a for r in tr) for g in GROUPS for a in ACTIONS}
            e=[];b=[]
            for r in te:
                key=(r["group"],r["action"])
                err=abs(predict(f,r["x"],r["group"])-r["y"])
                errors[key].append(err)
                e.append(err/scale[r["group"]]);b.append(abs(means[key]-r["y"])/scale[r["group"]])
            folds.append({"held_seed":seed,"rows":len(te),"normalized_mae":sum(e)/len(e),"mean_baseline_mae":sum(b)/len(b)})
        self=cls();self.fitted=fit(rows)
        # Empirical max error on historical held-seed folds: not a calibrated
        # confidence interval. Conservative advisory only; no release authority.
        self.radii={k:max(v) for k,v in errors.items()}
        self.enabled=all(f["normalized_mae"]<f["mean_baseline_mae"] for f in folds)
        model,mu,sigma,scale=self.fitted
        self.evidence=p.seal({"schema":"janus.gradient.routing.predictor.r61.v1","source_result_sha256":result["sha256"],"source_rows":sources,"observations":len(rows),"seeds":seeds,"folds":folds,"enabled":self.enabled,"predictor_training_updates":3*EPOCHS,"feature_scope":"pre-step layer geometry and train-only losses; no heldout features","target":"actual AdamW displacement dotted with memory gradient, first-order proxy","risk_radius":"historical max absolute held-seed error by layer/action, not probability","radii":{g:{a:self.radii[g,a] for a in ACTIONS} for g in GROUPS},"weights":{k:v.tolist() for k,v in model.state_dict().items()},"mean":mu.tolist(),"std":sigma.tolist(),"target_scales":scale,"authority":False})
        print("R61_PREDICTOR="+p.canonical({k:v for k,v in self.evidence.items() if k!="weights"}).decode(),flush=True)
        return self

    def choose(self, group, geom, obs, policy):
        estimates={a:predict(self.fitted,features(group,geom,obs,a),group) for a in ACTIONS}
        selected="replay"
        if policy=="predictive" and self.enabled:
            # A deviation requires a conservative nonpositive memory proxy and
            # a better upper bound than replay's lower bound. Otherwise abstain.
            replay_lower=estimates["replay"]-self.radii[group,"replay"]
            candidates=[a for a in ("identity","projection") if estimates[a]+self.radii[group,a]<=min(0.,replay_lower)]
            if candidates:selected=min(candidates,key=lambda a:estimates[a]+self.radii[group,a])
        else:
            h.need(policy in ("replay","predictive"),"R61_POLICY")
        return selected,{"action":selected,"predicted_delta":estimates[selected],"estimates":estimates,"radius":self.radii[group,selected],"abstained":policy=="predictive" and selected=="replay","authority":False}

    def summarize(self, measurements):
        vals=[(layer["routing"],float(layer["actual_memory_first_order_delta"])) for obs in measurements for layer in obs["layers"].values()]
        return {"layer_decisions":len(vals),"actions":{a:sum(v["action"]==a for v,_ in vals) for a in ACTIONS},"abstentions":sum(v["abstained"] for v,_ in vals),"mae_first_order_delta":sum(abs(v["predicted_delta"]-y) for v,y in vals)/len(vals),"within_historical_radius":sum(abs(v["predicted_delta"]-y)<=v["radius"] for v,y in vals),"actual_positive_memory_proxy":sum(y>0 for _,y in vals)}

if __name__=="__main__":
    from tools import native_causal_gradient_r60
    native_causal_gradient_r60.main(predictive=True)
