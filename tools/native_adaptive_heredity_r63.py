"""R6.3: bounded analytic lookahead of AdamW, including global MAAT clipping.
Uses only the actual training gradients and inherited optimizer state. No extra
backward passes or optimizer.step calls. Preview is checked against actual
displacement; it is not a trained predictor or proof of heldout acquisition.
"""
import math
import torch
from tools.native_hereditary_optimization_r58 import need

FRACTIONS=(0.,.25,.5,.75,1.)
FLOOR=.25

def dot(a,b):
    return float((a.double()*b.double()).sum())

@torch.no_grad()
def choose(groups,opt,new,mem):
    need(len(opt.param_groups)==1,"R63_OPTIMIZER_GROUP")
    group=opt.param_groups[0]
    need(not any(group.get(k) for k in ("amsgrad","maximize","capturable","differentiable","fused")),"R63_OPTIMIZER_MODE")
    params=[(key,name,q) for key,items in groups.items() for name,q in items]
    need(len(params)==len(group["params"]) and {id(q) for _,_,q in params}=={id(q) for q in group["params"]},"R63_BINDING")
    need(all(q.device.type=="cpu" and q.dtype==torch.float32 for _,_,q in params),"R63_CPU_FLOAT32")
    b1,b2=group["betas"];lr=group["lr"];wd=group["weight_decay"];eps=group["eps"]
    calls=0
    def preview(fractions):
        nonlocal calls
        calls+=1
        mixed={name:new[name].clone().mul_(1-fractions[key]).add_(mem[name],alpha=fractions[key]) for key,name,q in params}
        norms=torch.stack([torch.linalg.vector_norm(mixed[name]) for _,name,_ in params])
        clip=torch.clamp(1./(torch.linalg.vector_norm(norms)+1e-6),max=1.)
        delta={};local={key:{"new":0.,"memory":0.} for key in groups}
        for key,name,q in params:
            st=opt.state[q]
            need(set(st)=={"step","exp_avg","exp_avg_sq"},"R63_OPTIMIZER_STATE")
            step=int(st["step"].item())+1
            grad=mixed[name].mul_(clip)
            m=st["exp_avg"].clone().lerp_(grad,1-b1)
            v=st["exp_avg_sq"].clone().mul_(b2).addcmul_(grad,grad,value=1-b2)
            denom=v.sqrt().div_(math.sqrt(1-b2**step)).add_(eps)
            after=q.detach().clone().mul_(1-lr*wd).addcdiv_(m,denom,value=-lr/(1-b1**step))
            d=after-q.detach()
            delta[name]=d
            local[key]["new"]+=dot(new[name],d);local[key]["memory"]+=dot(mem[name],d)
        total={k:sum(v[k] for v in local.values()) for k in ("new","memory")}
        need(all(math.isfinite(v) for row in [total,*local.values()] for v in row.values()),"R63_PREVIEW_FINITE")
        return total,local,delta
    fractions={key:.5 for key in groups}
    base,base_layers,base_delta=preview(fractions)
    current=(base,base_layers,base_delta)
    # Preserve at least 25% of fixed replay's predicted memory descent globally
    # and do not worsen a positive per-layer memory direction. Train data only.
    def allowed(total,layers):
        if total["new"]>0 or total["memory"]>min(0.,FLOOR*base["memory"]):return False
        return all(layers[k]["memory"]<=max(0.,FLOOR*base_layers[k]["memory"]) if base_layers[k]["memory"]>=0 else layers[k]["memory"]<=FLOOR*base_layers[k]["memory"] for k in groups)
    # Single coordinate pass. Four alternatives per layer plus fixed baseline.
    for key in groups:
        best=current;best_fraction=fractions[key]
        for lam in FRACTIONS:
            if lam==fractions[key]:continue
            trial=dict(fractions);trial[key]=lam
            pred=preview(trial)
            if allowed(pred[0],pred[1]) and (not allowed(best[0],best[1]) or pred[0]["new"]<best[0]["new"]-1e-12):
                best=pred;best_fraction=lam
        fractions[key]=best_fraction;current=best
    safe=allowed(current[0],current[1])
    if not safe:
        fractions={key:.5 for key in groups};current=(base,base_layers,base_delta)
    need(calls==1+4*len(groups),"R63_PREVIEW_BUDGET")
    return fractions,current[2],{"fractions":fractions,"fixed_replay_projection":base,"predicted_projection":current[0],"predicted_layers":current[1],"constraint_met":safe,"fallback":not safe,"preview_evaluations":calls,"authority":False}

@torch.no_grad()
def verify_displacement(pred,actual,new,mem):
    need(set(pred)==set(actual),"R63_DELTA_KEYS")
    err=max(float((pred[k]-actual[k]).abs().max()) for k in pred)
    need(math.isfinite(err) and err<=2e-7,"R63_PREVIEW_MISMATCH")
    return {"max_abs_parameter_error":err,"new_projection_error":abs(sum(dot(new[k],pred[k]-actual[k]) for k in pred)),"memory_projection_error":abs(sum(dot(mem[k],pred[k]-actual[k]) for k in pred))}

def summarize(measurements):
    rows=[x["hereditary_routing"] for x in measurements if "hereditary_routing" in x]
    return {"adaptive_steps":len(rows),"preview_evaluations":sum(x["preview_evaluations"] for x in rows),"changed_layer_decisions":sum(v!=.5 for x in rows for v in x["fractions"].values()),"fallback_steps":sum(x["fallback"] for x in rows),"fractions":{str(f):sum(v==f for x in rows for v in x["fractions"].values()) for f in FRACTIONS},"max_abs_parameter_error":max((x["max_abs_parameter_error"] for x in rows),default=None)}

if __name__=="__main__":
    from tools import native_causal_gradient_r60
    native_causal_gradient_r60.main(mixture=True,acquisition=True,hereditary=True)
