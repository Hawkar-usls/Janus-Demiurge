"""Exact G66 LINEAGE/AdamW migration custody on the same real Hash Crystal experiment.

Research only. Must run after the source event and before training. This does
not grant MAAT admission or production promotion.
"""
import json
import torch
from tools import janus_hash_crystal_matched_r1 as h

def main():
    h.scope()
    q=h.validate_plan()
    event=h.sealed(h.OUT/"event.json")
    h.NEED(event["plan"]==q["sha256"] and event["authority"] is False,"CUSTODY_EVENT_BIND")
    if event["status"]!="OBSERVED":
        raise RuntimeError("ARCUS_LINEAGE HOLD_NO_REAL_HASH_SOURCE: training forbidden")
    _,fit,_,_=h.inputs(q)
    parent,old_opt,_=h.recover_parent()
    h.NEED(parent.config.context_length==128,"PARENT_CONTEXT")
    probe=h.r2.at(fit[0],0,128)[0]
    cfg={**parent.config.to_dict(),"context_length":256,"ff_mult":5}
    original={k:v.detach().clone() for k,v in parent.state_dict().items()}
    names=dict(parent.named_parameters())
    before={name:{key:value.detach().clone() for key,value in old_opt.state[param].items()}
            for name,param in names.items()}
    h.NEED(all(set(v)>={"step","exp_avg","exp_avg_sq"} for v in before.values()),"MISSING_REAL_ADAMW")
    receipt={"schema":"janus.arcus.lineage.adamw.hash.r1","parent":q["parent"],
             "source_event":event["sha256"],"context_from":128,"context_to":256,
             "production_authority":False,"independent_maat":False,"arms":{}}
    for arm in h.ARMS:
        child,opt,mig=h.init_arm(arm,event,parent,old_opt,probe,cfg)
        new=dict(child.named_parameters())
        h.NEED(set(new)==set(names),"PARAMETER_NAMES")
        for name,param in new.items():
            old=names[name]
            slices=tuple(slice(0,n) for n in old.shape)
            h.NEED(torch.equal(param.detach()[slices],old.detach()),"INHERITED_WEIGHT:"+name)
            oldstate=before[name];newstate=opt.state[param]
            h.NEED(torch.equal(newstate["step"],oldstate["step"]),"ADAMW_STEP:"+name)
            for key in ("exp_avg","exp_avg_sq"):
                h.NEED(torch.equal(newstate[key][slices],oldstate[key]),"ADAMW_MOMENT:"+name+":"+key)
                extra=newstate[key].clone();extra[slices]=0
                h.NEED(torch.count_nonzero(extra).item()==0,"ADAMW_NEW_MOMENT_NONZERO:"+name)
        h.NEED(all(torch.equal(v,parent.state_dict()[k]) for k,v in original.items()),"PARENT_MUTATION")
        receipt["arms"][arm]={"weights_exact":True,"adamw_steps_exact":True,
                             "adamw_moments_prefix_exact":True,"new_moments_zero":True,
                             "parameter_states":len(new),"hash_seeded_rows":mig["initialized"],
                             "prefix_logit_max_delta":mig["prefix_logit_max_delta"]}
    h.save(h.OUT/"arcus-lineage-adamw-custody.json",receipt)
    print("ARCUS_LINEAGE_ADAMW_EXACT",json.dumps({
        "arms":list(receipt["arms"]),"context":"128->256",
        "optimizer_states":{a:v["parameter_states"] for a,v in receipt["arms"].items()},
        "all_exact":True,"production_authority":False,"independent_maat":False},sort_keys=True),flush=True)

if __name__=="__main__":main()
