"""R4.7: isolated neural updates and evidence selection fixtures, not native integration."""
import copy,random,math,json,itertools,statistics
from identifiability import samples,init,fit,forward,acc,weights,rank
def grad(m,x,y):
    h,p=forward(m,x);d=p-y
    return [d*m["v"][j]*(1-h[j]**2)*v for j in range(8) for v in x+[1.]]+[d*v for v in h+[1.]]
def apply(m,g):
    for j in range(8):
        for k in range(4):m["w"][j][k]-=.035*g[4*j+k]
    for j in range(9):m["v"][j]-=.035*g[32+j]
def protected(parent,old,new):
    m=copy.deepcopy(parent);r=random.Random(847);ratio=.5;projections=0;old_updates=0;extra=0;history=[];baseline=acc(parent,old)
    for step in range(4608):
        if step%128==0:
            # Only training anchors, never validation/test, drive the replay adjustment.
            loss=baseline-acc(m,old)
            ratio=min(.8,max(.25,ratio+(.1 if loss>2 else -.05)))
            history.append({"step":step,"old_training_loss":loss,"replay_ratio":round(ratio,4)})
        if r.random()<ratio:
            x,y=r.choice(old);g=grad(m,x,y);old_updates+=1
        else:
            x,y=r.choice(new);g=grad(m,x,y)
            gs=[grad(m,*r.choice(old)) for _ in range(4)];extra+=4
            ref=[sum(v)/4 for v in zip(*gs)]
            dot=sum(a*b for a,b in zip(g,ref));norm=sum(a*a for a in ref)
            if dot<0 and norm>1e-16:
                g=[a-dot/norm*b for a,b in zip(g,ref)];projections+=1
        apply(m,g)
    return m,dict(old_updates=old_updates,new_updates=4608-old_updates,extra_anchor_gradients=extra,projections=projections,replay_history=history)
def neural():
    old=samples(100,256,0);new=samples(200,256,1)
    # New seed families for validation/test; training retained for comparability.
    ov=samples(701,128,0);nv=samples(702,128,1);ot=samples(703,256,0);nt=samples(704,256,1)
    parent=fit(init(),old,24,1);naive=fit(copy.deepcopy(parent),new,18,2);replay=fit(copy.deepcopy(parent),old+new,9,2)
    proj,trace=protected(parent,old,new)
    def metrics(m):
        return dict(old_validation=acc(m,ov),new_validation=acc(m,nv),old_test=acc(m,ot),new_test=acc(m,nt),weights_sha256=weights(m))
    out={k:metrics(v) for k,v in [("parent",parent),("naive",naive),("replay",replay),("projected_adaptive",proj)]}
    # Task-specific isolated branch: old domain uses unchanged parent, new uses naive clone.
    # Exact preservation by construction; supplied domain oracle, doubles parameters.
    out["isolated_branch"]=dict(old_validation=out["parent"]["old_validation"],new_validation=out["naive"]["new_validation"],old_test=out["parent"]["old_test"],new_test=out["naive"]["new_test"],old_weights_sha256=weights(parent),new_weights_sha256=weights(naive))
    p=out["parent"];gates={k:(v["old_validation"]>=p["old_validation"]-1 and v["new_validation"]>=p["new_validation"]+8) for k,v in out.items() if k!="parent"}
    return dict(metrics=out,gate_pass=gates,validation_n=128,test_n=256,updates_each=4608,parameters_shared=41,parameters_isolated=82,protected_trace=trace,gate="old validation loss <=1, new gain >=8",scope="toy MLP; oracle task domain for isolated branch, unequal extra gradient compute; no native/Qwen training or general retention claim")
def minimal():
    cases=[
      ("one_missing",[[1,1]],[[2,2],[0,1]],1),
      ("two_missing",[[1,1,1]],[[2,2,2],[1,0,0],[0,1,0]],2),
      ("all_redundant",[[1,1]],[[2,2],[3,3]],None),
      ("already_identified",[[1,0],[0,1]],[[1,1]],0)]
    out=[]
    for name,base,pool,want in cases:
        n=len(base[0]);chosen=None
        for k in range(len(pool)+1):
            viable=[list(ids) for ids in itertools.combinations(range(len(pool)),k) if rank(base+[pool[i] for i in ids])==n]
            if viable:chosen=viable[0];break
        assert (len(chosen) if chosen is not None else None)==want
        out.append(dict(case=name,base_rank=rank(base),unknowns=n,minimum_additional_rows=want,chosen_indices=chosen,chosen_rows=[pool[i] for i in chosen] if chosen is not None else None,decision="HOLD_NO_RANK_GAIN" if chosen is None else "IDENTIFIABLE_WITH_SELECTED_MEASUREMENTS"))
    return out
def retina():
    # Two channels with a matched common-noise reference; authored RGB arrays.
    # Same mean brightness, local moving patch versus global illumination;
    # second observation is reference-only for common-mode subtraction.
    r=random.Random(847);rows=[]
    for label in ("local","global","identical"):
        for n in range(16):
            frames=[];reference=[]
            for t in range(8):
                noise=r.randint(-8,8);base=64+noise
                frame=[base]*64
                if t in (2,3,4):
                    if label in ("local","identical"):
                        i=(t-2)*2
                        for k in (i,i+1,i+8,i+9):frame[k]+=64
                    else:frame=[x+4 for x in frame]
                frames.append(frame);reference.append([base]*64)
            residual=[[a-b for a,b in zip(f,g)] for f,g in zip(frames,reference)]
            scalar=[sum(x)/64 for x in residual]
            spread=max(statistics.pvariance(x) for x in residual)
            centers=[]
            for x in residual:
                mass=sum(max(0,z) for z in x)
                if mass:centers.append(sum((i%8)*max(0,z) for i,z in enumerate(x))/mass)
            motion=max(centers)-min(centers) if centers else 0
            decision="LOCAL_PATTERN" if spread>10 and motion>1 else "GLOBAL_PATTERN"
            rows.append(dict(family=label,scalar=scalar,spatial_variance=spread,motion=motion,pattern=decision))
    assert len({tuple(x["scalar"]) for x in rows})==1
    # The identical family gives the same reference-corrected arrays as local.
    # Pattern recognition does not establish whether instrument or external cause produced it.
    assert all(x["pattern"]=="LOCAL_PATTERN" for x in rows if x["family"] in ("local","identical"))
    assert all(x["pattern"]=="GLOBAL_PATTERN" for x in rows if x["family"]=="global")
    return dict(rows=rows,pattern_distinguishable=32,pattern_controls=32,ambiguous_cause_pairs=16,causal_decision="HOLD",scope="synthetic 8x8 arrays with exact common-mode reference; no real video, no calibrated spectra; no causal classifier")
if __name__=="__main__":
    print(json.dumps(dict(status="R47_PLASTICITY_FIXTURES",neural=neural(),minimal=minimal(),retina=retina()),sort_keys=True),flush=True)
