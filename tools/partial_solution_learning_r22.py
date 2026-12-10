"""R2.2: learn from verified fragments of actually failed sequence predictions.
Original PartialSolutionMemory, AdaptiveTransformer, AGAPE protected learner.
Controlled synthetic benchmark; no production or independent SNAP admission.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, os, random, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from janus_core.convergence_engine import PartialSolutionMemory
from spiral_evolution import SpiralLedger
from trainer import AdaptiveTransformer
from tools.cloud_ancestral_r21 import digest_state, train

def verify_donor(root):
    manifest=json.loads((root/"manifest.json").read_text())
    for name,expected in manifest["files"].items():
        raw=(root/"agape"/name).read_bytes()
        material=b"blob "+str(len(raw)).encode()+b"\0"+raw
        actual=hashlib.sha256(material).hexdigest() if len(expected)==64 else hashlib.sha1(material).hexdigest()
        if actual!=expected: raise ValueError("DONOR_BLOB_MISMATCH:"+name)
    return manifest

def expanded_data():
    # Enumerate unique initial states; fixed new split before downstream fitting.
    rng=random.Random(4619)
    starts=[(a,b) for a in range(32) for b in range(32)]
    rng.shuffle(starts)
    rows=[]
    for a,b in starts[:832]:
        seq=[a,b]
        for _ in range(7): seq.append((seq[-1]+seq[-2])%32)
        rows.append(seq)
    return tuple(torch.tensor(x,dtype=torch.long) for x in (rows[:256],rows[256:464],rows[464:672],rows[672:752],rows[752:]))

def fresh(state):
    m=AdaptiveTransformer(16,2,1,block_size=8).cpu()
    m.load_state_dict(state)
    return m

def loss_on(m,rows):
    m.eval()
    with torch.no_grad():
        p=m(rows[:,:-1])
        return float(F.cross_entropy(p.reshape(-1,32),rows[:,1:].reshape(-1))),float((p.argmax(-1)==rows[:,1:]).float().mean())

def fragments(parent,rows,offset):
    parent.eval()
    with torch.no_grad():
        logits=parent(rows[:,:-1]); prob=logits.softmax(-1); pred=logits.argmax(-1)
    memory=PartialSolutionMemory(max_size=16)
    failures=0; by_id={}
    for i,row in enumerate(rows):
        correct=pred[i].eq(row[1:])
        n=int(correct.sum())
        if n==len(correct): continue
        failures+=1
        if not n: continue
        ident=offset+i
        # Only positions independently checked against the generated recurrence.
        f={str(ident)+":"+str(j):int(pred[i,j]) for j in range(len(correct)) if bool(correct[j])}
        for key,value in f.items(): assert value==int(row[1+int(key.split(":")[1])])
        memory.store(f,n/len(correct))
        by_id[ident]=(row, float(prob[i].max(-1).values.mean()))
    records=memory.fragments.all_items()
    pairs=[]
    for i in range(0,len(records)-1,2):
        a,b=records[i],records[i+1]
        # The original merge averages overlapping keys; prohibit them.
        assert not (set(a["fragment"]) & set(b["fragment"]))
        pair_memory=PartialSolutionMemory(max_size=2)
        pair_memory.store(copy.deepcopy(a["fragment"]),a["score"])
        pair_memory.store(copy.deepcopy(b["fragment"]),b["score"])
        merged=pair_memory.recombine()
        assert merged=={**a["fragment"],**b["fragment"]}
        ids=sorted({int(k.split(":")[0]) for k in merged})
        batch=torch.stack([by_id[k][0] for k in ids])
        mask=torch.zeros((2,8),dtype=torch.bool)
        for k,v in merged.items():
            task,pos=map(int,k.split(":")); n=ids.index(task)
            assert int(batch[n,pos+1])==v
            mask[n,pos]=True
        coverage=float(mask.float().mean())
        confidence=float(np.mean([by_id[k][1] for k in ids]))
        positions=mask.float().mean(0).numpy()
        feature=np.zeros(2048,np.float32)
        feature[:10]=[coverage,confidence,*positions.tolist()]
        pairs.append({"batch":batch,"mask":mask,"features":feature,"coverage":coverage,"ids":ids,"fragment":merged})
    assert len(records)==memory.spiral_turn
    return pairs,{"failed_tasks":failures,"verified_partial_tasks":len(records),"archived":len(memory.fragments.archive),"recombined_pairs":len(pairs),"records":records}

def update(m,opt,batch,mask):
    m.train(); opt.zero_grad(set_to_none=True)
    logits=m(batch[:,:-1])
    loss=F.cross_entropy(logits[mask],batch[:,1:][mask])
    if not torch.isfinite(loss): raise ValueError("NONFINITE_LOSS")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    opt.step()

def control(base,n,seed):
    g=torch.Generator().manual_seed(seed)
    batch=base[torch.randperm(len(base),generator=g)[:2]]
    mask=torch.zeros(16,dtype=torch.bool)
    mask[torch.randperm(16,generator=g)[:n]]=True
    return batch,mask.reshape(2,8)

def trial(state,base,pair,seed,intervention,steps=2):
    torch.manual_seed(seed)
    model=fresh(state); opt=torch.optim.SGD(model.parameters(),lr=.02)
    for step in range(steps):
        torch.manual_seed(seed+step+1000)
        if intervention:
            batch,mask=pair["batch"],pair["mask"]
        else:
            batch,mask=control(base,int(pair["mask"].sum()),seed+step)
        update(model,opt,batch,mask)
    return model

def arm(state,base,chosen,seed,use_memory):
    torch.manual_seed(seed)
    model=fresh(state); opt=torch.optim.Adam(model.parameters(),lr=.001)
    supervised=0
    for step,pair in enumerate(chosen):
        torch.manual_seed(seed+step+1000)
        batch,mask=control(base,int(pair["mask"].sum()),seed+step)
        if use_memory: batch,mask=pair["batch"],pair["mask"]
        update(model,opt,batch,mask); supervised+=int(mask.sum())
    return model,supervised

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--donor",type=Path,required=True);args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);random.seed(622);np.random.seed(622)
    donor=verify_donor(args.donor)
    sys.path.insert(0,str((args.donor/"agape").resolve()))
    from protected_plasticity import init,train as agape_train,paramhash
    from value_learning import predict
    base,acquisition,transfer,cal,test=expanded_data()
    sets=[set(map(tuple,t.tolist())) for t in (base,acquisition,transfer,cal,test)]
    assert all(not a&b for i,a in enumerate(sets) for b in sets[i+1:])
    initial,parent_state=train({"lr":.001,"gain":1.,"temperature":1.},622,base,cal,steps=192)
    parent=fresh(parent_state);parent_hash=digest_state(parent_state)
    old_test=loss_on(parent,test)
    train_pairs,audit_a=fragments(parent,acquisition,1000)
    eval_pairs,audit_b=fragments(parent,transfer,2000)
    report={"schema":"janus.partial_solution_learning.r22.v1","source_commit":os.environ.get("GITHUB_SHA"),"donor":donor,"benchmark":"synthetic modular recurrence, disjoint exact sequences; not production tasks","parent":initial,"parent_hash":parent_hash,"parent_test":old_test,"acquisition":audit_a,"transfer":audit_b,"independent_ego_snap":False,"native_autodidact_organ_connected":False,"native_training_donor":"trainer.AdaptiveTransformer","promotion":False,"gs_delta":0,"paid_api_calls":0}
    def save():
        (args.out/"receipt.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    if len(train_pairs)<8 or len(eval_pairs)<8:
        report["status"]="HOLD_INSUFFICIENT_VERIFIED_FRAGMENTS";save();print(report["status"]);return
    observed=[]
    for i,pair in enumerate(train_pairs):
        seed=5000+i
        c=trial(parent_state,base,pair,seed,False)
        t=trial(parent_state,base,pair,seed,True)
        loss_c=loss_on(c,cal)[0];loss_t=loss_on(t,cal)[0]
        observed.append({"ids":pair["ids"],"control_loss":loss_c,"intervention_loss":loss_t,"delta":loss_c-loss_t,"label":int(loss_t<loss_c),"supervised_tokens_per_step":int(pair["mask"].sum())})
    y=np.array([z["label"] for z in observed],np.float32)
    report["paired_calibration"]=observed
    if len(set(y.tolist()))!=2:
        report["status"]="HOLD_AGAPE_CLASS_SUPPORT";save();print(report["status"]);return
    x=np.stack([z["features"] for z in train_pairs])
    pars=init(np.random.default_rng(622));h0=paramhash(pars)
    agape_train(pars,x,y,622,epochs=48)
    h1=paramhash(pars);assert h0!=h1
    np.savez_compressed(args.out/"agape_utility_candidate.npz",w=pars[0],b=pars[1],v=pars[2],c=pars[3])
    with np.load(args.out/"agape_utility_candidate.npz",allow_pickle=False) as z:
        assert paramhash([z[k] for k in ("w","b","v","c")])==h1
    probs=predict(np.stack([z["features"] for z in eval_pairs]),*pars)[1]
    assert np.isfinite(probs).all()
    k=min(8,len(eval_pairs)//2)
    order=sorted(range(len(eval_pairs)),key=lambda i:(-float(probs[i]),i))
    rule=sorted(range(len(eval_pairs)),key=lambda i:(-eval_pairs[i]["coverage"],i))
    rng=random.Random(623);rand=rng.sample(range(len(eval_pairs)),k)
    selected={"agape":order[:k],"coverage_rule":rule[:k],"random":rand}
    report["agape"]={"before":h0,"after":h1,"training_examples":len(y),"positive":int(y.sum()),"held_transfer_forecasts":[{"ids":p["ids"],"predicted_probability":float(v)} for p,v in zip(eval_pairs,probs)],"feature_contract":"observable mask coverage, confidence, per-position coverage; not ethics labels"}
    report["selection"]=selected
    # Match supervised token counts for each paired control. Rule/random use
    # their own paired controls because fragment coverage differs.
    ledger=SpiralLedger("PARTIAL_SOLUTION_R22")
    results=[];weights={}
    for seed in (624,625,626):
        row={"seed":seed,"arms":{}}
        for name,indices in selected.items():
            chosen=[eval_pairs[i] for i in indices]
            c,nc=arm(parent_state,base,chosen,seed,False)
            t,nt=arm(parent_state,base,chosen,seed,True)
            assert nc==nt and digest_state(parent_state)==parent_hash
            cl,ca=loss_on(c,test);tl,ta=loss_on(t,test)
            cs,ts=c.state_dict(),t.state_dict()
            result={"control_loss":cl,"candidate_loss":tl,"loss_gain":cl-tl,"control_accuracy":ca,"candidate_accuracy":ta,"supervised_tokens":nt,"steps":len(chosen),"control_sha256":digest_state(cs),"candidate_sha256":digest_state(ts),"parent_preserved":True}
            row["arms"][name]=result
            weights[str(seed)+"-"+name]={"control":cs,"candidate":ts}
            ledger.ascend(state_before={"parent":parent_hash},candidate_state={"sha256":result["candidate_sha256"]},active_state_after={"parent":parent_hash},score_before=-cl,score_candidate=-tl,promoted=False,lessons=["research-only; preserve parent"])
        results.append(row)
    torch.save(weights,args.out/"candidate_weights.pt")
    restored=torch.load(args.out/"candidate_weights.pt",map_location="cpu",weights_only=True)
    for row in results:
        for name,r in row["arms"].items():
            for key in ("control","candidate"):
                assert digest_state(restored[str(row["seed"])+"-"+name][key])==r[key+"_sha256"]
    report["heldout"]=results
    report["spiral"]=[t.to_dict() for t in ledger.turns]
    report["weights_reload_equal"]=True
    report["candidate_weights_file_sha256"]=hashlib.sha256((args.out/"candidate_weights.pt").read_bytes()).hexdigest()
    report["parent_preserved"]=digest_state(parent_state)==parent_hash
    report["status"]="CANDIDATE_GAIN" if all(r["arms"]["agape"]["loss_gain"]>0 and r["arms"]["agape"]["candidate_accuracy"]>=r["arms"]["agape"]["control_accuracy"] and r["arms"]["agape"]["loss_gain"]>max(r["arms"]["random"]["loss_gain"],r["arms"]["coverage_rule"]["loss_gain"]) for r in results) else "HOLD_OR_ROLLBACK"
    report["limitations"]=["Controlled synthetic recurrence, no production task or family-level external holdout.","Historical successful fragments are checked by a known verifier; unknown fragments are not trained.","Paired controls match updates and supervised tokens, cross-policy fragment token counts may differ.","AGAPE learner reused on new utility labels; production AGAPE weights unchanged.","Native AUTODIDACT organ interface not connected, original Demiurge neural trainer used.","No independent EGO/SNAP or GS admission."]
    save()
    print(json.dumps({"status":report["status"],"acquisition":len(train_pairs),"transfer":len(eval_pairs),"heldout":results,"promotion":False}))
if __name__=="__main__": main()
