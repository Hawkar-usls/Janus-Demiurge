"""R2.8: real measured intervention data -> train a bounded native causal specialist.
The incumbent native model remains frozen; new weights belong only to a shadow head.
No generated labels, model-text execution, production promotion, or API spending.
"""
import argparse, hashlib, json, random, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from torch import nn
from janus_model.model import ByteTokenizer
from janus_model.train_registry import load_checkpoint, tokens, eval_loss, promotion_gate
from janus_model.eval_contract import DEFAULT_ANCHOR
from janus_model.extensions import temporal_address as temporal
from swarm_optimizer import SwarmOptimizer

SOURCE_RUN=48426860106
PARENT_BLOB="ca774f8e440be4aa7277eea89fb9a2b80c8d4f98"
SEALS={41:"787aef38f5ebdb4c3fe3d763f708660a4c85d9579569795dbc0ace794f5da2bf",83:"c158ee74254533a6f20c75d00ebdbc00c5a55537497f2b76ef00181224503dc8"}
FEATURES=("membership_grew","initial_even","payload_even")
STEPS=160
SEED=28041

def req(ok,msg):
    if not ok: raise ValueError(msg)
def sha(raw): return hashlib.sha256(raw).hexdigest()
def file_sha(p): return sha(p.read_bytes())
def dump(p,obj): p.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n")
def state_digest(model):
    return temporal.digest({k:sha(v.detach().cpu().contiguous().numpy().tobytes()) for k,v in sorted(model.state_dict().items())})
def load_report(folder,seed):
    p=folder/f"seed{seed}.json"
    r=json.loads(p.read_bytes())
    req(temporal.verified(r) and r["sha256"]==SEALS[seed] and r["seed"]==seed,"SOURCE_REPORT")
    d=r["r2_6_causal_discovery"]
    req(d["status"]=="BOUNDED_CAUSAL_DISCOVERY_PASS" and d["validation"]["status"]=="HELDOUT_RULE_PASS","SOURCE_DISCOVERY")
    req(d["r2_7_scientific_cycle"]["status"]=="LOCAL_SCIENTIFIC_CYCLE_PASS","SOURCE_SCIENCE")
    return d

def parent():
    path=ROOT/"janus_model/checkpoints/promoted.pt"
    raw=path.read_bytes()
    req(hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==PARENT_BLOB,"PARENT_DRIFT")
    model,_=load_checkpoint(path,expected_sha256=sha(raw))
    model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    return model,sha(raw)

@torch.no_grad()
def encode(model,rows):
    req(all(set(r["features"])==set(FEATURES) and all(type(v) is bool for v in r["features"].values()) for r in rows),"FEATURES")
    bits=torch.tensor([[float(r["features"][k]) for k in FEATURES] for r in rows])
    # No outcome or case identity enters the native model.
    ids=torch.tensor([ByteTokenizer.encode("m=%d;i=%d;p=%d"%tuple(v),bos=True) for v in bits.tolist()])
    logits,_=model(ids)
    z=logits[:,-1,:]
    z=(z-z.mean(dim=1,keepdim=True))/(z.std(dim=1,keepdim=True)+1e-6)
    return torch.cat((bits,z),dim=1)
def head(dim,seed=SEED):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(dim,8),nn.Tanh(),nn.Linear(8,1))
def labels(rows,heldout=False):
    values=[r["observed_effect"] if heldout else int(r["after"])-int(r["before"]) for r in rows]
    req(all(v in (0,1) for v in values),"UNSUPPORTED_EFFECT")
    return torch.tensor(values,dtype=torch.float32)
@torch.no_grad()
def measure(h,x,y):
    logits=h(x).flatten()
    pred=(logits>=0).to(y.dtype)
    return {"correct":int((pred==y).sum()),"total":len(y),"nll":float(nn.functional.binary_cross_entropy_with_logits(logits,y)),
            "predictions":pred.int().tolist()}
def anchor(model):
    return eval_loss(model,tokens(DEFAULT_ANCHOR),4,4,28029)
def train(a):
    d=load_report(a.source,41)
    rows=d["observations"]
    req(len(rows)==32 and all(r["rollback_exact"] for r in rows),"SOURCE_ROWS")
    model,parent_sha=parent()
    before=state_digest(model); old=anchor(model)
    x=encode(model,rows); y=labels(rows)
    # Balanced deterministic split over measured intervention cases, not target outcomes.
    train_idx=list(range(24)); val_idx=list(range(24,32))
    req(len(set(y[train_idx].tolist()))==len(set(y[val_idx].tolist()))==2,"SPLIT")
    random.seed(SEED)
    swarm=SwarmOptimizer(n_particles=2,lr_range=(0.01,0.03),n_embd_options=[64],n_head_options=[4],n_layer_options=[2])
    candidates=[]
    for i in range(2):
        config,idx=swarm.ask()
        h=head(x.shape[1]); initial=state_digest(h)
        start=measure(h,x[train_idx],y[train_idx])
        opt=torch.optim.AdamW(h.parameters(),lr=config["lr"],weight_decay=0.0)
        for _ in range(STEPS):
            opt.zero_grad()
            loss=nn.functional.binary_cross_entropy_with_logits(h(x[train_idx]).flatten(),y[train_idx])
            loss.backward(); opt.step()
        validation=measure(h,x[val_idx],y[val_idx])
        swarm.tell(idx,-validation["nll"])
        req(state_digest(h)!=initial,"NO_WEIGHT_CHANGE")
        candidates.append((h,{"slot":idx,"lr":config["lr"],"initial_weights":initial,"trained_weights":state_digest(h),
                             "before_train":start,"after_train":measure(h,x[train_idx],y[train_idx]),"validation":validation}))
    h,chosen=min(candidates,key=lambda v:v[1]["validation"]["nll"])
    req(state_digest(model)==before and anchor(model)==old,"PARENT_REGRESSION")
    a.out.mkdir(parents=True,exist_ok=True)
    torch.save(h.state_dict(),a.out/"specialist.pt")
    manifest=temporal.seal({"schema":"janus.monkey.r28.shadow_training.v1","source_run":SOURCE_RUN,"source_seal":SEALS[41],
        "parent_sha256":parent_sha,"parent_state_sha256":before,"anchor_before":old,"anchor_after":old,
        "features":list(FEATURES),"head_dim":x.shape[1],"head_parameters":sum(p.numel() for p in h.parameters()),
        "chosen":chosen,"candidates":[v[1] for v in candidates],"swarm_state":swarm.get_spiral_state(),
        "swarm_lineage_sha256":temporal.digest([r["fingerprint"] for r in swarm.lineage]),
        "steps_total":2*STEPS,"training_cases":24,"validation_cases":8,
        "specialist_file_sha256":file_sha(a.out/"specialist.pt"),"native_backbone_frozen":True,
        "production_admission":False,"paid_calls":0})
    dump(a.out/"manifest.json",manifest)
    print(json.dumps({"status":"SHADOW_WEIGHTS_TRAINED","steps":manifest["steps_total"],"parameters":manifest["head_parameters"],"chosen":chosen},sort_keys=True))
def exam(a):
    # Held-out target comes from a different seed and different real component.
    manifest=json.loads((a.checkpoint/"manifest.json").read_bytes())
    req(temporal.verified(manifest) and manifest["source_seal"]==SEALS[41],"TRAIN_MANIFEST")
    p=a.checkpoint/"specialist.pt"
    req(file_sha(p)==manifest["specialist_file_sha256"],"SPECIALIST_FILE")
    model,parent_sha=parent()
    req(parent_sha==manifest["parent_sha256"] and state_digest(model)==manifest["parent_state_sha256"],"PARENT")
    d=load_report(a.source,83)
    rows=d["heldout"]; req(len(rows)==32,"HELDOUT")
    x=encode(model,rows); y=labels(rows,True)
    h=head(x.shape[1]); frozen=measure(h,x,y)
    h.load_state_dict(torch.load(p,map_location="cpu",weights_only=True),strict=True)
    req(state_digest(h)==manifest["chosen"]["trained_weights"],"SPECIALIST_STATE")
    trained=measure(h,x,y)
    # Historical algorithm, same measured inputs, no learning or oracle outcome read.
    source_rule=load_report(a.source,41)["discovery"]["rule"]
    rule_preds=[int(source_rule["predicted_effect_active"] if r["features"][source_rule["feature"]]==source_rule["active"] else source_rule["predicted_effect_inactive"]) for r in rows]
    algorithm=sum(int(v==int(t)) for v,t in zip(rule_preds,y.tolist()))
    old_rows=load_report(a.source,83)["observations"]
    old_x=encode(model,old_rows); old_y=labels(old_rows)
    retention=measure(h,old_x,old_y)
    old_control=[int(source_rule["predicted_effect_active"] if r["features"][source_rule["feature"]]==source_rule["active"] else source_rule["predicted_effect_inactive"]) for r in old_rows]
    losses=sum(int(b==int(t) and p!=int(t)) for b,p,t in zip(old_control,retention["predictions"],old_y.tolist()))
    now=anchor(model)
    req(now==manifest["anchor_after"] and state_digest(model)==manifest["parent_state_sha256"],"BACKBONE_RETENTION")
    gate=promotion_gate(candidate_loss=trained["nll"],incumbent_loss=frozen["nll"],candidate_anchor_loss=now,incumbent_anchor_loss=manifest["anchor_before"])
    status="SHADOW_PASS" if trained["correct"]>=algorithm and trained["correct"]>frozen["correct"] and losses==0 and gate["promote"] else "SHADOW_HOLD"
    report=temporal.seal({"schema":"janus.monkey.r28.shadow_exam.v1","status":status,"training_manifest":manifest["sha256"],"source_run":SOURCE_RUN,
        "heldout_target":"ModuleIntegrator.update","heldout_seed":83,"frozen_head":frozen,"trained_head":trained,
        "algorithm_correct":algorithm,"total":len(rows),"old_eventbus_retention":retention,"old_skill_losses":losses,
        "native_anchor_before":manifest["anchor_before"],"native_anchor_after":now,"parent_unchanged":True,
        "original_native_promotion_gate":gate,"swarm_optimizer_executed":True,"autodidact_training_adapter_only":True,
        "akinator_original_connected":False,"samurai_original_connected":False,"production_admission":False,"gs_delta":0,"paid_calls":0})
    a.out.mkdir(parents=True,exist_ok=True); dump(a.out/"exam.json",report)
    print(json.dumps(report,sort_keys=True))

def main():
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["train","exam"]);p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--checkpoint",type=Path)
    a=p.parse_args(); (train if a.mode=="train" else exam)(a)
if __name__=="__main__":main()
