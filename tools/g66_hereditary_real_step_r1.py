"""One real historical-source AdamW continuation; research-only, no MAAT or promotion."""
import hashlib, json, os, random
from pathlib import Path
import torch
from janus_model.extensions import native_continuity as c
from janus_model.extensions import generation67_proof as g67
from janus_model.extensions import native_portable as portable
from janus_model.model import ByteTokenizer
from janus_model.train_registry import load_checkpoint
from tools import conductor_live_experience_train_r1 as live
from tools import conductor_closed_learning as lane
from tools.maat_g67_parent_r1 import SOURCE, MANIFEST, read_bound, STATE_BLOB, RECEIPT_BLOB, TRAINING, TRAINING_BLOB, bind

OUT=Path("runtime/g66-hereditary-step-r1")
def need(ok,reason):
    if not ok: raise ValueError(reason)
def run():
    need(os.getenv("GITHUB_ACTIONS")=="true" and os.getenv("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.getenv("GITHUB_REF")=="refs/heads/main" and os.getenv("GITHUB_RUN_ATTEMPT")=="1","MAIN_ACTIONS_ONLY")
    c.configure()
    protocol=g67.load_protocol()
    parent=protocol["baseline"]
    receipt=read_bound(TRAINING,TRAINING_BLOB,2_000_000)
    wrapped=read_bound(SOURCE/"latest.json",STATE_BLOB,c.MAX_FILE)
    read_bound(SOURCE/"latest-receipt.json",RECEIPT_BLOB,1_000_000)
    ident=wrapped["manifest"]["identity"]
    need(receipt["candidate_checkpoint_sha256"]==parent["checkpoint_sha256"] and wrapped["manifest"]["sha256"]==MANIFEST,"PARENT_BIND")
    plan=lane.published(Path("demiurge/conductor/state/LIVE_EXPERIENCE_TRAIN_R1/plan.json"))
    rows=live.historical_rows(plan)
    need(len(rows)==65 and isinstance(rows[0]["feature"],list) and rows[0]["target"] in ("success","failure"),"REAL_SOURCE_REQUIRED")
    model,_=load_checkpoint(parent["checkpoint_path"],expected_sha256=parent["checkpoint_sha256"])
    opt=torch.optim.AdamW(model.parameters(),lr=ident["lr"],weight_decay=.01)
    sampler=torch.Generator()
    prior=c.inherit_optimizer(SOURCE,ident,MANIFEST,model,opt,sampler,alpha=1.0,beta=1.0)
    # inherit_optimizer intentionally preserves caller RNG; explicitly restore historical RNG for exact continuation.
    historical,_=c.read(SOURCE,ident,MANIFEST)
    random.setstate(historical["python_rng"])
    torch.set_rng_state(historical["torch_rng"])
    sampler.set_state(historical["batch_rng"])
    need(prior==24 and all(s["step"].item()==24 for s in opt.state.values()),"INHERITED_STEP")
    before=bind(dict(model.state_dict()))
    source=rows[0]
    ids=source["feature"]
    need(len(ids)>=3 and all(type(t) is int and 0<=t<258 for t in ids),"TRAINING_TOKENS_INVALID")
    # Supervise the recorded real success/failure label; never invent a target.
    label=ByteTokenizer.encode(source["target"])[0]
    seq=ids[-(model.config.context_length):]
    x=torch.tensor([seq],dtype=torch.long)
    y=torch.tensor([seq[1:]+[label]],dtype=torch.long)
    model.train()
    opt.zero_grad(set_to_none=True)
    _,loss=model(x,y)
    need(loss is not None and bool(torch.isfinite(loss)),"LOSS_INVALID")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
    opt.step()
    need(all(s["step"].item()==25 for s in opt.state.values()),"ADAMW_NOT_25")
    after=bind(dict(model.state_dict()))
    need(before!=after,"NO_WEIGHT_CHANGE")
    new_ident=dict(ident,steps=1,optimizer_step_offset=24)
    root=OUT/"candidate"
    trace=[{"step":1,"batch_sha256":c.batch_digest(x,y),"loss_hex":float(loss.item()).hex()}]
    saved=c.save(root,new_ident,model,opt,sampler,trace)
    reread_model,_=load_checkpoint(parent["checkpoint_path"],expected_sha256=parent["checkpoint_sha256"])
    reread_opt=torch.optim.AdamW(reread_model.parameters(),lr=ident["lr"],weight_decay=.01)
    reread_gen=torch.Generator()
    restored=c.restore(root,new_ident,saved["manifest_sha256"],reread_model,reread_opt,reread_gen)
    need(restored==trace and bind(dict(reread_model.state_dict()))==after and bind(reread_opt.state_dict())==bind(opt.state_dict()),"RESTART_READBACK_MISMATCH")
    need(all(s["step"].item()==25 for s in reread_opt.state.values()),"RESTART_STEP")
    report={"schema":"janus.g66.hereditary_real_step.r1","parent_sha256":parent["checkpoint_sha256"],"source_plan_sha256":plan["sha256"],"source_row_sha256":live.sha(source),"source_feature_sha256":live.sha(source["feature"]),"source_role":"HISTORICAL_TRAINING_ONLY","parent_adamw_step":24,"candidate_adamw_step":25,"gradient_updates":1,"weights_changed":True,"cold_readback":True,"continuity_manifest_sha256":saved["manifest_sha256"],"candidate_weights_sha256":after,"candidate_optimizer_sha256":bind(opt.state_dict()),"candidate_g67_admitted":False,"survive":"NOT_RUN","maat":"NOT_RUN","production_authority":False,"champion":"G66","g67":"HOLD"}
    report["sha256"]=g67.sha(report)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"receipt.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    print("G66_HEREDITARY_STEP="+json.dumps(report,sort_keys=True),flush=True)
if __name__=="__main__":run()
