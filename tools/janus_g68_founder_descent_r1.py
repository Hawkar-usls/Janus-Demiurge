"""Research-only founder G67 -> descendant G68, preserving the sealed optimizer and RNG."""
import json
import os
from pathlib import Path
import torch
from janus_model import train_registry as native, eval_contract
from janus_model.extensions import native_continuity as continuity, native_portable as portable

FOUNDER_SHA = "f1c46522f87171c0480ace9b8a4aa004c75f38f228663a62af252cec7572c3ba"
SOURCE_RUN = "51458053365"

def main():
    if os.getenv("GITHUB_ACTIONS") != "true" or os.getenv("GITHUB_REPOSITORY") != "Hawkar-usls/Janus-Demiurge" or os.getenv("GITHUB_REF") != "refs/heads/main":
        raise RuntimeError("MAIN_ACTIONS_ONLY")
    continuity.configure()
    source=Path("runtime/g68/source")
    out=Path("runtime/g68")
    checkpoint=source/"candidate.pt"
    if native.sha256_file(checkpoint)!=FOUNDER_SHA:
        raise RuntimeError("G67_FOUNDER_IDENTITY")
    receipt=json.loads((source/"training-receipt.json").read_bytes())
    if receipt.get("candidate_checkpoint_sha256")!=FOUNDER_SHA or receipt.get("status")!="SHADOW_RESEARCH_ONLY":
        raise RuntimeError("G67_PRODUCER_RECEIPT")
    parent,_=native.load_checkpoint(checkpoint,expected_sha256=FOUNDER_SHA)
    model=type(parent)(parent.config)
    optimizer=torch.optim.AdamW(model.parameters(),lr=7.5e-6,weight_decay=0.01)
    generator=torch.Generator()
    wrapper=json.loads((source/"continuity/latest.json").read_bytes())
    manifest=wrapper["manifest"]
    ident=manifest["identity"]
    state,_=continuity.read(source/"continuity",ident,manifest["sha256"])
    trace=continuity.restore(source/"continuity",ident,manifest["sha256"],model,optimizer,generator)
    import random
    if (len(trace)!=12 or {int(v["step"].item()) for v in optimizer.state.values()}!={36}
        or random.getstate()!=state["python_rng"]
        or not torch.equal(torch.get_rng_state(),state["torch_rng"])
        or not torch.equal(generator.get_state(),state["batch_rng"])
        or any(not torch.equal(v,parent.state_dict()[k]) for k,v in model.state_dict().items())):
        raise RuntimeError("FOUNDER_COLD_RESTORE_FAILED")
    corpus=json.loads((out/"corpus/corpus_manifest.json").read_bytes())
    train=out/"corpus/train.txt"
    holdout=out/"corpus/holdout.txt"
    anchor=eval_contract.DEFAULT_ANCHOR
    contract=eval_contract.contract_identity(anchor)
    if corpus.get("evaluation_contract_sha256")!=contract["contract_sha256"] or corpus.get("anchor_is_training_source") is not False:
        raise RuntimeError("TRAIN_EXAM_FIREWALL")
    streams=native.arxiv_sampling_streams(corpus,train)
    if not streams:
        raise RuntimeError("NO_REAL_ARXIV_TRAINING")
    training=native.tokens(train)
    model.train()
    losses=[]
    descent_trace=[]
    for i in range(12):
        x,y=native.native_training_batch(training,12,model.config.context_length,generator,i,streams)
        logits,loss=model(x,y)
        value=native.maat_guarded_step(model,optimizer,logits,loss,i+1)
        losses.append(value)
        descent_trace.append({"step":i+1,"batch_sha256":continuity.batch_digest(x,y),"loss_hex":float(value).hex()})
    if {int(v["step"].item()) for v in optimizer.state.values()}!={48}:
        raise RuntimeError("G68_OPTIMIZER_NOT_INHERITED")
    changed=sum(not torch.equal(v,parent.state_dict()[k]) for k,v in model.state_dict().items())
    if not changed or native.sha256_file(checkpoint)!=FOUNDER_SHA:
        raise RuntimeError("NO_DESCENT_OR_PARENT_CHANGED")
    meta={"parent_checkpoint_sha256":FOUNDER_SHA,"training_mode":"G67_FOUNDER_TO_G68_SHADOW",
          "production_authority":False,"promotion_authority":False,
          "source_digest":corpus["source_digest"],"source_repository":corpus["source_repository"],
          "source_commit":corpus["source_commit"],"evaluation_contract_sha256":contract["contract_sha256"]}
    native.save_checkpoint(out/"candidate.pt",model,meta,exclusive=True)
    # Seal the *descendant* optimizer and all RNG streams, not merely its weights.
    # A local 12-step trace is paired with the inherited AdamW step offset 36.
    from types import SimpleNamespace
    args=SimpleNamespace(steps=12,batch_size=12,lr=7.5e-6,train=train,holdout=holdout,
                         corpus_manifest=out/"corpus/corpus_manifest.json",anchor=anchor)
    child_identity=continuity.identity(args,FOUNDER_SHA,ident["seed"],model.config.to_dict())
    child_identity["optimizer_step_offset"]=36
    child_receipt=continuity.save(out/"continuity",child_identity,model,optimizer,generator,descent_trace)
    child_manifest=json.loads((out/"continuity/latest.json").read_bytes())["manifest"]
    if child_receipt["manifest_sha256"]!=child_manifest["sha256"]:
        raise RuntimeError("G68_CONTINUITY_RECEIPT_MISMATCH")
    # Read back sealed bytes; independent cold restore is a separate next gate.
    restored,verified=continuity.read(out/"continuity",child_identity,child_manifest["sha256"])
    if verified["step"]!=12 or len(restored["trace"])!=12:
        raise RuntimeError("G68_CONTINUITY_READBACK_FAILED")
    evidence=portable.seal({"schema":"janus.native.g68.founder_descent.r1","status":"SHADOW_RESEARCH_ONLY",
        "generation":68,"parent_generation":67,"founder_sha256":FOUNDER_SHA,
        "candidate_sha256":native.sha256_file(out/"candidate.pt"),"source_run":SOURCE_RUN,
        "exam_status":"HOLD","optimizer_step_before":36,"optimizer_step_after":48,
        "new_gradient_updates":12,"changed_tensor_count":changed,
        "descendant_continuity_manifest_sha256":child_manifest["sha256"],
        "descendant_continuity_receipt_sha256":child_receipt["sha256"],
        "founder_continuity_manifest_sha256":manifest["sha256"],
        "training_corpus_sha256":native.sha256_file(train),
        "holdout_sha256":native.sha256_file(holdout),
        "losses":losses,"production_authority":False,"champion_modified":False})
    (out/"generation-receipt.json").write_text(json.dumps(evidence,indent=2,sort_keys=True)+"\n")
    print("G68_SHADOW_CANDIDATE="+json.dumps(evidence,sort_keys=True))

if __name__=="__main__":
    main()
