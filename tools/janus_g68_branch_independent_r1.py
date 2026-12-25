"""Independent cold-restore of G68-B and paired G67/G68-A/G68-B anchor comparison.
Research-only: no model promotion, MAAT acceptance or temporal-physics claims.
"""
import json,os,random
from pathlib import Path
import torch
from janus_model import train_registry as native,eval_contract
from janus_model.extensions import native_continuity as continuity,native_portable as portable

SHA={"G67":"f1c46522f87171c0480ace9b8a4aa004c75f38f228663a62af252cec7572c3ba",
     "G68-A":"02fac827d51efabaa5849ed14e37ab67ba982cf3ff8af1588feb70e6d0f5b685",
     "G68-B":"f3cdc01f10ee1b4de514b0200540c5247bf6e5e4790338e6f2ce65312cb1b3d3"}
MANIFEST="86ee53f31642554a599f8d0aae129878716b29d93de00f9e147c23918e2e51ff"
def main():
    if os.getenv("GITHUB_ACTIONS")!="true" or os.getenv("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge":
        raise RuntimeError("INDEPENDENT_ACTIONS_ONLY")
    continuity.configure()
    root=Path("runtime/g68-branches")
    models={}
    for label,sha in SHA.items():
        path=root/label/"candidate.pt"
        if native.sha256_file(path)!=sha:raise RuntimeError(label+"_SHA256_MISMATCH")
        models[label],_=native.load_checkpoint(path,expected_sha256=sha)
    base=models["G68-B"]
    opt=torch.optim.AdamW(base.parameters(),lr=7.5e-6,weight_decay=0.01)
    gen=torch.Generator()
    folder=root/"G68-B/continuity"
    wrapper=json.loads((folder/"latest.json").read_bytes())
    manifest=wrapper["manifest"]
    if manifest["sha256"]!=MANIFEST or manifest["identity"].get("parent")!=SHA["G67"]:
        raise RuntimeError("G68_B_CONTINUITY_LINEAGE")
    ident=manifest["identity"]
    cold=type(base)(base.config)
    trace=continuity.restore(folder,ident,MANIFEST,cold,opt,gen)
    if len(trace)!=12 or ident.get("optimizer_step_offset")!=36 or {int(v["step"].item()) for v in opt.state.values()}!={48}:
        raise RuntimeError("G68_B_OPTIMIZER_INHERITANCE")
    if any(not torch.equal(v,base.state_dict()[k]) for k,v in cold.state_dict().items()):
        raise RuntimeError("G68_B_COLD_RESTORE_WEIGHTS")
    state,_=continuity.read(folder,ident,MANIFEST)
    if random.getstate()!=state["python_rng"] or not torch.equal(torch.get_rng_state(),state["torch_rng"]) or not torch.equal(gen.get_state(),state["batch_rng"]):
        raise RuntimeError("G68_B_RNG_RESTORE")
    anchor=eval_contract.DEFAULT_ANCHOR
    contract=eval_contract.contract_identity(anchor)
    tokens=native.tokens(anchor)
    seed=int(contract["anchor"]["seed"])
    losses={name:native.eval_loss(model,tokens,native.EVAL_BATCHES,native.EVAL_BATCH_SIZE,seed) for name,model in models.items()}
    relative={name:(loss-losses["G67"])/losses["G67"] for name,loss in losses.items() if name!="G67"}
    receipt=portable.seal({"schema":"janus.evolution.g68.independent_branches.r1",
      "producer_runs":{"G67":"51458053365","G68-A":"51787637938","G68-B":"51790346513"},
      "candidate_sha256":SHA,"independent_run":os.environ["GITHUB_RUN_ID"],
      "g68_b_cold_restore":"PASS","optimizer_step":48,"rng_restore":"PASS",
      "g68_b_continuity_manifest_sha256":MANIFEST,
      "anchor_sha256":native.sha256_file(anchor),"contract_sha256":contract["contract_sha256"],
      "anchor_losses":losses,"relative_regression_vs_g67":relative,
      "local_metric_ranking":sorted(losses,key=losses.get),
      "survive_status":"HOLD","maat_status":"HOLD",
      "maat_exams":{x:"HOLD" for x in ("ACQUISITION","RETENTION","APPLICATION","HEREDITY","AUTONOMY")},
      "selected_successor":None,"promotion_authority":False,
      "temporal_experiment":"NOT_EXECUTED","retrocausality":"NOT_ESTABLISHED",
      "reason":"INDEPENDENT_PROTECTED_SKILL_REPLAY_AND_FIVE_MAAT_EXAMS_NOT_COMPLETED"})
    out=root/"independent-branch-receipt.json"
    out.write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
    print(json.dumps(receipt,sort_keys=True))
if __name__=="__main__":main()
