"""Independent fail-closed G66 candidate custody and frozen anchor SURVIVE subcheck."""
import json,os,random
from pathlib import Path
import torch
from janus_model.extensions import native_continuity as c, generation67_proof as g67
from janus_model.train_registry import load_checkpoint
from tools.maat_g67_parent_r1 import bind
from tools.maat_g67_anchor_r1 import paired_anchor, anchor_verdict
from janus_model import eval_contract

ROOT=Path("runtime/g66-survive-handoff")
CAND=ROOT/"source"/"candidate"
def need(ok,why):
    if not ok:raise ValueError(why)
def main():
    need(os.getenv("GITHUB_ACTIONS")=="true" and os.getenv("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.getenv("GITHUB_REF")=="refs/heads/main","ACTIONS_MAIN_ONLY")
    c.configure()
    plan=g67.load_protocol()
    baseline=plan["baseline"]
    report=json.loads((ROOT/"source"/"receipt.json").read_text())
    need(report["sha256"]==g67.sha({k:v for k,v in report.items() if k!="sha256"}) and report["parent_sha256"]==baseline["checkpoint_sha256"] and report["parent_adamw_step"]==24 and report["candidate_adamw_step"]==25 and report["gradient_updates"]==1 and report["production_authority"] is False,"SOURCE_RECEIPT")
    # Independently bind the exact candidate bytes, not merely the producer's claimed SHA.
    raw=json.loads((CAND/"latest.json").read_bytes())
    ident=raw["manifest"]["identity"]
    expected=report["continuity_manifest_sha256"]
    need(raw["manifest"]["sha256"]==expected and ident.get("optimizer_step_offset")==24 and ident["steps"]==1,"SOURCE_MANIFEST")
    parent,_=load_checkpoint(baseline["checkpoint_path"],expected_sha256=baseline["checkpoint_sha256"])
    candidate,_=load_checkpoint(baseline["checkpoint_path"],expected_sha256=baseline["checkpoint_sha256"])
    optimizer=torch.optim.AdamW(candidate.parameters(),lr=ident["lr"],weight_decay=.01)
    sampler=torch.Generator()
    state=c.restore(CAND,ident,expected,candidate,optimizer,sampler)
    need(len(state)==1 and all(v["step"].item()==25 for v in optimizer.state.values()) and bind(dict(candidate.state_dict()))==report["candidate_weights_sha256"] and bind(optimizer.state_dict())==report["candidate_optimizer_sha256"],"CANDIDATE_EXACT_READBACK")
    need((CAND/"latest-receipt.json").is_file(),"CONTINUITY_RECEIPT_MISSING")
    anchor=Path(eval_contract.DEFAULT_ANCHOR)
    need(eval_contract.sha256_file(anchor)==plan["frozen_contracts"]["anchor_sha256"],"ANCHOR_DRIFT")
    # Frozen evaluation settings; this is an anchor subcheck, NOT full SURVIVE.
    contract={"seed":29,"batches":24,"batch_size":8}
    rows=paired_anchor(parent,candidate,anchor,contract)
    p=sum(x["parent_nll"] for x in rows)/len(rows)
    q=sum(x["candidate_nll"] for x in rows)/len(rows)
    limit=plan["frozen_contracts"]["protected_relative_regression_max"]
    verdict=anchor_verdict(p,q,limit)
    # These are fixed anchor partitions, not independent protected-skill panels.
    partitions=[]
    for k in range(6):
        block=rows[k*4:(k+1)*4]
        need(len(block)==4,"INCOMPLETE_ANCHOR_PARTITION")
        pp=sum(z["parent_nll"] for z in block)/4
        qq=sum(z["candidate_nll"] for z in block)/4
        partitions.append({"partition":k,"paired_batches":4,**anchor_verdict(pp,qq,limit)})
    partition_status="FAIL" if any(z["anchor_subexam"]=="FAIL" for z in partitions) else "PASS"
    out={"schema":"janus.g66.survive.handoff.r1","source_run":os.environ["SOURCE_RUN"],"source_head":os.environ["SOURCE_HEAD"],"candidate_manifest_sha256":expected,"candidate_weights_sha256":report["candidate_weights_sha256"],"optimizer_step":25,"exact_custody":"PASS","anchor":verdict,"anchor_partitions":partitions,"anchor_partition_subexam":partition_status,"protected_skill_panel":"NOT_AVAILABLE","full_survive":"HOLD","maat":"NOT_RUN","g67":"HOLD","production_authority":False}
    out["sha256"]=g67.sha(out)
    ROOT.mkdir(parents=True,exist_ok=True)
    (ROOT/"survive-anchor.json").write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")
    print("G66_SURVIVE_HANDOFF="+json.dumps(out,sort_keys=True))
if __name__=="__main__":main()
