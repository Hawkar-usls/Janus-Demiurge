"""Independent G68 versus founder G67 frozen-anchor SURVIVE diagnostic.

Never conflates a local loss comparison with five-exam MAAT or retrocausality.
"""
import json
import os
from pathlib import Path
from janus_model import train_registry as native, eval_contract
from janus_model.extensions import native_continuity as continuity, native_portable as portable

G67="f1c46522f87171c0480ace9b8a4aa004c75f38f228663a62af252cec7572c3ba"
G68="02fac827d51efabaa5849ed14e37ab67ba982cf3ff8af1588feb70e6d0f5b685"
def main():
    if os.getenv("GITHUB_ACTIONS")!="true" or os.getenv("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge":
        raise RuntimeError("INDEPENDENT_GITHUB_ACTIONS_REQUIRED")
    root=Path("runtime/g68-independent")
    p=root/"founder/candidate.pt"
    c=root/"descendant/candidate.pt"
    if native.sha256_file(p)!=G67 or native.sha256_file(c)!=G68:
        raise RuntimeError("IMMUTABLE_CANDIDATE_IDENTITY_MISMATCH")
    founder,_=native.load_checkpoint(p,expected_sha256=G67)
    child,_=native.load_checkpoint(c,expected_sha256=G68)
    anchor=eval_contract.DEFAULT_ANCHOR
    contract=eval_contract.contract_identity(anchor)
    stream=native.tokens(anchor)
    seed=int(contract["anchor"]["seed"])
    a=native.eval_loss(founder,stream,native.EVAL_BATCHES,native.EVAL_BATCH_SIZE,seed)
    b=native.eval_loss(child,stream,native.EVAL_BATCHES,native.EVAL_BATCH_SIZE,seed)
    regression=(b-a)/a
    threshold=0.0005
    violation=regression>threshold
    result=portable.seal({"schema":"janus.g68.independent_survive_maat_entry.r1",
      "generation":68,"parent_generation":67,"parent_sha256":G67,"candidate_sha256":G68,
      "producer_run":"51787637938","independent_run":os.environ["GITHUB_RUN_ID"],
      "anchor_sha256":native.sha256_file(anchor),"evaluation_contract_sha256":contract["contract_sha256"],
      "anchor_parent_loss":a,"anchor_candidate_loss":b,"relative_regression":regression,
      "relative_regression_limit":threshold,
      "anchor_nonregression":"FAIL" if violation else "PASS_LOCAL_METRIC_ONLY",
      "survive_status":"FAIL" if violation else "HOLD",
      "maat_exams":{k:"HOLD" for k in ("ACQUISITION","RETENTION","APPLICATION","HEREDITY","AUTONOMY")},
      "maat_status":"HOLD","temporal_prediction_status":"NOT_TESTED",
      "physical_retrocausality":"NOT_ESTABLISHED","promotion_authority":False,
      "reason":"ANCHOR_REGRESSION" if violation else "INDEPENDENT_PROTECTED_SKILL_REPLAY_AND_FIVE_MAAT_EXAMS_MISSING"})
    out=root/"survive-maat.json"
    out.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print(json.dumps(result,sort_keys=True))
if __name__=="__main__":
    main()
