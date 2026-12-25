"""Real paired frozen-anchor retention probe, not a five-exam MAAT PASS.
Uses immutable checkpoints and identical predeclared seeds for every candidate.
"""
import json,os
from pathlib import Path
from janus_model import train_registry as native,eval_contract
from janus_model.extensions import native_portable as portable
SHA={"G67":"f1c46522f87171c0480ace9b8a4aa004c75f38f228663a62af252cec7572c3ba",
"G68-A":"02fac827d51efabaa5849ed14e37ab67ba982cf3ff8af1588feb70e6d0f5b685",
"G68-B":"f3cdc01f10ee1b4de514b0200540c5247bf6e5e4790338e6f2ce65312cb1b3d3"}
SEEDS=(1366,1367,1368,1369)
def main():
    if os.getenv("GITHUB_ACTIONS")!="true" or os.getenv("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge":
        raise RuntimeError("ACTIONS_ONLY")
    root=Path("runtime/g68-branches")
    anchor=eval_contract.DEFAULT_ANCHOR
    identity=eval_contract.contract_identity(anchor)
    if native.sha256_file(anchor)!=identity["anchor"]["sha256"]:
        raise RuntimeError("ANCHOR_BYTES_MISMATCH")
    tokens=native.tokens(anchor)
    losses={}
    for label,sha in SHA.items():
        path=root/label/"candidate.pt"
        if native.sha256_file(path)!=sha:raise RuntimeError("CANDIDATE_HASH_MISMATCH")
        model,_=native.load_checkpoint(path,expected_sha256=sha)
        losses[label]=[native.eval_loss(model,tokens,native.EVAL_BATCHES,native.EVAL_BATCH_SIZE,seed) for seed in SEEDS]
    parent=losses["G67"]
    paired={label:[(a-b)/b for a,b in zip(values,parent)] for label,values in losses.items() if label!="G67"}
    receipt=portable.seal({"schema":"janus.maat.g68.paired_anchor_retention_probe.r1",
      "candidate_sha256":SHA,"anchor_sha256":native.sha256_file(anchor),
      "contract_sha256":identity["contract_sha256"],"predeclared_seeds":list(SEEDS),
      "paired_losses":losses,"paired_relative_regression":paired,
      "all_seeds_nonregressing_at_anchor_tolerance":{k:all(v<=eval_contract.ANCHOR_REGRESSION_TOLERANCE for v in rows) for k,rows in paired.items()},
      "source_role":"FROZEN_HISTORICAL_ANCHOR","source_isolation_proven":False,
      "protected_skill_replay_complete":False,"retention_exam":"HOLD",
      "acquisition_exam":"HOLD","full_maat":"HOLD","promotion_authority":False,
      "reason":"PAIRED_ANCHOR_IS_NOT_PROTECTED_SKILL_REPLAY_OR_UNSEEN_ACQUISITION"})
    path=root/"paired-anchor-retention-probe.json"
    path.write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n")
    print("PAIRED_RETENTION_PROBE="+json.dumps(receipt,sort_keys=True))
if __name__=="__main__":main()
