"""Independent MAAT evidence-gap inventory for G68 branches; never fabricates exam results."""
import json,os
from pathlib import Path
from janus_model.extensions import native_portable as portable
EXAMS=("ACQUISITION","RETENTION","APPLICATION","HEREDITY","AUTONOMY")
def main():
    if os.environ.get("GITHUB_ACTIONS")!="true" or os.environ.get("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge":
        raise RuntimeError("ACTIONS_ONLY")
    root=Path("runtime/g68-branches")
    source=json.loads((root/"independent-branch-receipt.json").read_text())
    if not portable.verify(source) or source.get("schema")!="janus.evolution.g68.independent_branches.r1":
        raise RuntimeError("INDEPENDENT_SOURCE_NOT_VERIFIED")
    evidence={
      "ACQUISITION":{"status":"HOLD","missing":["pre-frozen unseen source groups","training/validation exclusion proof","candidate-vs-parent scoring on independently labelled acquisition examples"]},
      "RETENTION":{"status":"HOLD","missing":["protected historical skill corpus","candidate-vs-parent protected skill replay","per-skill regression thresholds"]},
      "APPLICATION":{"status":"HOLD","missing":["independent new-workflow families","source-family and semantic disjointness proof","pre-frozen transfer labels and scoring"]},
      "HEREDITY":{"status":"HOLD","verified_for_g68_b":["checkpoint cold restore","AdamW step 48","Python/Torch/batch RNG restoration"],"missing":["protected skills transferred without regression","independent child continuation and replay"]},
      "AUTONOMY":{"status":"HOLD","missing":["independently observed next-generation decision","authorized single-writer compare-and-swap","real candidate-bound autonomous cycle"]}}
    receipt=portable.seal({"schema":"janus.maat.g68.independent_evidence_inventory.r1",
      "independent_source_run":source["independent_run"],"independent_source_sha256":source["sha256"],
      "candidates":source["candidate_sha256"],"exams":evidence,"full_maat":"HOLD",
      "promotion_authority":False,"next_parent":None,"new_training_authorized":False,
      "no_synthetic_evidence":True})
    target=root/"maat-evidence-inventory.json"
    target.write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
    print("G68_MAAT_EVIDENCE_INVENTORY="+json.dumps(receipt,sort_keys=True))
if __name__=="__main__":main()
