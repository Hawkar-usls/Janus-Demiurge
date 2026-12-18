"""R3J: evidence-gated G66 error-to-training provenance audit.

Read-only independent pretraining audit; no synthetic labels, no production promotion.
A HOLD is a valid audit result, not a training authorization.
"""
import json
from tools import janus_hash_crystal_matched_r1 as h

def main():
    h.scope()
    q=h.validate_plan()
    fresh,fit,held,facts=h.inputs(q)
    parent,opt,_=h.recover_parent()
    parent.eval()
    fact_batches=[h.r1.fact_pair(row) for row in facts]
    failures=[]
    for index,(row,(x,y,meta)) in enumerate(zip(facts,fact_batches)):
        exact=bool(h.greedy(parent,x,y))
        if not exact:
            failures.append({"heldout_index":index,
                             "source_sha256":row["sha256"],
                             "baseline_free_exact":False})
    train_hashes={r["sha256"] for r in fresh+fit}
    held_hashes={r["sha256"] for r in held+facts}
    h.NEED(not (train_hashes & held_hashes),"R3J_LEAKAGE")
    h.NEED(len(train_hashes)==len(fresh)+len(fit),"R3J_TRAIN_DUPLICATES")
    # Similarity is not provenance: no per-error source edge may be invented.
    # Training may proceed under the existing frozen protocol, but it must not
    # be advertised as causal error-targeted R3J without independently bound edges.
    receipt={"schema":"janus.r3j.g66.error_origin.preflight.v1",
             "parent_checkpoint_sha256":q["parent"],
             "frozen_plan_sha256":q["sha256"],
             "heldout_failures":failures,
             "train_source_hashes":sorted(train_hashes),
             "heldout_source_hashes":sorted(held_hashes),
             "disjoint":True,"verified_error_to_train_origin_edges":0,
             "targeted_r3j_training_authorized":False,
             "status":"HOLD_NO_VERIFIED_ERROR_ORIGIN_EDGES",
             "g66_unchanged":True,"production_authority":False,
             "formal_maat_five_axis_pass":False}
    h.save(h.OUT/"r3j-error-origin-preflight.json",receipt)
    print("R3J_ERROR_ORIGIN_PREFLIGHT",json.dumps({
        "heldout_failures":len(failures),"verified_edges":0,
        "status":receipt["status"],"disjoint":True},sort_keys=True),flush=True)
if __name__=="__main__":main()
