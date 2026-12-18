"""R3J independent provenance matcher. No control answers enter the trainer.

Only explicit, hash-verified source references are admissible; lexical similarity
and same-folder proximity are NOT evidence of causal provenance.
"""
import json,re,hashlib
from tools import janus_hash_crystal_matched_r1 as h

REF=re.compile(rb'(?<![0-9a-fA-F])[0-9a-fA-F]{64}(?![0-9a-fA-F])')
def refs(row):
    return {x.decode("ascii").lower() for x in REF.findall(row["raw"])}
def main():
    h.scope();q=h.validate_plan()
    fresh,fit,held,facts=h.inputs(q)
    train=fresh+fit
    parent,_,_=h.recover_parent();parent.eval()
    links=[];failures=[]
    for i,row in enumerate(facts):
        x,y,_=h.r1.fact_pair(row)
        if h.greedy(parent,x,y):continue
        failures.append({"heldout_index":i,"heldout_sha256":row["sha256"]})
        for j,src in enumerate(train):
            # Reference must be present in both source documents, or one
            # must explicitly cite the other's complete SHA256.
            shared=sorted(refs(row)&refs(src))
            direct=row["sha256"] in refs(src) or src["sha256"] in refs(row)
            if not (shared or direct):continue
            links.append({"heldout_index":i,"train_index":j,
                "heldout_sha256":row["sha256"],"train_sha256":src["sha256"],
                "evidence":"EXPLICIT_SHA256_REFERENCE" if direct else "SHARED_EXPLICIT_SHA256_REFERENCE",
                "reference_hashes":shared})
    h.NEED(not ({r["sha256"] for r in train}&{r["sha256"] for r in held+facts}),"SPLIT_LEAK")
    # Even a reference link is not a causal proof that this particular training
    # example fixes the error. It must be assessed on a fresh unseen exam.
    receipt={"schema":"janus.r3j.provenance.links.v1",
       "parent_checkpoint_sha256":q["parent"],"frozen_plan_sha256":q["sha256"],
       "failure_count":len(failures),"failures":failures,"explicit_reference_links":links,
       "explicit_reference_link_count":len(links),
       "causally_verified_error_origin_edges":0,
       "targeted_training_authorized":False,
       "control_answers_exported":False,
       "status":"HOLD_CAUSAL_PROOF_AND_UNSEEN_MAAT",
       "g66_unchanged":True,"production_authority":False}
    h.save(h.OUT/"r3j-provenance-links.json",receipt)
    print("R3J_PROVENANCE_LINKS",json.dumps({"failures":len(failures),
      "explicit_reference_links":len(links),"causally_verified":0,
      "status":receipt["status"]},sort_keys=True),flush=True)
if __name__=="__main__":main()
