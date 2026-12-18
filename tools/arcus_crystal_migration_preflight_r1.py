"""ARCUS × Crystal: isolated real-checkpoint migration preflight, no promotion."""
import json, tempfile, math
from pathlib import Path
from tools import conductor_hereditary_civilization_r1 as g1
from tools import conductor_hereditary_successor_r1 as g2
from tools import conductor_closed_learning as lane
from tools.arcus_elastic_context import plan_context, BOOTSTRAP_CAP

def main():
    import torch
    from janus_model import train_registry as n
    from tools.demiurge_agent_r53 import tensors
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    recovery, feedback = g1.published_recovery()
    if recovery is None:
        print("ARCUS_CRYSTAL HOLD_NO_VERIFIED_RECOVERY")
        return
    with tempfile.TemporaryDirectory(prefix="arcus-crystal-") as tmp:
        models=g1.historical_models(recovery,Path(tmp),n)
        for agent, parent in models.items():
            old=parent.config.context_length
            decision=plan_context(old,[old+5],attention_pairs=BOOTSTRAP_CAP**2,
                                  checkpoint_limit=BOOTSTRAP_CAP)
            if decision["chosen"]<=old or decision["over_budget_inputs"]:
                print("ARCUS_CRYSTAL HOLD_BUDGET",agent,json.dumps(decision))
                continue
            probe=torch.tensor([[1,2,3,4]],dtype=torch.long)
            before=tensors(parent)
            with torch.no_grad():
                logits_before=parent(probe)
                expanded,record=g2.t.elastic_parent(parent,probe,decision["chosen"])
                logits_after=expanded(probe)
            def extract(v):
                if isinstance(v,torch.Tensor): return v
                if hasattr(v,"logits"): return v.logits
                if isinstance(v,(tuple,list)): return extract(v[0])
                raise ValueError("ARCUS_UNKNOWN_FORWARD")
            same=torch.equal(extract(logits_before),extract(logits_after))
            unchanged=tensors(parent)==before
            # This historical recovery has checkpointed model weights, but
            # does not itself attest a transferred AdamW optimizer.
            status="HOLD_OPTIMIZER_CUSTODY_AND_INDEPENDENT_MAAT"
            print("ARCUS_CRYSTAL_RECEIPT",json.dumps({
                "agent":agent,"parent_context":old,"chosen_context":decision["chosen"],
                "historical_weights_unchanged":unchanged,
                "old_context_logits_exact":same,"migration":record,
                "optimizer_moments_verified":False,"independent_maat":False,
                "hash_seed_arm_executed":False,"status":status},sort_keys=True,default=str))
            if not unchanged or not same:
                raise ValueError("ARCUS_RETENTION_FAIL")
if __name__=="__main__": main()
