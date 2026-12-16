"""Fresh, disjoint R2C research replication. G66 is immutable; no promotion."""
import json, sys, hashlib
import torch
from pathlib import Path
from tools import janus_hash_crystal_authorized_observer_r2b as prior
from tools import registry_assimilation_continuation_r2 as registry
base=prior.base
base.OUT=Path("runtime/hash-crystal-r2c-fresh")
base.PROTOCOL=Path("protocol/JANUS_HASH_CRYSTAL_MATCHED_R2C_FRESH.json")
registry.REGISTRY_COMMIT="f53e2ba754fb72a49b1dec398ddcaff0267a8fc7"
base.r2.REGISTRY_COMMIT=registry.REGISTRY_COMMIT
base.r2.r.REGISTRY_COMMIT=registry.REGISTRY_COMMIT
base.r2.plan_next=registry.plan_next
PREVIOUS=Path("runtime/hash-crystal-r2c-prior")
original_plan_next=registry.plan_next
def fresh_plan(rows,documents,r1_exam):
    previous=json.loads((PREVIOUS/"plan.json").read_text())
    assert previous["split"]["fresh"] and previous["split"]["source_commit"]!=registry.REGISTRY_COMMIT, "NO_NEW_SNAPSHOT"
    excluded={item["sha256"] for role in ("fresh","replay_fit","protected_held","semantic_held") for item in previous["split"][role]}
    candidates={h:row for h,row in rows.items() if h not in excluded}
    fresh,fit,held,facts=original_plan_next(candidates,documents,r1_exam)
    assert all(row["sha256"] not in excluded for row in fresh+fit+held+facts), "REUSED_SOURCE"
    return fresh,fit,held,facts
registry.plan_next=fresh_plan
base.r2.plan_next=fresh_plan
# ARTMoney-style tensor-address placement is a research analogy, not a recovered historical module.
base.ARMS=("CONTROL","POOL_HASH","STRUCTURED_I0_LAPIS_FUNDAMENTUM","ARTMANI_LAYOUT","ARTMONEY_SURVIVE")
_original_seed=base.seed_tensor
@torch.no_grad()
def layout_seed(arm,event,name,tensor):
    if arm not in ("ARTMANI_LAYOUT","ARTMONEY_SURVIVE"):
        return _original_seed(arm,event,name,tensor)
    material=bytes.fromhex(event["source_hash"])+hashlib.sha256(base.p.canonical(event["source_context"])).digest()
    digest=hashlib.sha256(b"JANUS-ARTMANI-LAYOUT-R2C\\0"+arm.encode()+material+name.encode()).digest()
    gen=torch.Generator().manual_seed(int.from_bytes(digest[:8],"big")&((1<<63)-1))
    values=torch.randn(tensor.numel(),generator=gen,dtype=tensor.dtype)*.02
    # Deterministic address placement: same marginal distribution, different spatial organization.
    order=torch.randperm(tensor.numel(),generator=gen)
    tensor.copy_(values[order].reshape(tensor.shape))
    return digest.hex()
base.seed_tensor=layout_seed
old_capture=prior.capture
def capture_distinct():
    event=old_capture()
    previous=json.loads((PREVIOUS/"event.json").read_text())
    if event["source_hash"]==previous.get("source_hash"):
        raise ValueError("DUPLICATE_EVENT")
    return event
prior.capture=capture_distinct
# Historical observer resolves module globals at call time; patching capture preserves its bounded socket protocol.
prior.SAFE.add("DUPLICATE_EVENT")
if __name__=="__main__":
    {"freeze":base.freeze,"observe":prior.observe,"train":base.train,"exam":base.exam}[sys.argv[1]]()
