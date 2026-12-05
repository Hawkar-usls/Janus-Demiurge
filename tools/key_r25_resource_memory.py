"""KEY R2.5: verify real resource evidence and keep authority separate.
Candidate shared-budget CAS transition (no production write or execution).
"""
import hashlib,json,re,unittest,sys,copy
from pathlib import Path
PROVIDERS={"tavily","firecrawl","nvidia","modal"}
def digest(d):return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()).hexdigest()
def check_memory(root,history):
    d=json.loads((root/"protocol/KEY_RESOURCE_ROUTE_MEMORY.json").read_text())
    assert d["record_count"]==len(d["records"])==4 and d["training_eligible_count"]==0
    assert d["authority"]=={"external_execution":False,"training":False,"production":False,"independent_snap":False,"gs_delta":None}
    for rec in d["records"]:
        p=rec["receipt"]
        assert re.fullmatch(r"key-history/metabolism/[0-9]+-(?:nvidia|firecrawl|r25-1b|r25-8b)\.json",p)
        receipt=json.loads((history/p).read_text()); h=receipt.pop("receipt_sha256")
        assert digest(receipt)==h==rec["receipt_sha256"]
        assert receipt["provider"]==rec["provider"] and receipt["training_admitted"] is False
        if rec["phase"]=="R2.5":
            assert receipt["result"]["unique_top1_correct"]==rec["top1"]==6
            assert receipt["local_baseline"]["unique_top1_correct"]==rec["lexical_control"]==2
        elif rec["provider"]=="nvidia":
            assert receipt["result"]["semantic_top1_correct"] is False and rec["outcome"]=="FAILURE"
        else:assert receipt["observed_credit_delta"]==rec["credit_delta"]==1
    policy=json.loads((root/"demiurge/JANUS_CONDUCTOR_POLICY.json").read_text())
    from tools.demiurge_conductor import validate_policy,classify_phase
    validate_policy(policy)
    assert classify_phase("key-r21-periodic-observer.yml",policy)=="SENSE"
    assert "protocol/KEY_RESOURCE_ROUTE_MEMORY.json" in policy["state_inputs"]
    workflow=(root/".github/workflows/key-r21-periodic-observer.yml").read_text()
    assert "workflow_dispatch:" in workflow and "github.event_name == 'workflow_dispatch'" in workflow
    print(json.dumps({"status":"RECEIPT_MEMORY_BINDING_PASS","records":4,"negative_retained":1,"conductor_candidate":True,"execution_authority":False}))
def reserve_transition(state,task,costs):
    """Pure multi-resource transition for a future shared Git contents CAS store.
    Atomic write must compare the exact old blob SHA; this function alone grants nothing.
    """
    if set(state)!={"schema","paid_budget_microusd","remaining","reservations"} or state["schema"]!="janus.rowan.resource.v1" or type(state["paid_budget_microusd"]) is not int or state["paid_budget_microusd"]!=0:raise ValueError("budget")
    if set(state["remaining"])!=PROVIDERS or any(type(x) is not int or x<0 for x in state["remaining"].values()):raise ValueError("quota")
    if not isinstance(state["reservations"],dict) or len(state["reservations"])>=128:raise ValueError("history")
    if not isinstance(task,str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}",task) or task in state["reservations"]:raise ValueError("task")
    if not isinstance(costs,dict) or not costs or set(costs)-PROVIDERS or any(type(x) is not int or x<=0 for x in costs.values()):raise ValueError("cost")
    if any(state["remaining"][k]<v for k,v in costs.items()):raise ValueError("exhausted")
    out=copy.deepcopy(state)
    for k,v in costs.items():out["remaining"][k]-=v
    out["reservations"][task]=dict(costs)
    return out
class Tests(unittest.TestCase):
    def setUp(self):
        self.s={"schema":"janus.rowan.resource.v1","paid_budget_microusd":0,"remaining":dict.fromkeys(PROVIDERS,2),"reservations":{}}
    def test_atomic_projection(self):
        n=reserve_transition(self.s,"task",{"firecrawl":1,"nvidia":2})
        self.assertEqual(n["remaining"]["firecrawl"],1);self.assertEqual(n["remaining"]["nvidia"],0);self.assertEqual(self.s["remaining"]["nvidia"],2)
    def test_fail_closed(self):
        with self.assertRaises(ValueError):reserve_transition(self.s,"task",{"firecrawl":1,"nvidia":3})
        self.assertEqual(self.s["remaining"]["firecrawl"],2)
    def test_replay(self):
        n=reserve_transition(self.s,"task",{"nvidia":1})
        with self.assertRaises(ValueError):reserve_transition(n,"task",{"nvidia":1})
    def test_paid(self):
        self.s["paid_budget_microusd"]=1
        with self.assertRaises(ValueError):reserve_transition(self.s,"task",{"nvidia":1})
    def test_bool(self):
        with self.assertRaises(ValueError):reserve_transition(self.s,"task",{"nvidia":True})
if __name__=="__main__":
    if sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]])
    else:check_memory(Path("."),Path(sys.argv[2]))
