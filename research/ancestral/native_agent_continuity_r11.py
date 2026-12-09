"""Reference continuity adapter for original JanusAgent; no production mutation.
Only JSON, exact code fingerprints, explicit field allowlist. Synthetic state only."""
import hashlib, importlib, json, pathlib, random, sys, types
ROOT=pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
# Load original agent and inventory without running the unrelated world startup.
pkg=types.ModuleType("janus_genesis");pkg.__path__=[str(ROOT/"janus_genesis")]
sys.modules["janus_genesis"]=pkg
from janus_genesis.agent import JanusAgent, Buff
from janus_genesis.inventory import Inventory, Item
PATH=pathlib.Path(".janus-native-agent/checkpoint.json")
FIELDS=set("""id base_config current_config level exp score faction faction_bonus gold mutation_bonus race agent_class profession clan reputation skills belief risk_tolerance aggression greedy learning_rate creation_time last_train_time config_memory hypotheses meta_goal disease relationships needs sat_memory np_context""".split())
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def code_hashes():
    return {p:sha((ROOT/p).read_bytes()) for p in ("janus_genesis/agent.py","janus_genesis/inventory.py","research/ancestral/native_agent_continuity_r11.py")}
def capture(a):
    assert set(vars(a))==FIELDS|{"inventory","buffs","arch_genome"}, "unrecognized agent fields"
    assert a.arch_genome is None, "non-null architecture genome requires explicit codec"
    return json.loads(canonical({"schema":"janus.native.agent.continuity.r11","source":code_hashes(),"fields":{k:getattr(a,k) for k in FIELDS},"inventory":a.inventory.to_dict(),"buffs":[vars(b) for b in a.buffs],"arch_genome":None,"rng":random.getstate()}))
def tuples(x):return tuple(tuples(y) for y in x) if isinstance(x,list) else x
def wake(d):
    assert d["schema"]=="janus.native.agent.continuity.r11" and d["source"]==code_hashes()
    assert set(d["fields"])==FIELDS and d["arch_genome"] is None
    d=json.loads(canonical(d))
    a=JanusAgent.__new__(JanusAgent)
    for k,v in d["fields"].items():setattr(a,k,v)
    a.inventory=Inventory.from_dict(d["inventory"])
    a.buffs=[Buff(**b) for b in d["buffs"]]
    a.arch_genome=None
    # This exam owns an isolated process and its global Python RNG.
    random.setstate(tuples(d["rng"]))
    return a
def next_actions(a):
    return {"action":a.decide_action(),"mutation":a.mutate_config(),"hypothesis":a.generate_hypothesis(),"injected":a._inject_memory([[False]*6 for _ in range(8)],6),"relationship":a.get_relationship("test-peer")}
def seed():
    random.seed(9041)
    a=JanusAgent(dict(n_embd=128,n_head=4,n_layer=4,lr=.001,gain=1.,temperature=1.))
    for i in range(12):
        a.current_config["gain"]=.8+i*.02
        a.train_reward(.7+i*.03)
    a.reputation={"test-faction":.7};a.needs={"rest":.25};a.np_context="TEST"
    a.update_relationship("test-peer",.4);a.add_buff("test",3,{"learning_rate":1.01})
    a.add_item(Item("test",{"gain":.05},slot="head"))
    a.equip_item(a.inventory.items[0])
    a.sat_memory=[[True,False,True,False,True,False]]
    d=capture(a);expected=next_actions(a)
    PATH.parent.mkdir(exist_ok=False)
    PATH.write_bytes(canonical(dict(checkpoint=d,expected=expected)))
    print("NATIVE_SEED_SHA",sha(PATH.read_bytes()))
def verify(expected_sha):
    raw=PATH.read_bytes();assert sha(raw)==expected_sha
    bundle=json.loads(raw);d=bundle["checkpoint"]
    # Explicitly prohibit invoking the original constructor during restoration.
    old=JanusAgent.__init__
    def reject(*a,**k):raise AssertionError("constructor invoked during wake")
    JanusAgent.__init__=reject
    try:a=wake(d)
    finally:JanusAgent.__init__=old
    assert canonical(capture(a))==canonical(d)
    assert next_actions(a)==bundle["expected"]
    assert a.sat_memory==d["fields"]["sat_memory"]
    assert a.reputation==d["fields"]["reputation"]
    assert a.needs==d["fields"]["needs"]
    report={"status":"PASS_NATIVE_CLASS_REFERENCE","class":"janus_genesis.agent.JanusAgent","source":d["source"],"constructor_calls_during_wake":0,"exact_state":True,"exact_next_behavior":True,"rng_replay":True,"scope":"synthetic checkpoint, original native class, not historical agent restoration","historical_admission":"HOLD","gs_delta":0}
    pathlib.Path("native-agent-report.json").write_text(json.dumps(report,indent=2))
    print("NATIVE_AGENT_RESULT",json.dumps(report))
if __name__=="__main__":
    if sys.argv[1]=="seed":seed()
    elif sys.argv[1]=="verify":verify(sys.argv[2])
    else:raise ValueError("mode")
