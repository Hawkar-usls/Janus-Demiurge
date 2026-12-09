"""Universal Agent Genome R2: canonical JanusAgent continuity envelope.
No automatic legacy defaults, external payload loading, or production admission.
The R1.1 native codec remains the implementation of agent wake."""
import hashlib,json,pathlib,random,sys
from native_agent_continuity_r11 import (
    JanusAgent,FIELDS,ROOT,capture,wake,canonical,sha,next_actions,code_hashes)
PATH=pathlib.Path(".universal-agent-genome/genome.json")
SCHEMA="janus.agent.genome.r2"
# These slots describe interfaces, not evidence that other organs are integrated.
SLOTS=("neural","optimizer","memory_external","tachyon","autodidact","nimb")
def genome(native,generation,parent=None):
    assert type(generation) is int and generation>=0
    if generation==0:assert parent is None
    else:assert isinstance(parent,str) and len(parent)==64 and all(c in "0123456789abcdef" for c in parent)
    return {"schema":SCHEMA,"agent_id":native["fields"]["id"],"generation":generation,
            "parent_sha256":parent,"native_sha256":sha(canonical(native)),"native":native,
            "components":{k:{"status":"UNKNOWN","reason":"not supplied by native checkpoint"} for k in SLOTS}}
def verify(g):
    assert set(g)=={"schema","agent_id","generation","parent_sha256","native_sha256","native","components"}
    assert g["schema"]==SCHEMA
    n=g["native"];assert g["agent_id"]==n["fields"]["id"]
    assert g["native_sha256"]==sha(canonical(n))
    assert g==genome(n,g["generation"],g["parent_sha256"])
    assert n["source"]==code_hashes()
    return n
def legacy_audit(d):
    # Old to_dict() is incomplete. Preserve it as evidence, not as a fabricated full checkpoint.
    assert isinstance(d,dict)
    missing=sorted((FIELDS|{"inventory","buffs","arch_genome"})-set(d))
    return {"status":"HOLD_LEGACY_INCOMPLETE","original_sha256":sha(canonical(d)),
            "missing_native_fields":missing,"rng":"UNKNOWN",
            "neural_weights":"UNKNOWN","constructor_allowed":False,
            "original":json.loads(canonical(d))}
def rejects(fn):
    try:fn()
    except (AssertionError,ValueError,KeyError,TypeError):return
    raise AssertionError("invalid genome accepted")
def seed():
    random.seed(4202)
    a=JanusAgent(dict(n_embd=128,n_head=4,n_layer=4,lr=.001,gain=1.,temperature=1.))
    for i in range(12):a.train_reward(.45+i*.03)
    a.reputation={"test":.5};a.needs={"rest":.4};a.np_context="TEST"
    a.sat_memory=[[True,False,True,False,True,False]]
    first=genome(capture(a),0);first_hash=sha(canonical(first))
    a.train_reward(.95)
    second=genome(capture(a),1,first_hash)
    expected=next_actions(a)
    legacy=legacy_audit(a.to_dict())
    assert {"current_config","reputation","needs","np_context"}<=set(legacy["missing_native_fields"])
    assert legacy["rng"]=="UNKNOWN"
    PATH.parent.mkdir(exist_ok=False)
    PATH.write_bytes(canonical({"parent":first,"child":second,"expected":expected,"legacy":legacy}))
    print("GENOME_R2_SEED",sha(PATH.read_bytes()))
def restore(expected):
    raw=PATH.read_bytes();assert sha(raw)==expected
    b=json.loads(raw);p,c=b["parent"],b["child"];verify(p);n=verify(c)
    assert c["parent_sha256"]==sha(canonical(p))
    assert c["agent_id"]==p["agent_id"] and c["generation"]==p["generation"]+1
    old=JanusAgent.__init__
    def blocked(*a,**k):raise AssertionError("constructor on wake")
    JanusAgent.__init__=blocked
    try:a=wake(n)
    finally:JanusAgent.__init__=old
    assert canonical(capture(a))==canonical(n)
    assert next_actions(a)==b["expected"]
    assert legacy_audit(b["legacy"]["original"])==b["legacy"]
    # Negative tests: tampered identity, native bytes, component claim, generation.
    for key,value in [("agent_id","other"),("native_sha256","0"*64),("generation",-1),("parent_sha256","x"*64)]:
        rejects(lambda key=key,value=value:verify(dict(c,**{key:value})))
    altered=json.loads(canonical(c));altered["components"]["neural"]["status"]="PASS"
    rejects(lambda:verify(altered))
    report={"status":"PASS_UNIVERSAL_GENOME_REFERENCE","native_class":"JanusAgent",
            "generation_chain":True,"same_identity":True,"constructor_calls":0,
            "exact_native_state":True,"exact_next_behavior":True,"negative_tests":5,
            "legacy_missing":b["legacy"]["missing_native_fields"],"legacy_rng":"UNKNOWN",
            "external_component_status":"UNKNOWN","historical_admission":"HOLD",
            "production_admission":"HOLD","gs_delta":0}
    pathlib.Path("universal-genome-report.json").write_text(json.dumps(report,indent=2))
    print("UNIVERSAL_GENOME_RESULT",json.dumps(report))
if __name__=="__main__":
    if sys.argv[1]=="seed":seed()
    elif sys.argv[1]=="restore":restore(sys.argv[2])
    else:raise ValueError("mode")
