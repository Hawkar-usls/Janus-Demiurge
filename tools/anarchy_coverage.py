"""ANARCHY whole-system coverage gate. Shadow-only; no actuator.
Inventory is not proof of membership, availability, or native health.
"""
import json
from pathlib import Path
from anarchy_r11_journal import Journal, digest

SEED=Path(__file__).resolve().parents[1]/"protocol"/"ANARCHY_COVERAGE_SEED-v1.json"

def seed_ids(seed):
    return {r["id"] for r in seed["repositories"]}|{r["id"] for r in seed["modules"]}|{
        "scout:"+r["id"] for r in seed["scouts"]}

def reconcile(previous, declared, discovered):
    """Append-only inventory union. Disappearance triggers review, not deletion.
    Declared/discovered inputs must come from the external trusted inventory adapter.
    """
    for group in (previous,declared,discovered):
        if not isinstance(group,(set,frozenset,list,tuple)) or any(not isinstance(x,str) or not x for x in group):
            raise ValueError("invalid inventory")
    old,decl,disc=set(previous),set(declared),set(discovered)
    active=decl|disc
    return {"inventory":sorted(old|active),"new":sorted(active-old),
            "missing_from_current_inventory":sorted(old-active),
            "membership_unresolved":sorted((old|disc)-decl),
            "inventory_complete":False}

def inspect(journal, inventory, now, *, max_age=900, independent_anarchy_sources=()):
    if type(now) is not int or type(max_age) is not int or max_age<=0:
        raise ValueError("clock policy")
    ids=set(inventory)
    if "module:ANARCHY" not in ids:
        raise ValueError("ANARCHY self-coverage required")
    journal.db.execute("BEGIN")
    try:
        head,_,evidence=journal.read()
        row=journal.db.execute("SELECT body FROM history ORDER BY seq DESC LIMIT 1").fetchone()
        latest=json.loads(row[0]) if row else None
        journal.db.execute("COMMIT")
    except BaseException:
        journal.db.execute("ROLLBACK")
        raise
    if latest and now<latest["now"]:
        raise ValueError("clock precedes journal")
    unknown=set(latest["report"]["unknown"]) if latest else ids
    current_keys=set(latest["report"]["accepted_evidence"]) if latest else set()
    current={}
    for key in current_keys:
        e=evidence[key]
        if e["organ"] in ids:
            current[e["organ"]]=(key,e)
    states={}
    for ident in sorted(ids):
        item=current.get(ident)
        state="UNKNOWN";receipt=None
        if item and ident not in unknown:
            key,e=item
            # Independent source authority must be verified by upstream adapter.
            independent=(ident!="module:ANARCHY" or e["source"] in independent_anarchy_sources)
            if independent and 0<=now-e["observed_at"]<=max_age:
                state=e["state"];receipt=key if state!="UNKNOWN" else None
        states[ident]={"state":state,"receipt":receipt}
    missing=sorted(i for i,v in states.items() if v["state"]=="UNKNOWN")
    affected=sorted(i for i,v in states.items() if v["state"] in {"CRITICAL","IMPAIRED"})
    return {"schema":"janus.anarchy.coverage.v1","journal_head":head,
            "inventory_hash":digest(sorted(ids)),"inventory_count":len(ids),
            "observed":len(ids)-len(missing),"unknown":missing,"affected":affected,
            "states":states,"all_seed_entries_observed":not missing,
            "full_architecture_coverage_proven":False,"global_health":"HOLD",
            "native_admission":False,"external_effects":0,"paid_calls":0,"gs_delta":0}

def self_test():
    import tempfile,hmac
    from anarchy_r11_journal import canonical
    seed=json.loads(SEED.read_text())
    ids=seed_ids(seed)
    assert "module:ANARCHY" in ids and len(ids)==len(seed["modules"])+len(seed["repositories"])+len(seed["scouts"])
    result=reconcile(ids,["module:ANARCHY"],["module:NEW"])
    assert set(result["inventory"])==ids|{"module:NEW"}
    assert "module:NEW" in result["membership_unresolved"]
    assert len(result["missing_from_current_inventory"])==len(ids)-1
    key=b"synthetic-coverage-fixture"
    def verify(raw,proof):
        return isinstance(proof,str) and hmac.compare_digest(hmac.new(key,raw,"sha256").hexdigest(),proof)
    def env(o,s,t,source):
        p=dict(organ=o,state=s,observed_at=t,source=source,event_id=f"{o}-{t}")
        return dict(payload=p,proof=hmac.new(key,canonical(p).encode(),"sha256").hexdigest())
    with tempfile.TemporaryDirectory() as d:
        j=Journal(Path(d)/"j.sqlite")
        a="module:ANARCHY"; b="module:FLOW"; c="module:NEW"
        universe=[a,b,c]
        head,_=j.step("GENESIS",100,[env(a,"HEALTHY",100,"self"),env(b,"FLOW",100,"fixture")],verify,universe)
        r=inspect(j,universe,100,independent_anarchy_sources=["witness"])
        assert r["unknown"]==[a,c] and r["observed"]==1 and r["affected"]==[]
        head,_=j.step(head,101,[env(a,"HEALTHY",101,"witness"),env(b,"FLOW",101,"fixture"),env(c,"CRITICAL",101,"fixture")],verify,universe)
        r=inspect(j,universe,101,independent_anarchy_sources=["witness"])
        assert r["all_seed_entries_observed"] and r["affected"]==[c] and not r["full_architecture_coverage_proven"]
        assert inspect(j,universe,1001+101,independent_anarchy_sources=["witness"])["observed"]==0
        head,_=j.step(head,102,[],verify,universe)
        assert inspect(j,universe,102,independent_anarchy_sources=["witness"])["observed"]==0
        assert r["paid_calls"]==r["external_effects"]==r["gs_delta"]==0
        j.db.close()
    print(f"ANARCHY coverage seed={len(ids)}; synthetic coverage gate PASS")

if __name__=="__main__":
    self_test()
