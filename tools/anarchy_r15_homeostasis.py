"""R1.5 universal homeostasis: complete advisory queue, immutable synthetic
immune genomes, dependency exposure, and autoimmune guard. No execution authority.
"""
import json
from dataclasses import asdict
from anarchy_r11_journal import Journal, digest, canonical
from anarchy_coverage import inspect, reconcile
from anarchy_r14_acquired import ImmuneMemory, Episode

class GenomeArchive:
    def __init__(self,journal):
        self.db=journal.db
        self.db.execute("CREATE TABLE IF NOT EXISTS immune_genomes (seq INTEGER PRIMARY KEY, hash TEXT UNIQUE NOT NULL, body TEXT NOT NULL)")
        for op in ("UPDATE","DELETE"):
            self.db.execute(f"CREATE TRIGGER IF NOT EXISTS genome_{op} BEFORE {op} ON immune_genomes BEGIN SELECT RAISE(ABORT,'append only'); END")
    def read(self):
        head="GENESIS"; previous=[]; seq=0
        for n,h,raw in self.db.execute("SELECT seq,hash,body FROM immune_genomes ORDER BY seq"):
            body=json.loads(raw)
            if n!=seq or body["parent"]!=head or digest(body)!=h:
                raise ValueError("genome integrity")
            records=body["episodes"]
            if records[:len(previous)]!=previous or len(records)<=len(previous):
                raise ValueError("experience lost")
            ImmuneMemory([Episode(**e) for e in records])
            previous=records;head=h;seq+=1
        return head,previous,seq
    def append(self,expected_head,episodes):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            head,old,seq=self.read()
            if head!=expected_head: raise ValueError("genome CAS")
            additions=json.loads(canonical([asdict(e) for e in episodes]))
            if not additions: raise ValueError("empty increment")
            records=old+additions
            memory=ImmuneMemory([Episode(**e) for e in records])
            body=dict(parent=head,episodes=records,memory=memory.fingerprint,
                      evidence_class="SYNTHETIC_ONLY",admission="HOLD")
            h=digest(body)
            self.db.execute("INSERT INTO immune_genomes VALUES (?,?,?)",(seq,h,canonical(body)))
            self.db.execute("COMMIT")
            return h
        except BaseException:
            self.db.execute("ROLLBACK");raise

def plan(coverage,dependencies,*,ages=None,assumed_units=None,costs=None,base_interval=3600):
    """All inventory entries receive a plan row; edges are hypotheses only.
    Ages = caller-supplied wait epochs, not trusted production chronology.
    Units and costs are assumptions, never KEY authorization.
    """
    states=coverage["states"]; ids=set(states)
    if "module:ANARCHY" not in ids or coverage["inventory_hash"]!=digest(sorted(ids)):
        raise ValueError("invalid inventory")
    if any(o not in ids or any(p not in ids for p in ps) for o,ps in dependencies.items()):
        raise ValueError("dependency outside inventory")
    if type(base_interval) is not int or base_interval<60: raise ValueError("interval")
    if assumed_units is not None and (type(assumed_units) is not int or assumed_units<0):
        raise ValueError("assumed budget")
    ages=ages or {};costs=costs or {}
    if any(k not in ids or type(v) is not int or v<0 for k,v in ages.items()):
        raise ValueError("invalid ages")
    if any(k not in ids or type(v) is not int or v<=0 for k,v in costs.items()):
        raise ValueError("invalid costs")
    def upstream(o):
        seen=set();stack=list(dependencies.get(o,()))
        while stack:
            p=stack.pop()
            if p not in seen:
                seen.add(p);stack.extend(dependencies.get(p,()))
        return seen
    paths={o:upstream(o) for o in ids}
    active={o for o,v in states.items() if v["state"] in {"CRITICAL","IMPAIRED"}}
    result=[]
    for o in sorted(ids):
        s=states[o]["state"];receipt=states[o]["receipt"]
        if s not in {"CRITICAL","IMPAIRED","UNKNOWN","FLOW","HEALTHY","RECOVERED"} or (s!="UNKNOWN" and not receipt):
            raise ValueError("invalid state/evidence")
        dependents=sorted(d for d in ids if d!=o and o in paths[d])
        upstream_active=sorted((paths[o]-{o})&active)
        # Self-monitoring and unknown are observation tasks, not intervention.
        action=("INDEPENDENT_REVIEW" if o=="module:ANARCHY" else
                "PROTECT_FLOW" if s=="FLOW" else "REQUEST_OBSERVATION" if s=="UNKNOWN" else
                "DIAGNOSE_UPSTREAM" if s in {"CRITICAL","IMPAIRED"} and upstream_active else
                "DIAGNOSE_LOCAL" if s in {"CRITICAL","IMPAIRED"} else "ROUTINE_OBSERVATION")
        severity={"CRITICAL":4,"IMPAIRED":3,"UNKNOWN":2,"FLOW":0,"HEALTHY":0,"RECOVERED":1}[s]
        # Unbounded waiting term permits low-risk tasks to rise over time.
        priority=severity*4+min(10,len(dependents))+ages.get(o,0)
        interval=60 if s in {"CRITICAL","IMPAIRED"} else min(base_interval,900) if s=="UNKNOWN" else base_interval
        result.append(dict(id=o,state=s,receipt=receipt,action=action,priority=priority,
             upstream_candidates=upstream_active,exposed_dependents=dependents,cycle=o in paths[o],
             suggested_interval_seconds=interval,assumed_cost=costs.get(o),authority=False))
    result.sort(key=lambda r:(-r["priority"],r["id"]))
    remaining=assumed_units
    shortlist=[]
    for r in result:
        c=r["assumed_cost"]
        if remaining is not None and c is not None and c<=remaining:
            shortlist.append(r["id"]);remaining-=c
    return dict(schema="janus.anarchy.homeostasis.shadow.v1.5",rows=result,
        inventory_count=len(ids),inventory_hash=coverage["inventory_hash"],
        hypothetical_shortlist=shortlist,assumed_remaining=remaining,
        causal_status="HYPOTHESIS_ONLY",budget_authority="NONE",
        native_admission=False,global_health="HOLD",paid_calls=0,external_effects=0,gs_delta=0)

def autoimmune_gate(state,proposal,*,independent_review=False):
    """Reject all executable actions; even advisory repair is bounded."""
    if state not in {"FLOW","UNKNOWN","HEALTHY","RECOVERED","CRITICAL","IMPAIRED"}:
        raise ValueError("state")
    if proposal not in {"DIAGNOSE_LOCAL","DIAGNOSE_UPSTREAM","REQUEST_OBSERVATION","ROUTINE_OBSERVATION","PROTECT_FLOW","INDEPENDENT_REVIEW"}:
        return "BLOCK_UNAUTHORIZED_EFFECT"
    if state in {"FLOW","UNKNOWN","HEALTHY","RECOVERED"} and proposal.startswith("DIAGNOSE"):
        return "BLOCK_FALSE_INTERVENTION"
    # A boolean is not an authenticated independent receipt; do not use it to grant authority.
    return "ADVISORY_ONLY"

def self_test():
    import tempfile
    from pathlib import Path
    a,b,c,d="module:ANARCHY","module:KEY","module:FLOW","module:NEW"
    states={a:dict(state="UNKNOWN",receipt=None),b:dict(state="CRITICAL",receipt="b"),
            c:dict(state="FLOW",receipt="c"),d:dict(state="UNKNOWN",receipt=None)}
    cov=dict(states=states,inventory_hash=digest(sorted(states)))
    result=plan(cov,{c:[b],d:[c]},assumed_units=2,costs={b:2,d:2})
    rows={r["id"]:r for r in result["rows"]}
    assert len(rows)==4 and rows[b]["exposed_dependents"]==[c,d]
    assert rows[c]["action"]=="PROTECT_FLOW" and rows[d]["action"]=="REQUEST_OBSERVATION"
    assert rows[a]["action"]=="INDEPENDENT_REVIEW" and result["hypothetical_shortlist"]==[b]
    assert plan(cov,{},ages={d:100})["rows"][0]["id"]==d
    assert plan(cov,{b:[c],c:[b]})["rows"][0]["cycle"] or any(r["cycle"] for r in plan(cov,{b:[c],c:[b]})["rows"])
    assert autoimmune_gate("FLOW","DIAGNOSE_LOCAL")=="BLOCK_FALSE_INTERVENTION"
    assert autoimmune_gate("UNKNOWN","SHUTDOWN")=="BLOCK_UNAUTHORIZED_EFFECT"
    assert autoimmune_gate("CRITICAL","DIAGNOSE_LOCAL")=="ADVISORY_ONLY"
    assert result["paid_calls"]==result["external_effects"]==result["gs_delta"]==0
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"j.sqlite";j=Journal(path);archive=GenomeArchive(j)
        first=Episode("1","a",("x",),"CRISIS","DIAGNOSE",10,2)
        second=Episode("2","b",("x",),"CRISIS","DIAGNOSE",10,12)
        h=archive.append("GENESIS",[first]);h2=archive.append(h,[second])
        j.db.close();j=Journal(path);archive=GenomeArchive(j)
        assert archive.read()[0]==h2 and len(archive.read()[1])==2
        try: archive.append(h,[first])
        except ValueError: pass
        else: raise AssertionError("stale CAS")
        assert ImmuneMemory([Episode(**e) for e in archive.read()[1]]).recommend(("x",),observation_state="CRITICAL")["action"] is None
        j.db.close()
    from anarchy_coverage import SEED,seed_ids
    ids=seed_ids(json.loads(SEED.read_text()))
    unknown={i:dict(state="UNKNOWN",receipt=None) for i in ids}
    full=plan(dict(states=unknown,inventory_hash=digest(sorted(ids))),{})
    assert len(full["rows"])==len(ids)
    assert {r["id"] for r in full["rows"]}==ids
    assert all(r["action"] in {"REQUEST_OBSERVATION","INDEPENDENT_REVIEW"} for r in full["rows"])
    assert full["hypothetical_shortlist"]==[] and full["global_health"]=="HOLD"
    print(f"ANARCHY R1.5 whole seed: {len(ids)}/{len(ids)} advisory rows; all UNKNOWN without receipts")
    print("ANARCHY R1.5 universal homeostasis synthetic exam PASS")

if __name__=="__main__":
    self_test()
