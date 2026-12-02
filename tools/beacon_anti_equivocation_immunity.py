"""R2.8G.5: signed fork evidence and append-only local replica archive.
No distributed consensus, independent custody, or automatic conflict release.
"""
import argparse
import itertools
import json
import sqlite3
from pathlib import Path
from tools.beacon_native_provenance_verifier import canonical,sha,require,exact,digest,pin,load,MAX_JSON
from tools.beacon_distributed_trust_immunity import initial,transition,checkpoint,EVENT,affected

MAX_SNAPSHOTS=16

def verify_snapshot(policy,policy_pin,ledger,snapshot):
    require(len(canonical(snapshot))<=MAX_JSON,"SNAPSHOT_SIZE")
    exact(snapshot,"events certificate certificate_pin nonce as_of")
    events=snapshot["events"]
    require(type(events) is list and len(events)<=128,"CAPACITY")
    s=initial(policy,policy_pin,ledger);steps=[]
    for e in events:
        old=s
        s=transition(s,e)
        steps.append({"head":s["head"],"parent":old["head"],"sequence":s["sequence"],
                      "policy":e["payload"]["policy_sha256"],"signers":sorted(e["old_signatures"]),
                      "event":e,"facts":sorted(s["facts"])})
    cert=snapshot["certificate"]
    q=checkpoint(s,cert,snapshot["certificate_pin"],snapshot["nonce"],snapshot["as_of"])
    return {"state":s,"steps":steps,"checkpoint":cert,"checkpoint_signers":q["checkpoint_signers"],
            "digest":sha(canonical(snapshot))}

def compare(a,b):
    x,y=a["steps"],b["steps"]
    prefix=0
    for u,v in zip(x,y):
        if u["head"]!=v["head"]:break
        prefix+=1
    fork=prefix<min(len(x),len(y))
    if not fork:
        return {"relation":"SAME_HEAD" if len(x)==len(y) else "PREFIX_ONLY",
                "common_sequence":prefix,"proof":None,"quarantined_facts":[]}
    u,v=x[prefix],y[prefix]
    require(u["parent"]==v["parent"] and u["policy"]==v["policy"],"FORK_CONTEXT")
    double=sorted(set(u["signers"])&set(v["signers"]))
    # Both certificates passed full validation against the same predecessor.
    require(len(double)>=2,"QUORUM_INTERSECTION")
    left,right=sorted([u["head"],v["head"]])
    ap,bp=a["checkpoint"]["payload"],b["checkpoint"]["payload"]
    anchor_double=[]
    if ap["sequence"]==bp["sequence"] and ap["head"]!=bp["head"]:
        # R2.8G.4 fixes anchor membership across rotation.
        anchor_double=sorted(set(a["checkpoint_signers"])&set(b["checkpoint_signers"]))
    prior=set(x[prefix-1]["facts"]) if prefix else set()
    # Conservatively quarantine every fact added on either divergent branch.
    # Also quarantine facts affected by revocation on either branch.
    bad=(set(a["state"]["facts"])|set(b["state"]["facts"]))-prior
    bad.update(affected(a["state"]));bad.update(affected(b["state"]))
    proof={"sequence":prefix+1,"parent":u["parent"],"policy_sha256":u["policy"],
           "heads":[left,right],"double_signing_governors":double,
           "double_signing_anchors":anchor_double,
           "signed_events":sorted([u["event"],v["event"]],key=lambda e:sha(EVENT+canonical(e["payload"]))),
           "signed_checkpoints":sorted([a["checkpoint"],b["checkpoint"]],key=lambda e:sha(canonical(e)))}
    return {"relation":"FORK_HOLD","common_sequence":prefix,"proof":proof,"quarantined_facts":sorted(bad)}

def reconcile(policy,policy_pin,ledger,snapshots):
    require(type(snapshots) is list and 0<len(snapshots)<=MAX_SNAPSHOTS,"CAPACITY")
    unique={}
    for s in snapshots:
        v=verify_snapshot(policy,policy_pin,ledger,s);unique[v["digest"]]=v
    rows=[unique[k] for k in sorted(unique)]
    pairs=[compare(a,b) for a,b in itertools.combinations(rows,2)]
    forks=[p for p in pairs if p["relation"]=="FORK_HOLD"]
    # Never choose a winning branch; even prefix compatibility is not finality.
    result={"schema":"janus.beacon.anti_equivocation.report.v1",
            "snapshots":sorted(unique),"verified_snapshots":len(rows),
            "comparisons":pairs,"forks":len(forks),
            "quarantined_facts":sorted({k for f in forks for k in f["quarantined_facts"]}),
            "decision":"FORK_HOLD" if forks else "COMPATIBLE_HISTORY_CANDIDATE",
            "selected_head":None,"external_custody":None,"external_consensus":None,
            "conflict_release":False,"authority":False,"learning_authorized":False,"production":False}
    return {**result,"sha256":sha(canonical(result))}

def inventory(db):
    rows=db.execute("SELECT digest,raw FROM snapshots ORDER BY digest LIMIT ?",(MAX_SNAPSHOTS+1,)).fetchall()
    require(len(rows)<=MAX_SNAPSHOTS,"CAPACITY")
    out=[]
    for h,raw in rows:
        digest(h);require(type(raw) is bytes and len(raw)<=MAX_JSON and sha(raw)==h,"ARCHIVE_INTEGRITY")
        v=json.loads(raw);require(canonical(v)==raw,"ARCHIVE_CANONICAL")
        out.append(v)
    return out,sha(canonical([h for h,_ in rows]))

EMPTY_INVENTORY=sha(canonical([]))

def persist(path,policy,policy_pin,ledger,snapshot,expected_inventory):
    digest(expected_inventory)
    require(not path.is_symlink(),"SYMLINK")
    verify_snapshot(policy,policy_pin,ledger,snapshot)
    raw=canonical(snapshot);h=sha(raw)
    db=sqlite3.connect(path,timeout=5,isolation_level=None)
    try:
        db.execute("PRAGMA synchronous=FULL")
        db.execute("CREATE TABLE IF NOT EXISTS snapshots (digest TEXT PRIMARY KEY, raw BLOB NOT NULL)")
        db.execute("BEGIN IMMEDIATE")
        rows,head=inventory(db);require(head==expected_inventory,"INVENTORY_CAS")
        # Bind all prior snapshots to the same pinned policy and ledger.
        for s in rows:verify_snapshot(policy,policy_pin,ledger,s)
        if not any(sha(canonical(s))==h for s in rows):
            require(len(rows)<MAX_SNAPSHOTS,"CAPACITY")
            db.execute("INSERT INTO snapshots VALUES (?,?)",(h,raw))
        _,new=inventory(db);db.execute("COMMIT")
        return new
    except BaseException:
        if db.in_transaction:db.execute("ROLLBACK")
        raise
    finally:db.close()

def recover(path,policy,policy_pin,ledger,expected_inventory):
    digest(expected_inventory);require(path.is_file() and not path.is_symlink(),"FILE")
    db=sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)
    try:
        rows,head=inventory(db);require(head==expected_inventory,"INVENTORY_PIN")
        for s in rows:verify_snapshot(policy,policy_pin,ledger,s)
        return rows
    finally:db.close()

def main():
    p=argparse.ArgumentParser()
    for k in ("policy","snapshots"):p.add_argument("--"+k,type=Path,required=True)
    for k in ("policy-pin","ledger"):p.add_argument("--"+k,required=True)
    a=p.parse_args()
    print(json.dumps(reconcile(load(a.policy),a.policy_pin,a.ledger,load(a.snapshots)),sort_keys=True))
if __name__=="__main__":main()
