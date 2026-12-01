"""Research-only append-only signed trust history in a local SQLite store.
External authority pin and latest-head pin are caller trust inputs.
No independence, trusted time, execution or conflict release is attested.
"""
import argparse
import copy
import json
import sqlite3
import subprocess
import tempfile
from pathlib import Path
from tools.beacon_native_provenance_verifier import (
    canonical, sha, require, exact, ident, digest, timestamp, decode,
    validate_registry, evaluate, load, SPKI, MAX_JSON,
)

PREFIX=b"JANUS-BEACON-TRUST-LEDGER-EVENT-V1\x00"
MAX_EVENTS=128
ZERO="0"*64

def root(authority_b64,ledger_id):
    decode(authority_b64,32);ident(ledger_id)
    return sha(canonical({"schema":"janus.beacon.trust.root.v1","authority_key":authority_b64,"ledger_id":ledger_id}))

def verify_signature(authority_b64,payload,signature):
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        (p/"key").write_bytes(SPKI+decode(authority_b64,32))
        (p/"message").write_bytes(PREFIX+canonical(payload))
        (p/"sig").write_bytes(decode(signature,64))
        q=subprocess.run(["openssl","pkeyutl","-verify","-pubin","-keyform","DER","-inkey",str(p/"key"),"-rawin","-in",str(p/"message"),"-sigfile",str(p/"sig")],capture_output=True,timeout=5)
        require(q.returncode==0,"GOVERNANCE_SIGNATURE")

def initial(authority,ledger_id):
    return {"head":root(authority,ledger_id),"sequence":0,"at":0,"registry":None,"batches":{},"conflicts":{},"notes":[],"revocations":{}}

def apply(old,e,authority,ledger_id):
    require(len(canonical(e))<=MAX_JSON,"EVENT_SIZE")
    exact(e,"payload signature_b64")
    p=e["payload"]
    exact(p,"schema ledger_id sequence parent at kind body")
    require(p["schema"]=="janus.beacon.trust.event.v1" and p["ledger_id"]==ledger_id,"LEDGER_BINDING")
    require(type(p["sequence"]) is int and p["sequence"]==old["sequence"]+1 and p["parent"]==old["head"],"CHAIN")
    at=timestamp(p["at"]);require(at>=old["at"],"TIME_ROLLBACK")
    verify_signature(authority,p,e["signature_b64"])
    s=copy.deepcopy(old);body=p["body"];kind=p["kind"];h=sha(canonical(e))
    if kind=="GENESIS":
        require(s["sequence"]==0,"GENESIS_EXISTS")
        exact(body,"registry")
        validate_registry(body["registry"])
        require(not body["registry"]["used_nonces"],"GENESIS_NONCE")
        keys=list(body["registry"]["keys"].values())
        require(not any(k["revoked"] for k in keys),"GENESIS_REVOKED")
        require(len({k["public_key_b64"] for k in keys})==len(keys),"KEY_ALIAS")
        s["registry"]=copy.deepcopy(body["registry"])
    else:
        require(s["registry"] is not None,"GENESIS_REQUIRED")
        r=s["registry"]
        if kind=="REGISTER":
            exact(body,"key_id key new_nodes")
            k=ident(body["key_id"])
            require(k not in r["keys"],"KEY_EXISTS")
            require(type(body["key"]) is dict and body["key"].get("public_key_b64") not in {x["public_key_b64"] for x in r["keys"].values()},"KEY_ALIAS")
            require(type(body["new_nodes"]) is dict and not set(body["new_nodes"]) & set(r["graph"]),"GRAPH_REWRITE")
            r["graph"].update(copy.deepcopy(body["new_nodes"]))
            r["keys"][k]=copy.deepcopy(body["key"])
            validate_registry(r)
            require(not r["keys"][k]["revoked"] and r["keys"][k]["not_before"]>=at,"KEY_LIFECYCLE")
        elif kind=="REVOKE":
            exact(body,"key_id reason_sha256")
            k=ident(body["key_id"]);digest(body["reason_sha256"])
            require(k in r["keys"] and not r["keys"][k]["revoked"],"REVOCATION")
            r["keys"][k]["revoked"]=True
            s["revocations"][k]={"event":h,"at":at,"reason_sha256":body["reason_sha256"]}
        elif kind=="RECORD_BATCH":
            exact(body,"challenge receipts")
            c=body["challenge"];rh=sha(canonical(r));ch=sha(canonical(c))
            report=evaluate(r,rh,c,ch,body["receipts"],at)
            require(not report["rejected"] and report["valid_receipts"]>0,"INVALID_BATCH")
            nonce=c["nonce"]
            r["used_nonces"].append(nonce)
            validate_registry(r)
            s["batches"][nonce]={"event":h,"challenge_sha256":ch,"registry_sha256":rh,
                "keys":report["distinct_keys"],"outputs":report["output_digests"],"decision":report["decision"]}
            if report["decision"]=="CONFLICT_HOLD":
                s["conflicts"][nonce]={"event":h,"outputs":report["output_digests"],"status":"HOLD"}
        elif kind=="RESOLUTION_NOTE":
            exact(body,"nonce conflict_event proposed_output_sha256 evidence_sha256")
            n=digest(body["nonce"]);digest(body["evidence_sha256"]);out=digest(body["proposed_output_sha256"])
            require(n in s["conflicts"] and s["conflicts"][n]["event"]==body["conflict_event"],"CONFLICT_BINDING")
            require(out in s["conflicts"][n]["outputs"],"RESOLUTION_OUTPUT")
            s["notes"].append({"event":h,**body,"status":"REVIEW_REQUIRED_NO_RELEASE"})
        else:raise ValueError("EVENT_KIND")
    s.update(head=h,sequence=p["sequence"],at=at)
    return s

def connect(path):
    require(not path.is_symlink(),"SYMLINK")
    db=sqlite3.connect(path,timeout=5,isolation_level=None)
    db.execute("PRAGMA synchronous=FULL")
    db.execute("CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY, raw BLOB NOT NULL)")
    return db

def replay(db,authority,ledger_id):
    s=initial(authority,ledger_id)
    rows=db.execute("SELECT seq,raw FROM events ORDER BY seq LIMIT ?",(MAX_EVENTS+1,)).fetchall()
    require(len(rows)<=MAX_EVENTS,"CAPACITY")
    for seq,raw in rows:
        require(type(raw) is bytes and len(raw)<=MAX_JSON,"EVENT_SIZE")
        e=json.loads(raw)
        require(canonical(e)==raw and seq==s["sequence"]+1,"NONCANONICAL_OR_SEQUENCE")
        s=apply(s,e,authority,ledger_id)
    return s

def append(path,authority,ledger_id,expected_head,event):
    digest(expected_head)
    db=connect(path)
    try:
        db.execute("BEGIN IMMEDIATE")
        old=replay(db,authority,ledger_id)
        require(old["head"]==expected_head,"CAS_HEAD")
        require(old["sequence"]<MAX_EVENTS,"CAPACITY")
        s=apply(old,event,authority,ledger_id)
        db.execute("INSERT INTO events(seq,raw) VALUES (?,?)",(s["sequence"],canonical(event)))
        db.execute("COMMIT")
        return s
    except BaseException:
        if db.in_transaction:db.execute("ROLLBACK")
        raise
    finally:db.close()

def inspect(path,authority,ledger_id,expected_head):
    digest(expected_head)
    require(path.is_file() and not path.is_symlink(),"FILE")
    db=sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)
    try:
        s=replay(db,authority,ledger_id)
        require(s["head"]==expected_head,"CHECKPOINT_MISMATCH")
        return s
    finally:db.close()

def report(s):
    r=s["registry"]
    keys={} if r is None else r["keys"]
    return {"schema":"janus.beacon.trust.memory.report.v1","head":s["head"],"sequence":s["sequence"],
            "registry_sha256":None if r is None else sha(canonical(r)),
            "registered_keys":len(keys),"revoked_keys":len(s["revocations"]),
            "consumed_nonces":0 if r is None else len(r["used_nonces"]),
            "historical_batches":len(s["batches"]),"conflicts_on_hold":len(s["conflicts"]),
            "signed_resolution_notes":len(s["notes"]),
            "historical_batches_affected_by_revocation":sorted(n for n,b in s["batches"].items() if set(b["keys"]) & set(s["revocations"])),
            "external_registry_ratification":None,"external_time_attested":None,
            "external_rollback_anchor":None,"source_independence_attested":None,
            "conflict_release":False,"authority":False,"learning_authorized":False,"production":False}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["append","inspect"])
    p.add_argument("--db",type=Path,required=True)
    p.add_argument("--authority-public-key-b64",required=True)
    p.add_argument("--ledger-id",required=True)
    p.add_argument("--expected-head",required=True)
    p.add_argument("--event",type=Path)
    a=p.parse_args()
    if a.mode=="append":
        require(a.event is not None,"EVENT_REQUIRED")
        s=append(a.db,a.authority_public_key_b64,a.ledger_id,a.expected_head,load(a.event))
    else:s=inspect(a.db,a.authority_public_key_b64,a.ledger_id,a.expected_head)
    print(json.dumps(report(s),sort_keys=True),flush=True)

if __name__=="__main__":main()
