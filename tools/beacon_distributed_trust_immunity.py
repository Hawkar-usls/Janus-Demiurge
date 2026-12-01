"""R2.8G.4 isolated quorum-policy replay. Research, no runtime authority.
Real Ed25519 signatures; declared failure domains and external pins are trust inputs.
This is a separate v2 model, NOT a migration or distributed SQLite implementation.
"""
import argparse
import copy
import subprocess
import tempfile
from pathlib import Path
from tools.beacon_native_provenance_verifier import (
    canonical,sha,require,exact,ident,digest,timestamp,decode,pin,load,SPKI,validate_registry
)

N=4
Q=3
F=1
MAX_EVENTS=128
EVENT=b"JANUS-BEACON-DISTRIBUTED-EVENT-V1\x00"
CHECKPOINT=b"JANUS-BEACON-DISTRIBUTED-CHECKPOINT-V1\x00"

def verify_signature(key,prefix,payload,sig):
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)
        (p/"key").write_bytes(SPKI+decode(key,32))
        (p/"msg").write_bytes(prefix+canonical(payload))
        (p/"sig").write_bytes(decode(sig,64))
        q=subprocess.run(["openssl","pkeyutl","-verify","-pubin","-keyform","DER","-inkey",str(p/"key"),"-rawin","-in",str(p/"msg"),"-sigfile",str(p/"sig")],capture_output=True,timeout=5)
        require(q.returncode==0,"SIGNATURE")

def policy(p):
    exact(p,"schema graph governors anchors")
    require(p["schema"]=="janus.beacon.distributed.policy.v1","SCHEMA")
    g=p["governors"];a=p["anchors"]
    require(type(g) is dict and type(a) is dict and len(g)==len(a)==N and not set(g)&set(a),"POLICY_SIZE")
    keys={**g,**a}
    for k,v in keys.items():
        ident(k);exact(v,"operator node public_key_b64 not_before not_after revoked")
        require(v["revoked"] is False,"POLICY_REVOKED")
    graph=validate_registry({"schema":"janus.beacon.anchor.registry.v1","graph":p["graph"],"keys":keys,"used_nonces":[]})
    require(len({x["operator"] for x in keys.values()})==2*N,"OPERATOR_ALIAS")
    require(len({x["public_key_b64"] for x in keys.values()})==2*N,"KEY_ALIAS")
    closures=[graph[x["node"]] for x in keys.values()]
    require(all(a.isdisjoint(b) for i,a in enumerate(closures) for b in closures[i+1:]),"SHARED_DOMAIN")
    return keys

def quorum(keys,prefix,payload,sigs,at):
    require(type(sigs) is dict and Q<=len(sigs)<=N,"QUORUM")
    require(set(sigs)<=set(keys),"UNKNOWN_SIGNER")
    for k,sig in sigs.items():
        key=keys[k]
        require(key["not_before"]<=at<=key["not_after"] and not key["revoked"],"KEY_LIFECYCLE")
        verify_signature(key["public_key_b64"],prefix,payload,sig)
    return sorted(sigs)

def initial(p,policy_pin,ledger_id):
    pin(p,policy_pin);keys=policy(p);ident(ledger_id)
    return {"ledger":ledger_id,"sequence":0,"head":sha(canonical({"ledger":ledger_id,"policy":policy_pin,"schema":"janus.beacon.distributed.root.v1"})),
            "at":0,"policy":copy.deepcopy(p),"retired_ids":[],"retired_keys":[],"facts":{},"revocations":{}}

def transition(old,e):
    exact(e,"payload old_signatures new_signatures")
    p=e["payload"];exact(p,"schema ledger sequence parent policy_sha256 at kind body")
    require(p["schema"]=="janus.beacon.distributed.event.v1" and p["ledger"]==old["ledger"],"LEDGER")
    require(type(p["sequence"]) is int and p["sequence"]==old["sequence"]+1 and p["parent"]==old["head"] and p["policy_sha256"]==sha(canonical(old["policy"])),"CHAIN")
    at=timestamp(p["at"]);require(at>=old["at"],"TIME_ROLLBACK")
    quorum(old["policy"]["governors"],EVENT,p,e["old_signatures"],at)
    s=copy.deepcopy(old);b=p["body"];kind=p["kind"];h=sha(EVENT+canonical(p))
    if kind=="ROTATE":
        exact(b,"policy")
        new=b["policy"];keys=policy(new)
        prev=old["policy"]["governors"];nextkeys=new["governors"]
        require(new["anchors"]==old["policy"]["anchors"],"ANCHOR_CHANGE")
        require(all(new["graph"].get(k)==v for k,v in old["policy"]["graph"].items()),"GRAPH_REWRITE")
        require(not set(nextkeys)&(set(prev)|set(old["retired_ids"])),"KEY_ID_REUSE")
        require(not {v["public_key_b64"] for v in nextkeys.values()}&({v["public_key_b64"] for v in prev.values()}|set(old["retired_keys"])),"KEY_REUSE")
        quorum(nextkeys,EVENT,p,e["new_signatures"],at)
        s["retired_ids"]+=sorted(prev)
        s["retired_keys"]+=sorted(v["public_key_b64"] for v in prev.values())
        s["policy"]=copy.deepcopy(new)
    else:
        require(e["new_signatures"]=={},"UNEXPECTED_SIGNATURES")
        if kind=="REGISTER_FACT":
            exact(b,"fact_id evidence_sha256 depends_on")
            k=ident(b["fact_id"]);digest(b["evidence_sha256"])
            require(k not in s["facts"],"FACT_EXISTS")
            deps=b["depends_on"]
            require(type(deps) is list and len(deps)<=32 and all(type(x) is str and x in s["facts"] for x in deps) and len(set(deps))==len(deps),"DEPENDENCY")
            require(not set(deps)&set(affected(s)),"REVOKED_DEPENDENCY")
            s["facts"][k]={"evidence_sha256":b["evidence_sha256"],"depends_on":deps,"event":h}
        elif kind=="REVOKE_FACT":
            exact(b,"fact_id reason_sha256")
            k=ident(b["fact_id"]);digest(b["reason_sha256"])
            require(k in s["facts"] and k not in s["revocations"],"REVOCATION")
            s["revocations"][k]={"reason_sha256":b["reason_sha256"],"event":h}
        else:raise ValueError("EVENT_KIND")
    s.update(sequence=p["sequence"],head=h,at=at)
    return s

def affected(s):
    bad=set(s["revocations"])
    for k,v in s["facts"].items():
        if set(v["depends_on"])&bad:bad.add(k)
    return sorted(bad)

def replay(p,policy_pin,ledger_id,events):
    require(type(events) is list and len(events)<=MAX_EVENTS,"CAPACITY")
    s=initial(p,policy_pin,ledger_id)
    for e in events:s=transition(s,e)
    return s

def checkpoint(s,cert,cert_pin,nonce,as_of,max_age=300):
    pin(cert,cert_pin);digest(nonce);timestamp(as_of)
    require(type(max_age) is int and 0<=max_age<=3600,"MAX_AGE")
    exact(cert,"payload signatures")
    p=cert["payload"];exact(p,"schema ledger sequence head policy_sha256 nonce observed_at")
    require(p["schema"]=="janus.beacon.distributed.checkpoint.v1" and p["ledger"]==s["ledger"] and p["nonce"]==nonce,"CHECKPOINT_BINDING")
    require(type(p["sequence"]) is int and p["sequence"]==s["sequence"] and p["head"]==s["head"] and p["policy_sha256"]==sha(canonical(s["policy"])),"CHECKPOINT_MISMATCH")
    at=timestamp(p["observed_at"])
    require(s["at"]<=at<=as_of and as_of-at<=max_age,"CHECKPOINT_TIME")
    signers=quorum(s["policy"]["anchors"],CHECKPOINT,p,cert["signatures"],at)
    return {"schema":"janus.beacon.distributed.report.v1","sequence":s["sequence"],"head":s["head"],
            "checkpoint_signers":signers,"declared_governance_quorum":Q,"declared_anchor_quorum":Q,
            "fault_model":{"n":N,"q":Q,"f":F},"facts":len(s["facts"]),"revoked_or_dependent":affected(s),
            "external_ratification":None,"independent_freshness":None,"distributed_anti_equivocation":None,
            "decision":"STRUCTURAL_CHECKPOINT_CANDIDATE","authority":False,"learning_authorized":False,"production":False}

def main():
    import json
    p=argparse.ArgumentParser()
    for name in ("policy","events","checkpoint"):p.add_argument("--"+name,type=Path,required=True)
    for name in ("policy-pin","checkpoint-pin","ledger-id","nonce"):p.add_argument("--"+name,required=True)
    p.add_argument("--as-of",type=int,required=True)
    a=p.parse_args()
    s=replay(load(a.policy),a.policy_pin,a.ledger_id,load(a.events))
    print(json.dumps(checkpoint(s,load(a.checkpoint),a.checkpoint_pin,a.nonce,a.as_of),sort_keys=True))
if __name__=="__main__":main()
