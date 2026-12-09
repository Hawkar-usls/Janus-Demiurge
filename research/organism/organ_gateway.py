"""Versioned JANUS organ protocol. Transport-neutral and evidence-preserving."""
from __future__ import annotations
import argparse, hashlib, json, re
from pathlib import Path

VERSIONS=("1.1","1.0")
ORGANS={"TOPA","SWARM","GENESIS"}
OUTCOMES={"PASS_BOUNDED_ORIGINAL_CONTRACT","HOLD"}
SCHEMA="janus.organ.gateway"
HEX=re.compile(r"[a-f0-9]{64}")

def canonical(value):
    return json.dumps(value,allow_nan=False,sort_keys=True,separators=(",",":")).encode()

def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()

def negotiate(peer):
    if not isinstance(peer,(list,tuple)) or any(not isinstance(v,str) for v in peer):
        raise ValueError("INVALID_VERSION_LIST")
    for v in VERSIONS:
        if v in peer:
            return v
    raise ValueError("NO_COMMON_PROTOCOL_VERSION")

def envelope(row,cycle,peer):
    if row.get("organ") not in ORGANS or row.get("cycle_id")!=cycle:
        raise ValueError("WRONG_DESTINATION_OR_CYCLE")
    status=row.get("status")
    if status not in OUTCOMES:
        raise ValueError("UNKNOWN_LEGACY_STATUS")
    source={"adapter":"resident-reference-v1","receipt_sha256":digest(row)}
    evidence={"runner_state_sha256":None,"result_sha256":None}
    if status=="PASS_BOUNDED_ORIGINAL_CONTRACT":
        proof=row.get("result")
        if not isinstance(proof,dict):
            raise ValueError("MISSING_SOURCE_RESULT")
        organ=row["organ"]
        expected="PASS_RESIDENCE_REFERENCE" if organ=="TOPA" else "PASS_RESIDENT_REFERENCE"
        if not (proof.get("status")==expected and proof.get("same_uuid") is True
                and type(proof.get("constructor_calls")) is int and proof["constructor_calls"]==0):
            raise ValueError("BAD_RESIDENT_RECEIPT")
        state=row.get("state_sha256")
        if not isinstance(state,str) or not HEX.fullmatch(state):
            raise ValueError("BAD_CHECKPOINT_DIGEST")
        evidence={"runner_state_sha256":state,"result_sha256":digest(proof)}
    v=negotiate(peer)
    message={"schema":SCHEMA,"version":v,"cycle_id":cycle,"organ":row["organ"],
             "kind":"RESIDENT_RESULT","status":status,"source":source,"evidence":evidence}
    if v=="1.1":
        # Optional presentation only. Never alter status or evidence when downgrading.
        message["diagnostics"]={k:row[k] for k in ("reason","elapsed_s") if k in row}
    message["message_id"]=digest(message)
    return message

def adapt_document(doc,peer):
    cycle=doc.get("cycle_id")
    if not isinstance(cycle,str) or not cycle.isdecimal():
        raise ValueError("INVALID_CYCLE")
    if doc.get("external_providers")!=0 or doc.get("organism_status")!="HOLD":
        raise ValueError("OUTSIDE_REFERENCE_SCOPE")
    rows=doc.get("results")
    if not isinstance(rows,list) or len(rows)!=len(ORGANS) or {r.get("organ") for r in rows}!=ORGANS:
        raise ValueError("MISSING_OR_DUPLICATE_ORGAN")
    packets=[envelope(r,cycle,peer) for r in rows]
    if len({m["message_id"] for m in packets})!=len(packets):
        raise ValueError("DUPLICATE_RECEIPT")
    return {"cycle_id":cycle,"version":negotiate(peer),"packets":packets,
            "authority_delta":0,"organism_status":"HOLD","live_transport_verified":False}


def attach_catalog(doc,key,catalog,peer):
    result=adapt_document(doc,peer)
    cycle=result["cycle_id"]
    if (key.get("cycle_id")!=cycle or key.get("providers")!=["public_github_cpu"]
            or type(key.get("paid_budget")) is not int or key["paid_budget"]!=0
            or type(key.get("max_jobs")) is not int or key["max_jobs"]!=1
            or not isinstance(key.get("source_sha256"),str) or not HEX.fullmatch(key["source_sha256"])):
        raise ValueError("INVALID_KEY_BUDGET_RECEIPT")
    slots=catalog.get("actual",{}).get("dashboard",{}).get("organs",{})
    if not isinstance(slots,dict) or len(slots)!=60 or "MEMORY_CORTEX" not in slots:
        raise ValueError("INVALID_METROLOGY_CATALOG")
    refs={p["organ"]:p for p in result["packets"]}
    inventory=[]
    for organ in sorted(set(slots)|ORGANS|{"KEY"}):
        if organ=="KEY":
            task={"organ":organ,"status":"PUBLIC_CPU_BUDGET_VERIFIED","receipt_sha256":digest(key),
                  "scope":"same cycle, one public GitHub CPU job, not downstream admission"}
        elif organ in refs:
            task={"organ":organ,"status":refs[organ]["status"],"message_id":refs[organ]["message_id"]}
        else:
            task={"organ":organ,"status":"HOLD_NO_ADAPTER","message_id":None}
        inventory.append(task)
    result["inventory"]=inventory
    result["configured_result_adapters"]=len(refs)
    result["catalog_slots"]=len(slots)
    return result

def self_test():
    c="123"
    good={"cycle_id":c,"organ":"TOPA","status":"PASS_BOUNDED_ORIGINAL_CONTRACT","state_sha256":"a"*64,
          "result":{"status":"PASS_RESIDENCE_REFERENCE","same_uuid":True,"constructor_calls":0},"elapsed_s":1}
    vals=[envelope(good,c,p) for p in (("1.0",),("1.0","1.1"))]
    assert [x["version"] for x in vals]==["1.0","1.1"]
    for k in ("status","evidence","source"):
        assert vals[0][k]==vals[1][k]
    assert "diagnostics" not in vals[0] and vals[1]["diagnostics"]=={"elapsed_s":1}
    hold=envelope({"cycle_id":c,"organ":"SWARM","status":"HOLD","reason":"test"},c,("1.1",))
    assert hold["status"]=="HOLD" and hold["evidence"]["result_sha256"] is None
    tests=[(good,c,("2.0",)),(good,"999",("1.0",)),
           ({**good,"state_sha256":"bad"},c,("1.1",)),
           ({**good,"result":{**good["result"],"same_uuid":False}},c,("1.1",))]
    for row,cycle,versions in tests:
        try:
            envelope(row,cycle,versions)
        except ValueError:
            continue
        raise AssertionError("accepted invalid receipt")
    doc={"cycle_id":c,"organism_status":"HOLD","external_providers":0,
         "results":[good,{"cycle_id":c,"organ":"SWARM","status":"HOLD"},{"cycle_id":c,"organ":"GENESIS","status":"HOLD"}]}
    assert len(adapt_document(doc,("1.0",))["packets"])==3
    try:
        adapt_document({**doc,"results":[good,good,good]},("1.1",))
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate accepted")
    slots={k:{} for k in ["MEMORY_CORTEX"]+["S"+str(n) for n in range(59)]}
    key={"cycle_id":c,"providers":["public_github_cpu"],"paid_budget":0,"max_jobs":1,"source_sha256":"1"*64}
    cat={"actual":{"dashboard":{"organs":slots}}}
    projected=attach_catalog(doc,key,cat,("1.1",))
    by={row["organ"]:row["status"] for row in projected["inventory"]}
    assert by["KEY"]=="PUBLIC_CPU_BUDGET_VERIFIED" and by["MEMORY_CORTEX"]=="HOLD_NO_ADAPTER"
    try:
        attach_catalog(doc,{**key,"cycle_id":"999"},cat,("1.1",))
    except ValueError:
        pass
    else:
        raise AssertionError("accepted mismatched KEY receipt")
    print("JANUS_ORGAN_GATEWAY_COMPATIBILITY_SELF_TEST_PASS")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--in",dest="source",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--peer-version",action="append",default=[])
    p.add_argument("--key",type=Path);p.add_argument("--catalog",type=Path)
    a=p.parse_args()
    if a.self_test: self_test()
    else:
        if not a.source or not a.out: p.error("--in and --out required")
        doc=json.loads(a.source.read_bytes())
        if bool(a.key)!=bool(a.catalog): p.error("--key and --catalog must be supplied together")
        result=(attach_catalog(doc,json.loads(a.key.read_bytes()),json.loads(a.catalog.read_bytes()),a.peer_version)
                if a.key else adapt_document(doc,a.peer_version))
        a.out.write_bytes(canonical(result)+b"\n")
