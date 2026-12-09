"""Index verified resident snapshots without choosing a production winner."""
import argparse, hashlib, json, re
from pathlib import Path

HEX=re.compile(r"[a-f0-9]{64}")
TOPA_HISTORY="d487aa18945bcfd386499643747d9eabf4e3b50729d2e132f1c4c344181233fc"
ORGANS={"TOPA","SWARM","GENESIS"}

def require(condition, why):
    if not condition:
        raise ValueError(why)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def json_bytes(value):
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()

def lineage(row, content):
    organ=row["organ"]
    sha=digest(content)
    require(row["state_sha256"]==sha,"CHECKPOINT_BYTES_MISMATCH")
    data=json.loads(content)
    proof=row["result"]
    record={"organ":organ,"checkpoint_sha256":sha,"snapshot_name":organ+"-state.json",
            "mode":row["checkpoint_mode"],"promotion":False}
    if organ=="TOPA":
        p,c=data["parent"],data["child"]
        require(p["agent_id"]==c["agent_id"] and proof["same_uuid"] is True,"AGENT_ID_CHANGED")
        require(type(p["generation"]) is int and type(c["generation"]) is int and
                c["generation"]==p["generation"]+1,"GENERATION_DISCONTINUITY")
        require(bool(HEX.fullmatch(c["parent_sha256"])) and c["parent_sha256"]==proof["source_genome_sha"],"PARENT_LINK_MISMATCH")
        require(bool(HEX.fullmatch(proof["descendant_genome_sha"])) and proof["descendant_genome_sha"]!=proof["source_genome_sha"],"DESCENDANT_NOT_DISTINCT")
        require(row["historical_checkpoint_replayed"] is False,"HISTORICAL_STATUS_CONFLATION")
        record.update(agent_id=c["agent_id"],generation=c["generation"],parent_generation=p["generation"],
                      parent_genome_sha256=c["parent_sha256"],genome_sha256=proof["descendant_genome_sha"],
                      ordering="verified_parent_link_and_generation_not_clock",
                      historical_reference={"sha256":TOPA_HISTORY,"role":"memory_reference",
                                            "bytes_available_here":False,"restore_verified":False})
    else:
        g=data["genome"]
        require(g["agent_id"]==proof["agent_id"] and proof["same_uuid"] is True,"AGENT_ID_CHANGED")
        require(type(g["generation"]) is int and g["generation"]>=0,"INVALID_GENERATION")
        record.update(agent_id=g["agent_id"],generation=g["generation"],ordering="verified_existing_snapshot")
    return record

def main():
    p=argparse.ArgumentParser()
    p.add_argument("receipts",type=Path)
    p.add_argument("cache",type=Path)
    a=p.parse_args()
    doc=json.loads((a.receipts/"cycle.json").read_bytes())
    require(doc.get("organism_status")=="HOLD","UNEXPECTED_ADMISSION")
    rows=doc["results"]
    require(len(rows)==3 and {r["organ"] for r in rows}==ORGANS,"INVALID_ORGAN_SET")
    records=[]; verified={}
    for row in rows:
        if row["status"]!="PASS_BOUNDED_ORIGINAL_CONTRACT":continue
        organ=row["organ"]; content=(a.receipts/(organ+"-state.json")).read_bytes()
        records.append(lineage(row,content)); verified[organ]=content
    require(records,"NO_VERIFIED_STATES")
    index={"schema":"janus.organ.snapshot.lineage.v1","cycle_id":doc["cycle_id"],
           "snapshots":records,"runtime_timestamp_is_identity_order":False,
           "cache_role":"acceleration_only_not_durable_archive","production_head_changed":False}
    payload=json_bytes(index)
    (a.receipts/"snapshot-lineage.json").write_bytes(payload)
    a.cache.mkdir(parents=True,exist_ok=False)
    (a.cache/"snapshot-lineage.json").write_bytes(payload)
    for organ,content in verified.items():
        (a.cache/(organ+"-state.json")).write_bytes(content)
    print("JANUS_SNAPSHOT_LINEAGE "+json.dumps({"index_sha256":digest(payload),"index":index},ensure_ascii=False),flush=True)

if __name__=="__main__":main()
