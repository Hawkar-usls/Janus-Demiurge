"""Integrate original NIMB reference journal with the completed same-cycle JSON."""
import hashlib,json,sys
from pathlib import Path
from tempfile import TemporaryDirectory
from nimb_r2 import Journal

def sha(raw):return hashlib.sha256(raw).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
def load(path):return json.loads(path.read_bytes())
def save(path,obj):path.write_bytes(canonical(obj)+b"\n")

def run(root,prior):
    cursor=load(root/"cursor.json");cycle=cursor["cycle"]
    assert cursor["next"]==3 and set(cursor["completed"])=={"TOPA","SWARM","GENESIS"}
    records=[]
    with TemporaryDirectory() as t:
        db=Path(t)/"nimb.db"
        j=Journal(db)
        for rank,organ in enumerate(("TOPA","SWARM","GENESIS")):
            prev=(prior/(organ+".json")).read_bytes(); now=(root/(organ+".json")).read_bytes()
            q=json.loads(now)
            assert q["cycle"]==cycle and q["parent_receipt_sha256"]==sha(prev)
            assert cursor["completed"][organ]==sha(now)
            s0=j.state({"organ":organ,"sha256":sha(prev),"role":"parent"})
            s1=j.state({"organ":organ,"sha256":sha(now),"role":"descendant"})
            b=j.fork(rank,s0,nonce=cycle+"-parent")
            b1=j.fork(rank,s1,parent=b,nonce=cycle+"-descendant")
            eid=j.record(b1,cycle+":"+organ,"SUCCESS",{"source_snapshot_sha256":sha(prev),"result_snapshot_sha256":sha(now)})
            records.append({"organ":organ,"event_id":eid,"old_sha256":sha(prev),"new_sha256":sha(now)})
        memory=Journal(db).memory()
        assert len(memory["events"])==3 and not memory["conflicts"]
    report={"schema":"janus.nimb.reference.memory.v1","cycle_id":cycle,"source":"pinned original Demi_Head NIMB R2",
            "evidence_class":"SIMULATION","organ":"NIMB","status":"PASS_BOUNDED_APPEND_ONLY_MEMORY",
            "production_admission":False,"records":records,"memory":memory}
    save(root/"nimb-memory.json",report)
    for v in ("1.0","1.1"):
        packet={"schema":"janus.organ.gateway","version":v,"cycle_id":cycle,"organ":"NIMB",
                "kind":"MEMORY_RESULT","status":report["status"],
                "source":{"adapter":"nimb-reference-r2","receipt_sha256":sha((root/"nimb-memory.json").read_bytes())}}
        if v=="1.1":packet["diagnostics"]={"records":len(records),"scope":"local journal, JSON export only"}
        packet["message_id"]=sha(canonical(packet))
        save(root/("nimb-gateway-"+v+".json"),packet)
    print("JANUS_NIMB_SAME_CYCLE "+json.dumps({"cycle_id":cycle,"records":len(records),"evidence_class":"SIMULATION","status":report["status"]}),flush=True)
if __name__=="__main__": run(Path(sys.argv[1]),Path(sys.argv[2]))
