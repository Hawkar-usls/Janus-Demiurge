"""Strict two-peer recovery of the existing R65D public memory.
Each invocation accesses only the nominated two repository stores.
No original payload fallback, no production checkpoint writes.
"""
import json,sys
from pathlib import Path
from tools import nimb_swarm_r1 as s

def recover(out,indices):
    s.need(len(indices)==2 and len(set(indices))==2 and all(i in range(3) for i in indices),"PAIR_SCOPE")
    indices=tuple(sorted(indices));peers=[s.PEERS[i] for i in indices]
    manifests=[s.get(peer,"main",str(s.ROOT/"manifest.json"),128000) for peer in peers]
    s.need(manifests[0]==manifests[1],"PAIR_MANIFEST_CONSENSUS")
    m=json.loads(manifests[0])
    s.need(m["schema"]=="janus.nimb.swarm.r1" and m["encoding"]=="2_DATA_1_XOR" and m["authority"] is False and m["source_pair"]==s.PAIR and m["source_ref"]==s.REF and m["bytes"]==s.TOTAL and m["chunk_bytes"]==s.CHUNK and m["peers"]==list(s.PEERS) and len(m["stripes"])==(s.TOTAL+2*s.CHUNK-1)//(2*s.CHUNK),"PAIR_MANIFEST")
    s.need(len(m["files"])==4 and {x["path"]:x["sha256"] for x in m["files"]}==s.FILES,"PAIR_FILE_BIND")
    raw=bytearray();reads=0
    for stripe in m["stripes"]:
        s.need(len(stripe)==3 and all(len(h)==64 and all(c in "0123456789abcdef" for c in h) for h in stripe),"PAIR_STRIPE")
        shards={}
        for i in indices:
            b=s.get(s.PEERS[i],"main",str(s.ROOT/"chunks"/(stripe[i]+".bin")),s.CHUNK)
            s.need(len(b)==s.CHUNK and s.sha(b)==stripe[i],"PAIR_CHUNK");shards[i]=b;reads+=1
        if 0 not in shards:shards[0]=s.xor(shards[1],shards[2])
        if 1 not in shards:shards[1]=s.xor(shards[0],shards[2])
        if 2 not in shards:shards[2]=s.xor(shards[0],shards[1])
        s.need(all(s.sha(shards[i])==stripe[i] for i in range(3)),"PAIR_REBUILT_CHUNK")
        raw.extend(shards[0]);raw.extend(shards[1])
    data=bytes(raw[:s.TOTAL]);off=0;files=[]
    for f in m["files"]:
        size=f["bytes"];s.need(type(size) is int and 0<size<=16_000_000,"PAIR_FILE_SIZE")
        b=data[off:off+size];off+=size
        s.need(len(b)==size and s.sha(b)==s.FILES[f["path"]],"PAIR_REASSEMBLY")
        s.immutable(out/"restored"/f["path"],b);files.append({"path":f["path"],"bytes":size,"sha256":s.sha(b)})
    s.need(off==s.TOTAL and reads==30,"PAIR_ACCOUNTING")
    record={"schema":"janus.nimb.swarm.pair_readback.r1.v1","source_pair":s.PAIR,"manifest_sha256":s.sha(s.canonical(m)),"peers":peers,"excluded_peer":s.PEERS[next(i for i in range(3) if i not in indices)],"fragment_reads":reads,"manifest_reads":2,"source_payload_used":False,"original_bytes":s.TOTAL,"exact_files":files,"restored_sha256":s.sha(data),"scope":"excluded store is never queried, not a physical outage; tensor validation separate","native_training_resume_verified":False,"authority":False}
    s.immutable(out/"result.json",s.canonical(record)+b"\n")
    print("SWARM_PAIR_READBACK",s.canonical(record).decode(),flush=True)
if __name__=="__main__":
    recover(Path(sys.argv[1]),tuple(int(v) for v in sys.argv[2:]))
