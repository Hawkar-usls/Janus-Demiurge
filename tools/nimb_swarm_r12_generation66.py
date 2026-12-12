"""NIMB SWARM R1.2 generation 66: bounded public research payload custody, 2-of-3 XOR stripes.
No model execution, no private input, no cross-repository write credentials.
A seed is not proof of availability until a separate reader verifies its bytes.
"""
import hashlib,json,sys,time,urllib.request
from pathlib import Path
SOURCE="Hawkar-usls/Janus-Demiurge"
REF="8d84dc95895ca510ebdd5426fe60647f4146cd98"
BASE="research/nimb_overflow/r1/49035906207/1"
PAIR="0cebf8b94564802d67afb62688d40208ca8ad469158728913a6e95d419f645f4"
ROOT=Path("state/nimb_swarm/r1")/PAIR
PEERS=("Hawkar-usls/Janus_Genesis","Hawkar-usls/Demi_Head","Hawkar-usls/Janus-AGAPE")
FILES={"final/latest-receipt.json":"41eeeccbd8f150026272fcd2101b790c290223973fe3b559f931b6d5fbdcaa85","final/latest.json":"e60597aa819f8a1c651180aeeb0f72450034664c33868e68284acc4014f204a6","first/latest-receipt.json":"7192a2846b4dfc0f0a3dffc5f6301f73463bfe4f4230bece01fdaf83b0da158c","first/latest.json":"dcda8237eaf8682fb48e172a5864c45fc775e5b17367df2a1a9f32ad3b06fc4e"}
CHUNK=512*1024
TOTAL=14760446
def need(x,msg):
    if not x:raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()
def get(repo,ref,path,limit):
    need(repo in (*PEERS,SOURCE) and (ref=="main" or len(ref)==40),"SWARM_SCOPE")
    url=f"https://raw.githubusercontent.com/{repo}/{ref}/{path}"
    with urllib.request.urlopen(url,timeout=35) as r:
        b=r.read(limit+1)
    need(len(b)<=limit,"SWARM_BYTE_LIMIT")
    return b
def xor(a,b):
    need(len(a)==len(b),"SWARM_XOR_LENGTH")
    return (int.from_bytes(a,"big")^int.from_bytes(b,"big")).to_bytes(len(a),"big")
def immutable(p,b):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():need(p.read_bytes()==b,"SWARM_IMMUTABLE_CONFLICT")
    else:
        with p.open("xb") as f:f.write(b)
def seed(peer):
    # Two retained generations, bounded cumulative store; never delete.
    store=ROOT.parent
    existing=sum(p.stat().st_size for p in store.glob("*/chunks/*.bin") if p.is_file())
    own=sum(p.stat().st_size for p in (ROOT/"chunks").glob("*.bin") if p.is_file())
    need(existing-own+15*CHUNK<=16*1024*1024,"SWARM_TOTAL_PEER_BUDGET")
    need(peer in PEERS,"SWARM_PEER")
    role=PEERS.index(peer)
    files=[];parts=[]
    for name,digest in FILES.items():
        b=get(SOURCE,REF,BASE+"/"+name,16_000_000)
        need(sha(b)==digest,"SWARM_SOURCE_HASH")
        files.append({"path":name,"bytes":len(b),"sha256":digest});parts.append(b)
    data=b"".join(parts);need(len(data)==TOTAL,"SWARM_SOURCE_SIZE")
    stripes=[]
    for off in range(0,len(data),2*CHUNK):
        a=data[off:off+CHUNK].ljust(CHUNK,b"\0")
        b=data[off+CHUNK:off+2*CHUNK].ljust(CHUNK,b"\0")
        shards=(a,b,xor(a,b));hashes=[sha(x) for x in shards]
        stripes.append(hashes)
        immutable(ROOT/"chunks"/(hashes[role]+".bin"),shards[role])
    plan={"schema":"janus.nimb.swarm.r1","source_pair":PAIR,"source_ref":REF,"files":files,"bytes":TOTAL,"chunk_bytes":CHUNK,"peers":list(PEERS),"stripes":stripes,"encoding":"2_DATA_1_XOR","authority":False}
    immutable(ROOT/"manifest.json",canonical(plan)+b"\n")
    need(sum(p.stat().st_size for p in (ROOT/"chunks").glob("*.bin"))<=8*1024*1024,"SWARM_PEER_BUDGET")
    print("SWARM_SEEDED",peer,role,len(stripes),sha(canonical(plan)),flush=True)
def verify(out):
    # No access to original source payload here. All three pair combinations.
    manifests=[get(peer,"main",str(ROOT/"manifest.json"),128000) for peer in PEERS]
    need(manifests[0]==manifests[1]==manifests[2],"SWARM_MANIFEST_CONSENSUS")
    m=json.loads(manifests[0]);need(m["source_pair"]==PAIR and m["source_ref"]==REF and m["bytes"]==TOTAL and m["chunk_bytes"]==CHUNK and m["peers"]==list(PEERS) and len(m["stripes"])==(TOTAL+2*CHUNK-1)//(2*CHUNK),"SWARM_MANIFEST")
    need({x["path"]:x["sha256"] for x in m["files"]}==FILES and len(m["files"])==4,"SWARM_FILE_BIND")
    streams={(0,1):bytearray(),(0,2):bytearray(),(1,2):bytearray()}
    for stripe in m["stripes"]:
        need(len(stripe)==3 and all(len(h)==64 and all(c in "0123456789abcdef" for c in h) for h in stripe),"SWARM_STRIPE")
        shards=[get(peer,"main",str(ROOT/"chunks"/(stripe[i]+".bin")),CHUNK) for i,peer in enumerate(PEERS)]
        need(all(len(b)==CHUNK and sha(b)==stripe[i] for i,b in enumerate(shards)),"SWARM_SHARD_HASH")
        a,b,p=shards
        for key,pair in (((0,1),(a,b)),((0,2),(a,xor(a,p))),((1,2),(xor(b,p),b))):
            streams[key].extend(pair[0]);streams[key].extend(pair[1])
    results=[]
    for key,stream in streams.items():
        raw=bytes(stream[:TOTAL]);off=0
        for f in m["files"]:
            size=f["bytes"];need(isinstance(size,int) and 0<size<=16_000_000,"SWARM_FILE_SIZE")
            b=raw[off:off+size];off+=size;need(sha(b)==FILES[f["path"]],"SWARM_REASSEMBLY")
            if key==(0,1):immutable(out/"restored"/f["path"],b)
        need(off==TOTAL,"SWARM_TOTAL")
        results.append({"peers":[PEERS[i] for i in key],"exact_files":4,"sha256":sha(raw)})
    result={"schema":"janus.nimb.swarm.readback.r1","source_pair":PAIR,"manifest_sha256":sha(canonical(m)),"original_bytes":TOTAL,"stripe_count":len(m["stripes"]),"exact_reconstructions":results,"source_payload_used":False,"native_training_resume_verified":False,"authority":False}
    immutable(out/"result.json",canonical(result)+b"\n");print("SWARM_READBACK",canonical(result).decode(),flush=True)
def recover(out,indices):
    need(len(indices)==2 and len(set(indices))==2 and all(i in range(3) for i in indices),"PAIR_SCOPE")
    indices=tuple(sorted(indices));peers=[PEERS[i] for i in indices]
    manifests=[get(peer,"main",str(ROOT/"manifest.json"),128000) for peer in peers]
    need(manifests[0]==manifests[1],"PAIR_MANIFEST_CONSENSUS")
    m=json.loads(manifests[0])
    need(m["schema"]=="janus.nimb.swarm.r1" and m["encoding"]=="2_DATA_1_XOR" and m["authority"] is False and m["source_pair"]==PAIR and m["source_ref"]==REF and m["bytes"]==TOTAL and m["chunk_bytes"]==CHUNK and m["peers"]==list(PEERS) and len(m["stripes"])==(TOTAL+2*CHUNK-1)//(2*CHUNK),"PAIR_MANIFEST")
    need(len(m["files"])==4 and {x["path"]:x["sha256"] for x in m["files"]}==FILES,"PAIR_FILE_BIND")
    raw=bytearray();reads=0
    for stripe in m["stripes"]:
        need(len(stripe)==3 and all(len(h)==64 and all(c in "0123456789abcdef" for c in h) for h in stripe),"PAIR_STRIPE")
        shards={}
        for i in indices:
            b=get(PEERS[i],"main",str(ROOT/"chunks"/(stripe[i]+".bin")),CHUNK)
            need(len(b)==CHUNK and sha(b)==stripe[i],"PAIR_CHUNK");shards[i]=b;reads+=1
        if 0 not in shards:shards[0]=xor(shards[1],shards[2])
        if 1 not in shards:shards[1]=xor(shards[0],shards[2])
        if 2 not in shards:shards[2]=xor(shards[0],shards[1])
        need(all(sha(shards[i])==stripe[i] for i in range(3)),"PAIR_REBUILT_CHUNK")
        raw.extend(shards[0]);raw.extend(shards[1])
    data=bytes(raw[:TOTAL]);off=0;files=[]
    for f in m["files"]:
        size=f["bytes"];need(type(size) is int and 0<size<=16_000_000,"PAIR_FILE_SIZE")
        b=data[off:off+size];off+=size
        need(len(b)==size and sha(b)==FILES[f["path"]],"PAIR_REASSEMBLY")
        immutable(out/"restored"/f["path"],b);files.append({"path":f["path"],"bytes":size,"sha256":sha(b)})
    need(off==TOTAL and reads==30,"PAIR_ACCOUNTING")
    record={"schema":"janus.nimb.swarm.pair_readback.r1.v1","source_pair":PAIR,"manifest_sha256":sha(canonical(m)),"peers":peers,"excluded_peer":PEERS[next(i for i in range(3) if i not in indices)],"fragment_reads":reads,"manifest_reads":2,"source_payload_used":False,"original_bytes":TOTAL,"exact_files":files,"restored_sha256":sha(data),"scope":"excluded store is never queried, not a physical outage; tensor validation separate","native_training_resume_verified":False,"authority":False}
    immutable(out/"result.json",canonical(record)+b"\n")
    print("SWARM_PAIR_READBACK",canonical(record).decode(),flush=True)
if __name__=="__main__":
    if sys.argv[1]=="seed":seed(sys.argv[2])
    elif sys.argv[1]=="pair":recover(Path(sys.argv[2]),tuple(int(v) for v in sys.argv[3:]))
    else:raise ValueError("SWARM_MODE")
