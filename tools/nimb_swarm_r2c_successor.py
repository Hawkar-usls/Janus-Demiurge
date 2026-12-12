"""R2C: one bounded successor handoff from verified R2B agent continuations.
Two-peer recovery never reads the original archive. Public, finite pilot.
"""
import hashlib,json,sys,urllib.request
from pathlib import Path
SOURCE="Hawkar-usls/Janus-Demiurge"
REF="8d2ce91ceffb25a0922fc08a7e4bafb436241efe"
BASE="janus_model/state/nimb_swarm/r2b-agents/49039227865-1"
LINEAGE="664a92909f279db1cd86d42aacf4c8c7d10e932b8a74f68c22e183d8fa9cf173"
ROOT=Path("state/nimb_swarm/r2c")/LINEAGE
PEERS=("Hawkar-usls/Janus_Genesis","Hawkar-usls/Demi_Head","Hawkar-usls/Janus-AGAPE")
ARCHIVES={"SCOUT_GENESIS_17":"2b8e1e427942ddd79ff36c35fd53534bf2fd83a979912a3650d934c367cb9063","SCOUT_HRAIN_02":"e1329feb07598758c3c1af6abb708b995a70513257a74e98b7607a135064a0f4"}
CHUNK=512*1024
CAP=8*1024*1024
def need(x,msg):
    if not x:raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def get(repo,ref,path,limit):
    need(repo in (*PEERS,SOURCE),"R2C_SCOPE")
    with urllib.request.urlopen(f"https://raw.githubusercontent.com/{repo}/{ref}/{path}",timeout=40) as r:b=r.read(limit+1)
    need(0<len(b)<=limit,"R2C_BOUND");return b
def xor(a,b):
    need(len(a)==len(b)==CHUNK,"R2C_XOR")
    return (int.from_bytes(a,"big")^int.from_bytes(b,"big")).to_bytes(CHUNK,"big")
def write(p,b):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():need(p.read_bytes()==b,"R2C_IMMUTABLE")
    else:
        with p.open("xb") as f:f.write(b)
def seed(peer):
    need(peer in PEERS,"R2C_PEER");role=PEERS.index(peer)
    receipt=json.loads(get(SOURCE,REF,BASE+"/result.json",128000))
    need(receipt["sha256"]==LINEAGE and sha(canonical({k:v for k,v in receipt.items() if k!="sha256"}))==LINEAGE and receipt["gradient_updates"]==8 and receipt["authority"] is False and receipt["production_promotion"] is False and receipt["distinct_tensor_lineages"] is True,"R2C_SOURCE_RECEIPT")
    need({a:v["candidate_archive_sha256"] for a,v in receipt["agents"].items()}==ARCHIVES and all(v["final_optimizer_steps"]==40 and v["local_gate"] is True for v in receipt["agents"].values()),"R2C_SOURCE_LINEAGES")
    files=[];blocks={}
    for agent,digest in ARCHIVES.items():
        raw=get(SOURCE,REF,BASE+"/"+agent+".continuity.json.gz",CAP)
        need(sha(raw)==digest,"R2C_ARCHIVE_HASH")
        stripes=[]
        for off in range(0,len(raw),2*CHUNK):
            a=raw[off:off+CHUNK].ljust(CHUNK,b"\0")
            b=raw[off+CHUNK:off+2*CHUNK].ljust(CHUNK,b"\0")
            shards=(a,b,xor(a,b));hashes=[sha(x) for x in shards]
            stripes.append(hashes);blocks[hashes[role]]=shards[role]
        files.append({"agent":agent,"sha256":digest,"bytes":len(raw),"stripes":stripes})
    need(sum(len(x) for x in blocks.values())<=CAP,"R2C_PEER_CAP")
    # One additional bounded generation. Count physical files, including old R2B.
    # No deletion, no quota evasion, no unbounded extension.
    old_bytes=sum(p.stat().st_size for p in Path("state/nimb_swarm/r2b").glob("*/chunks/*.bin") if p.is_file())
    new_bytes=sum(p.stat().st_size for p in ROOT.parent.glob("*/chunks/*.bin") if p.is_file())
    same_bytes=sum(p.stat().st_size for p in (ROOT/"chunks").glob("*.bin") if p.is_file())
    need(old_bytes>0 and old_bytes<=CAP and new_bytes-same_bytes+sum(len(x) for x in blocks.values())<=CAP and old_bytes+new_bytes-same_bytes+sum(len(x) for x in blocks.values())<=2*CAP,"R2C_CUMULATIVE_CAP")
    print("R2C_CAPACITY",old_bytes,new_bytes-same_bytes+sum(len(x) for x in blocks.values()),2*CAP,flush=True)
    for h,b in blocks.items():write(ROOT/"chunks"/(h+".bin"),b)
    m={"schema":"janus.nimb.swarm.agent_manifest.r2c.v1","lineage":LINEAGE,"source_ref":REF,"peers":list(PEERS),"chunk":CHUNK,"files":files,"authority":False}
    write(ROOT/"manifest.json",canonical(m)+b"\n")
    print("R2C_SEED",peer,len(blocks),sum(len(x) for x in blocks.values()),sha(canonical(m)),flush=True)
def recover(out,indices):
    need(len(indices)==2 and len(set(indices))==2 and all(i in range(3) for i in indices),"R2C_PAIR")
    peers=[PEERS[i] for i in indices]
    manifests=[get(peer,"main",str(ROOT/"manifest.json"),128000) for peer in peers]
    need(manifests[0]==manifests[1],"R2C_MANIFEST_CONSENSUS")
    m=json.loads(manifests[0])
    need(m["schema"]=="janus.nimb.swarm.agent_manifest.r2c.v1" and m["lineage"]==LINEAGE and m["source_ref"]==REF and m["peers"]==list(PEERS) and m["chunk"]==CHUNK and m["authority"] is False and len(m["files"])==2 and {f["agent"]:f["sha256"] for f in m["files"]}==ARCHIVES,"R2C_MANIFEST")
    rows=[]
    for f in m["files"]:
        size=f["bytes"];need(type(size) is int and 0<size<=CAP and len(f["stripes"])==(size+2*CHUNK-1)//(2*CHUNK),"R2C_SIZE")
        stream=bytearray()
        for stripe in f["stripes"]:
            need(len(stripe)==3 and all(len(h)==64 and all(c in "0123456789abcdef" for c in h) for h in stripe),"R2C_STRIPE")
            shards={}
            for i in indices:
                b=get(PEERS[i],"main",str(ROOT/"chunks"/(stripe[i]+".bin")),CHUNK)
                need(len(b)==CHUNK and sha(b)==stripe[i],"R2C_CHUNK")
                shards[i]=b
            missing=next(i for i in range(3) if i not in indices)
            shards[missing]=xor(shards[indices[0]],shards[indices[1]])
            need(sha(shards[missing])==stripe[missing],"R2C_PARITY")
            stream.extend(shards[0]);stream.extend(shards[1])
        raw=bytes(stream[:size]);need(sha(raw)==ARCHIVES[f["agent"]],"R2C_RECONSTRUCT")
        write(out/(f["agent"]+".continuity.json.gz"),raw)
        rows.append({"agent":f["agent"],"archive_sha256":sha(raw),"bytes":len(raw),"fragment_reads":2*len(f["stripes"])})
    result={"schema":"janus.nimb.swarm.agent_pair.r2c.v1","lineage":LINEAGE,"peers":peers,"excluded_peer":PEERS[next(i for i in range(3) if i not in indices)],"manifest_sha256":sha(canonical(m)),"agents":rows,"source_payload_used":False,"authority":False}
    write(out/"readback.json",canonical(result)+b"\n");print("R2C_RECOVERY",canonical(result).decode(),flush=True)
if __name__=="__main__":
    if sys.argv[1]=="seed":seed(sys.argv[2])
    elif sys.argv[1]=="recover":recover(Path(sys.argv[2]),tuple(int(x) for x in sys.argv[3:]))
    else:raise ValueError("R2C_MODE")
