"""R2B: immutable repository shards of two existing R7 agent biographies.
Two-peer recovery never reads the original archive. Public, finite pilot.
"""
import hashlib,json,sys,urllib.request
from pathlib import Path
SOURCE="Hawkar-usls/Janus-Demiurge"
REF="f8eb7c9fc4ca19c50c02563e62fcd669c0339161"
BASE="janus_model/state/population-r7/cycles/3-49013162574"
LINEAGE="c315d70804548b8c3e5dbb07d678fdf7eb52407b1c39cfbcaba8d3e6dbf0422b"
ROOT=Path("state/nimb_swarm/r2b")/LINEAGE
PEERS=("Hawkar-usls/Janus_Genesis","Hawkar-usls/Demi_Head","Hawkar-usls/Janus-AGAPE")
ARCHIVES={"SCOUT_GENESIS_17":"61836c313886d63bed68f286cc69a0853e544156e55612e5e704010529eee3e0","SCOUT_HRAIN_02":"5af107940cc98e4d0eb64b646a31e0ac6d8a2e56905a97149f3644cc97684266"}
CHUNK=512*1024
CAP=8*1024*1024
def need(x,msg):
    if not x:raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def get(repo,ref,path,limit):
    need(repo in (*PEERS,SOURCE),"R2B_SCOPE")
    with urllib.request.urlopen(f"https://raw.githubusercontent.com/{repo}/{ref}/{path}",timeout=40) as r:b=r.read(limit+1)
    need(0<len(b)<=limit,"R2B_BOUND");return b
def xor(a,b):
    need(len(a)==len(b)==CHUNK,"R2B_XOR")
    return (int.from_bytes(a,"big")^int.from_bytes(b,"big")).to_bytes(CHUNK,"big")
def write(p,b):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():need(p.read_bytes()==b,"R2B_IMMUTABLE")
    else:
        with p.open("xb") as f:f.write(b)
def seed(peer):
    need(peer in PEERS,"R2B_PEER");role=PEERS.index(peer)
    files=[];blocks={}
    for agent,digest in ARCHIVES.items():
        raw=get(SOURCE,REF,BASE+"/"+agent+".continuity.json.gz",CAP)
        need(sha(raw)==digest,"R2B_ARCHIVE_HASH")
        stripes=[]
        for off in range(0,len(raw),2*CHUNK):
            a=raw[off:off+CHUNK].ljust(CHUNK,b"\0")
            b=raw[off+CHUNK:off+2*CHUNK].ljust(CHUNK,b"\0")
            shards=(a,b,xor(a,b));hashes=[sha(x) for x in shards]
            stripes.append(hashes);blocks[hashes[role]]=shards[role]
        files.append({"agent":agent,"sha256":digest,"bytes":len(raw),"stripes":stripes})
    need(sum(len(x) for x in blocks.values())<=CAP,"R2B_PEER_CAP")
    # Scope is a separate, explicit 8 MiB pilot; never deletes old data.
    existing={p.stem for p in ROOT.parent.glob("*/chunks/*.bin")}
    need(len(existing|set(blocks))*CHUNK<=CAP,"R2B_CUMULATIVE_CAP")
    for h,b in blocks.items():write(ROOT/"chunks"/(h+".bin"),b)
    m={"schema":"janus.nimb.swarm.agent_manifest.r2b.v1","lineage":LINEAGE,"source_ref":REF,"peers":list(PEERS),"chunk":CHUNK,"files":files,"authority":False}
    write(ROOT/"manifest.json",canonical(m)+b"\n")
    print("R2B_SEED",peer,len(blocks),sum(len(x) for x in blocks.values()),sha(canonical(m)),flush=True)
def recover(out,indices):
    need(len(indices)==2 and len(set(indices))==2 and all(i in range(3) for i in indices),"R2B_PAIR")
    peers=[PEERS[i] for i in indices]
    manifests=[get(peer,"main",str(ROOT/"manifest.json"),128000) for peer in peers]
    need(manifests[0]==manifests[1],"R2B_MANIFEST_CONSENSUS")
    m=json.loads(manifests[0])
    need(m["schema"]=="janus.nimb.swarm.agent_manifest.r2b.v1" and m["lineage"]==LINEAGE and m["source_ref"]==REF and m["peers"]==list(PEERS) and m["chunk"]==CHUNK and m["authority"] is False and len(m["files"])==2 and {f["agent"]:f["sha256"] for f in m["files"]}==ARCHIVES,"R2B_MANIFEST")
    rows=[]
    for f in m["files"]:
        size=f["bytes"];need(type(size) is int and 0<size<=CAP and len(f["stripes"])==(size+2*CHUNK-1)//(2*CHUNK),"R2B_SIZE")
        stream=bytearray()
        for stripe in f["stripes"]:
            need(len(stripe)==3 and all(len(h)==64 and all(c in "0123456789abcdef" for c in h) for h in stripe),"R2B_STRIPE")
            shards={}
            for i in indices:
                b=get(PEERS[i],"main",str(ROOT/"chunks"/(stripe[i]+".bin")),CHUNK)
                need(len(b)==CHUNK and sha(b)==stripe[i],"R2B_CHUNK")
                shards[i]=b
            missing=next(i for i in range(3) if i not in indices)
            shards[missing]=xor(shards[indices[0]],shards[indices[1]])
            need(sha(shards[missing])==stripe[missing],"R2B_PARITY")
            stream.extend(shards[0]);stream.extend(shards[1])
        raw=bytes(stream[:size]);need(sha(raw)==ARCHIVES[f["agent"]],"R2B_RECONSTRUCT")
        write(out/(f["agent"]+".continuity.json.gz"),raw)
        rows.append({"agent":f["agent"],"archive_sha256":sha(raw),"bytes":len(raw),"fragment_reads":2*len(f["stripes"])})
    result={"schema":"janus.nimb.swarm.agent_pair.r2b.v1","lineage":LINEAGE,"peers":peers,"excluded_peer":PEERS[next(i for i in range(3) if i not in indices)],"manifest_sha256":sha(canonical(m)),"agents":rows,"source_payload_used":False,"authority":False}
    write(out/"readback.json",canonical(result)+b"\n");print("R2B_RECOVERY",canonical(result).decode(),flush=True)
if __name__=="__main__":
    if sys.argv[1]=="seed":seed(sys.argv[2])
    elif sys.argv[1]=="recover":recover(Path(sys.argv[2]),tuple(int(x) for x in sys.argv[3:]))
    else:raise ValueError("R2B_MODE")
