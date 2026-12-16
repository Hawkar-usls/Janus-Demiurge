"""JANUS CRYSTALS R1: bounded, data-only weight seeding from verified G2 agents.
GitHub artifacts are a relay, not a direct P2P socket. No optimizer transfer,
no autonomous training, no production admission. Reuses NIMB and native codec.
"""
import json, os, re, sys
from pathlib import Path
from tools import conductor_agape_swarm_closed_loop_r1 as agape
from tools import conductor_candidate_continuity_r12 as custody
from tools import nimb_swarm_r2c_successor as nimb
from tools import demiurge_agent_r53 as fingerprints
from janus_model.extensions import native_portable as codec
from janus_model.extensions.temporal_address import seal, verified

AGENTS=("SCOUT_GENESIS_17","SCOUT_HRAIN_02")
CHUNK=nimb.CHUNK
VESSEL_CAP=50*1024*1024
MAX_PAYLOAD=min(VESSEL_CAP,codec.LIMIT)
SCHEMA="janus.crystal.weights.r1"

def need(ok, reason):
    if not ok:
        raise ValueError(reason)

def read_json(path, cap=512*1024):
    need(path.is_file() and not path.is_symlink() and path.stat().st_size<=cap,"JSON_BOUND")
    return json.loads(path.read_bytes())

def save(path, obj):
    nimb.write(path,codec.canonical(obj)+b"\n")

def source():
    s=agape.read(agape.G2/"result.json")
    plan=agape.read(agape.G2/"plan.json")
    need(s["sha256"]==agape.G2_SEAL and s["generation"]==2 and s["plan"]==plan["sha256"] and set(s["agents"])==set(AGENTS),"G2_BIND")
    need(all(v["research_continuation_eligible"] is True and v["optimizer_steps"]==72 for v in s["agents"].values()),"G2_ADMISSION")
    need(len({v["tensor"] for v in s["agents"].values()})==len(AGENTS),"INDIVIDUALITY")
    return s

def opposite(agent):
    need(agent in AGENTS,"AGENT")
    return next(a for a in AGENTS if a!=agent)

def build_manifest(owner, model, s, dest):
    row=s["agents"][owner]
    native, payload=codec.export_native(model,row["archive"]["sha256"])
    need(0<len(payload)<=MAX_PAYLOAD,"CRYSTAL_CAP")
    stripes=[]
    for off in range(0,len(payload),2*CHUNK):
        a=payload[off:off+CHUNK].ljust(CHUNK,b"\0")
        b=payload[off+CHUNK:off+2*CHUNK].ljust(CHUNK,b"\0")
        parts=(a,b,nimb.xor(a,b))
        hashes=[nimb.sha(p) for p in parts]
        for h,p in zip(hashes,parts):
            nimb.write(dest/"pieces"/(h+".vessel"),p)
        stripes.append(hashes)
    m=seal({"schema":SCHEMA,"owner":owner,"generation":s["generation"],
            "parent_receipt":s["sha256"],"source_archive":row["archive"]["sha256"],
            "tensor":row["tensor"],"native":native,"chunk_bytes":CHUNK,
            "logical_capacity":VESSEL_CAP,"payload_bytes":len(payload),
            "stripes":stripes,"authority":False,"optimizer_included":False})
    save(dest/"manifest.json",m)
    return m

def read_piece(path,h):
    need(isinstance(h,str) and re.fullmatch(r"[0-9a-f]{64}",h) is not None,"PIECE_ID")
    p=path/"pieces"/(h+".vessel")
    need(p.is_file() and not p.is_symlink() and p.stat().st_size==CHUNK,"PIECE_SIZE")
    b=p.read_bytes()
    need(nimb.sha(b)==h,"PIECE_SHA")
    return b

def recover(path,owner,s,roles=(0,2)):
    need(len(roles)==2 and len(set(roles))==2 and all(i in range(3) for i in roles),"ROLES")
    m=read_json(path/"manifest.json")
    row=s["agents"][owner]; native=m["native"]
    need(verified(m) and m["schema"]==SCHEMA and m["owner"]==owner
         and m["generation"]==s["generation"] and m["parent_receipt"]==s["sha256"]
         and m["source_archive"]==row["archive"]["sha256"] and m["tensor"]==row["tensor"]
         and m["authority"] is False and m["optimizer_included"] is False
         and m["chunk_bytes"]==CHUNK and m["logical_capacity"]==VESSEL_CAP,"CRYSTAL_BIND")
    size=m["payload_bytes"]
    need(type(size) is int and 0<size<=MAX_PAYLOAD and len(m["stripes"])==(size+2*CHUNK-1)//(2*CHUNK),"CRYSTAL_SIZE")
    parts={}; buf=bytearray()
    for stripe in m["stripes"]:
        need(len(stripe)==3 and all(isinstance(h,str) and re.fullmatch(r"[0-9a-f]{64}",h) for h in stripe),"STRIPE")
        got={i:read_piece(path,stripe[i]) for i in roles}
        missing=next(i for i in range(3) if i not in got)
        got[missing]=nimb.xor(*got.values())
        need(nimb.sha(got[missing])==stripe[missing],"PARITY")
        for i in range(3):parts[stripe[i]]=got[i]
        buf.extend(got[0]);buf.extend(got[1])
    raw=bytes(buf[:size])
    model=codec.restore_native(native,raw,row["archive"]["sha256"],native["sha256"])
    need(fingerprints.tensors(model)==row["tensor"],"DONOR_TENSOR")
    return m,model,parts

def advertise(root,owner,seeder,m):
    save(root/"advert.json",seal({"schema":"janus.crystal.advert.r1","owner":owner,
        "seeder":seeder,"crystal":m["sha256"],"tensor":m["tensor"],"run":os.environ["GITHUB_RUN_ID"],
        "attempt":os.environ["GITHUB_RUN_ATTEMPT"],"authority":False}))

def validate_advert(root,owner,seeder,m):
    a=read_json(root/"advert.json")
    need(verified(a) and a["schema"]=="janus.crystal.advert.r1" and a["owner"]==owner and a["seeder"]==seeder and a["crystal"]==m["sha256"] and a["tensor"]==m["tensor"] and a["run"]==os.environ["GITHUB_RUN_ID"] and a["attempt"]==os.environ["GITHUB_RUN_ATTEMPT"] and a["authority"] is False,"ADVERT_BIND")
    return a

def seed(agent,dest):
    s=source();v=s["agents"][agent]
    model,_,_,offset=custody.restore(agape.G2,v["archive"],agent,v["tensor"],dest.parent/(agent+"-restore"),v["parent_tensor"],s["plan"])
    need(offset==72,"OWN_HEREDITY")
    m=build_manifest(agent,model,s,dest)
    m2,restored,_=recover(dest,agent,s)
    need(m2==m and fingerprints.tensors(restored)==fingerprints.tensors(model),"OWN_REPLAY")
    advertise(dest,agent,agent,m)
    print("CRYSTAL_SEED",agent,m["sha256"],m["payload_bytes"],len(m["stripes"]),flush=True)

def receive(agent,seed_root,dest):
    owner=opposite(agent);s=source()
    own=s["agents"][agent]; peer=s["agents"][owner]
    # Restore only the receiver's own original lineage. Donor is reconstructed solely
    # from the peer relay; its original G2 archive is never opened by this command.
    receiver,_,_,offset=custody.restore(agape.G2,own["archive"],agent,own["tensor"],dest.parent/(agent+"-restore"),own["parent_tensor"],s["plan"])
    need(offset==72,"OWN_HEREDITY")
    m,donor,parts=recover(seed_root,owner,s)
    a=validate_advert(seed_root,owner,owner,m)
    own_state=receiver.state_dict(); foreign=donor.state_dict()
    compatible=(receiver.config.to_dict()==donor.config.to_dict() and set(own_state)==set(foreign)
        and all(t.shape==foreign[k].shape and t.dtype==foreign[k].dtype for k,t in own_state.items()))
    need(compatible and own["tensor"]!=peer["tensor"] and fingerprints.tensors(receiver)==own["tensor"],"COMPATIBILITY_OR_IDENTITY")
    for h,b in parts.items():nimb.write(dest/"pieces"/(h+".vessel"),b)
    save(dest/"manifest.json",m);advertise(dest,owner,agent,m)
    save(dest/"receipt.json",seal({"schema":"janus.crystal.exchange.r1","recipient":agent,"owner":owner,"source_advert":a["sha256"],"crystal":m["sha256"],
        "recipient_tensor_before":own["tensor"],"recipient_tensor_after":fingerprints.tensors(receiver),
        "donor_tensor":fingerprints.tensors(donor),"compatible":compatible,"verified_piece_reads":2*len(m["stripes"]),
        "payload_bytes":m["payload_bytes"],"reseed_ready":True,"transport":"GITHUB_ARTIFACT_RELAY",
        "request_origin":"OPERATOR_ASSIGNED_PILOT","candidate_application":False,"gradient_updates":0,"authority":False}))
    print("CRYSTAL_RECEIVE_RESEED",agent,owner,m["sha256"],flush=True)

def witness(root,dest):
    s=source();rows=[]
    for recipient in AGENTS:
        owner=opposite(recipient)
        seed=root/("seed-"+owner);relay=root/("reseed-"+recipient)
        m,_,_=recover(seed,owner,s,roles=(0,1));orig=validate_advert(seed,owner,owner,m)
        m2,model,_=recover(relay,owner,s,roles=(1,2));adv=validate_advert(relay,owner,recipient,m2)
        rec=read_json(relay/"receipt.json")
        need(m==m2 and verified(rec) and rec["recipient"]==recipient and rec["owner"]==owner
             and rec["source_advert"]==orig["sha256"] and rec["crystal"]==m["sha256"]
             and rec["recipient_tensor_before"]==rec["recipient_tensor_after"]==s["agents"][recipient]["tensor"]
             and rec["donor_tensor"]==fingerprints.tensors(model)==s["agents"][owner]["tensor"]
             and rec["compatible"] is True and rec["reseed_ready"] is True
             and rec["candidate_application"] is False and rec["authority"] is False and rec["gradient_updates"]==0,"EXCHANGE_BIND")
        rows.append({"recipient":recipient,"owner":owner,"crystal":m["sha256"],
                     "receipt":rec["sha256"],"reseed_advert":adv["sha256"],"payload_bytes":m["payload_bytes"],
                     "stripes":len(m["stripes"]),"independent_reseed_verified":True})
    save(dest,seal({"schema":"janus.crystal.swarm.r1.result","status":"EXCHANGE_AND_RESEED_PASS__LEARNING_HOLD",
                   "run":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"source":s["sha256"],
                   "rows":rows,"transport":"GITHUB_ARTIFACT_RELAY","direct_p2p":False,
                   "autonomous_demands":0,"production_promotion":False,"gradient_updates":0,"authority":False}))
    print("CRYSTAL_SWARM_EXCHANGE_AND_RESEED_PASS",json.dumps(rows,sort_keys=True),flush=True)

def main():
    need(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main","SCOPE")
    mode=sys.argv[1]
    if mode=="seed":seed(sys.argv[2],Path(sys.argv[3]))
    elif mode=="receive":receive(sys.argv[2],Path(sys.argv[3]),Path(sys.argv[4]))
    elif mode=="witness":witness(Path(sys.argv[2]),Path(sys.argv[3]))
    else:raise ValueError("MODE")

if __name__=="__main__":main()
