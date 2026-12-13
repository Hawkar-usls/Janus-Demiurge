"""BitTorrent-inspired bounded transfer of original NIMB objects.
Receiver cache, requested pieces, two-of-three recovery, integrity, replay.
Operator-assigned demands; no autonomous agent or learning claim.
"""
import json,os,re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tools import nimb_swarm_r2c_successor as swarm
from janus_model.extensions.temporal_address import seal,verified,digest

PROTOCOL = "https://github.com/Hawkar-usls/janus-meta-registry/blob/691aacd08e4573d9af84e0b0003d15d15589476b/data/JANUS-NIMB-SWARM-PEER-EXCHANGE-R1-PROTOCOL-2026-12-13.json"
PINS = {"Hawkar-usls/Janus_Genesis":"0a3e9746e859ed12739f7b3c9a8dca14c78021fe","Hawkar-usls/Demi_Head":"166ff4c4b9ffb583cdd52d4158f07e563a10509d","Hawkar-usls/Janus-AGAPE":"20e874d3ccc91d05ffa6169a002a140876262bcc25f3b3c10ad4b4100ad18422"}
SOURCE = Path("janus_model/state/nimb_swarm/r2c-agents/49039820300-1/result.json")
SOURCE_SEAL = "0f00dedfa5c8a6ca0bcccc20ecef34f1478611a618c5fbc01779759979b00cdb"
MANIFEST = "bd9e8eb0d7a44ea073a6ace1da94afbdc9cca8b11272bd98f90c57a11578d38c"
OUT = Path("demiurge/conductor/state/NIMB_SWARM_PEER_EXCHANGE_R1")
REQUESTS = (("SCOUT_HRAIN_02","SCOUT_GENESIS_17",(0,2,1)),
            ("SCOUT_GENESIS_17","SCOUT_HRAIN_02",(1,2,0)))
MAX_ATTEMPTS = 36
CHUNK = swarm.CHUNK
HEX = re.compile(r"[0-9a-f]{64}")

def need(ok,msg):
    if not ok:
        raise ValueError(msg)

def manifest():
    source=json.loads(SOURCE.read_bytes())
    need(verified(source) and source["sha256"]==SOURCE_SEAL
         and source["authority"] is False and source["native_training_resume_verified"] is True
         and source["swarm"]["manifest_sha256"]==MANIFEST
         and source["swarm"]["lineage"]==swarm.LINEAGE
         and {v["agent"]:v["archive_sha256"] for v in source["swarm"]["agents"]}==swarm.ARCHIVES,
         "SOURCE_BIND")
    need(set(PINS)==set(swarm.PEERS) and all(re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})",s) for s in PINS.values()),"PIN_BIND")
    with ThreadPoolExecutor(max_workers=3) as pool:
        raw=list(pool.map(lambda repo:swarm.get(repo,PINS[repo],str(swarm.ROOT/"manifest.json"),128000),swarm.PEERS))
    objs=[json.loads(v) for v in raw]
    m=objs[0]
    need(all(v==m for v in objs) and swarm.sha(swarm.canonical(m))==MANIFEST,"MANIFEST_CONSENSUS")
    need(m["schema"]=="janus.nimb.swarm.agent_manifest.r2c.v1"
         and m["lineage"]==swarm.LINEAGE and m["source_ref"]==swarm.REF
         and m["peers"]==list(swarm.PEERS) and m["chunk"]==CHUNK
         and m["authority"] is False and len(m["files"])==2
         and {f["agent"]:f["sha256"] for f in m["files"]}==swarm.ARCHIVES,"MANIFEST_BIND")
    for f in m["files"]:
        n=f["bytes"]
        need(type(n) is int and 0<n<=swarm.CAP and len(f["stripes"])==(n+2*CHUNK-1)//(2*CHUNK)==6,"OBJECT_BOUND")
        need(all(len(s)==3 and all(isinstance(h,str) and HEX.fullmatch(h) for h in s) for s in f["stripes"]),"STRIPE_BIND")
    return {f["agent"]:f for f in m["files"]}

class Session:
    def __init__(self,recipient,owner,order,f,account):
        self.recipient,self.owner,self.order,self.f,self.account=recipient,owner,order,f,account
        self.cache={}
        self.events=[]
        self.cache_hits=0
        self.id=digest({"protocol":PROTOCOL,"recipient":recipient,"owner":owner,"object":f["sha256"],"manifest":MANIFEST})
    def get_piece(self,role,h):
        repo=swarm.PEERS[role]
        try:
            b=swarm.get(repo,PINS[repo],str(swarm.ROOT/"chunks"/(h+".bin")),CHUNK)
            need(len(b)==CHUNK and swarm.sha(b)==h,"SHARD_HASH")
            return b,None
        except (ValueError,OSError) as exc:
            return None,type(exc).__name__
    def receive(self):
        output=bytearray()
        for index,stripe in enumerate(self.f["stripes"]):
            got={}
            # Only distinct shard roles contribute to recovery, even if bytes coincide.
            for role in self.order:
                h=stripe[role]
                if h in self.cache:
                    b=self.cache[h]
                    need(len(b)==CHUNK and swarm.sha(b)==h,"CACHE_HASH")
                    got[role]=b
                    self.cache_hits+=1
                if len(got)==2:break
            wanted=[i for i in self.order if i not in got][:2-len(got)]
            if wanted:
                need(self.account["attempts"]+len(wanted)<=MAX_ATTEMPTS,"NETWORK_BOUND")
                self.account["attempts"]+=len(wanted)
                with ThreadPoolExecutor(max_workers=2) as pool:
                    fetched=list(pool.map(lambda i:self.get_piece(i,stripe[i]),wanted))
                for i,(b,err) in zip(wanted,fetched):
                    self.record(index,i,stripe[i],b,err,False)
                    if b is not None:got[i]=b
            for i in self.order:
                if len(got)==2:break
                if i in got or i in wanted:continue
                need(self.account["attempts"]<MAX_ATTEMPTS,"NETWORK_BOUND")
                self.account["attempts"]+=1
                b,err=self.get_piece(i,stripe[i])
                self.record(index,i,stripe[i],b,err,True)
                if b is not None:got[i]=b
            need(len(got)==2,"INSUFFICIENT_PIECES")
            missing=next(i for i in range(3) if i not in got)
            got[missing]=swarm.xor(*got.values())
            need(swarm.sha(got[missing])==stripe[missing],"PARITY")
            self.cache[stripe[missing]]=got[missing]
            need(len(self.cache)*CHUNK<=12*1024*1024,"CACHE_BOUND")
            output.extend(got[0]);output.extend(got[1])
        raw=bytes(output[:self.f["bytes"]])
        need(swarm.sha(raw)==self.f["sha256"],"OBJECT_HASH")
        return raw
    def record(self,index,i,h,b,err,fallback):
        self.events.append({"stripe":index,"role":i,"provider":swarm.PEERS[i],"ref":PINS[swarm.PEERS[i]],"piece":h,
                            "status":"VERIFIED" if b is not None else "HOLD","error_class":err,"fallback":fallback,
                            "verified_bytes":len(b) if b is not None else 0})
        if b is not None:
            self.cache[h]=b
            self.account["verified_bytes"]+=len(b)
    def run(self):
        raw=self.receive()
        n=self.account["attempts"]
        before=self.cache_hits
        replay=self.receive()
        need(raw==replay and self.account["attempts"]==n,"REPLAY_NETWORK")
        return seal({"demand_id":self.id,"recipient":self.recipient,"owner":self.owner,
                     "request_origin":"OPERATOR_ASSIGNED","object_sha256":swarm.sha(raw),"object_bytes":len(raw),
                     "whole_object_verified":True,"events":self.events,"cache_pieces":len(self.cache),
                     "replay_cache_hits":self.cache_hits-before,"replay_network_reads":0,
                     "recipient_agent_consumed":False,"semantic_utility":None,"authority":False})

def check_terminal(r):
    need(verified(r) and r["protocol"]==PROTOCOL and r["status"]=="TRANSPORT_PASS__AGENT_APPLICATION_HOLD"
         and r["authority"] is False and len(r["requests"])==2,"TERMINAL_BIND")
    need({(v["recipient"],v["owner"]) for v in r["requests"]}=={(a,b) for a,b,_ in REQUESTS}
         and all(verified(v) and v["object_sha256"]==swarm.ARCHIVES[v["owner"]]
                 and v["whole_object_verified"] is True and v["replay_network_reads"]==0 for v in r["requests"]),
         "TERMINAL_REQUESTS")

def main():
    need(os.environ.get("GITHUB_REPOSITORY")==swarm.SOURCE and os.environ.get("GITHUB_REF")=="refs/heads/main","SCOPE")
    terminal=OUT/"pilot.json"
    if terminal.exists():
        check_terminal(json.loads(terminal.read_bytes()))
        print("SWARM_PEER_EXCHANGE_R1 existing terminal; no data reads")
        return
    account={"attempts":0,"verified_bytes":0}
    result={"schema":"janus.nimb.swarm.peer_exchange.r1.receipt","protocol":PROTOCOL,
            "run":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],
            "manifest_sha256":MANIFEST,"source_seal":SOURCE_SEAL,"requests":[],"account":account,
            "manifest_count":0,"status":"HOLD","authority":False,"gradient_updates_new":0,"gs_delta":0,
            "actual_agent_generated_demands":0,"actual_agent_applications":0,"payload_persisted":False}
    try:
        files=manifest()
        result["manifest_count"]=3
        for recipient,owner,order in REQUESTS:
            session=Session(recipient,owner,order,files[owner],account)
            try:
                result["requests"].append(session.run())
            except (ValueError,OSError,KeyError,TypeError) as exc:
                result["incomplete_request"]={"recipient":recipient,"owner":owner,"events":session.events,
                                              "error_class":type(exc).__name__}
                raise
        result["status"]="TRANSPORT_PASS__AGENT_APPLICATION_HOLD"
    except (ValueError,OSError,KeyError,TypeError) as exc:
        result["status"]="HOLD_TRANSPORT"
        result["error_class"]=type(exc).__name__
    OUT.mkdir(parents=True,exist_ok=True)
    dest=terminal if result["status"].startswith("TRANSPORT_PASS") else OUT/(result["run"]+"-"+result["attempt"]+".json")
    with dest.open("x",encoding="utf-8") as f:
        json.dump(seal(result),f,sort_keys=True,allow_nan=False);f.write("\n")
    print("SWARM_PEER_EXCHANGE_R1",result["status"],account)

if __name__=="__main__":
    main()
