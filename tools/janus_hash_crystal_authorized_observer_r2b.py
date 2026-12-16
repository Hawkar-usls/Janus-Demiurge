"""One explicitly owner-authorized historical BUZZ wire-compatible retry.
No mining, share submission, fallback, persistent connections or retry loops.
"""
import json,socket,sys,time
from pathlib import Path
from tools import janus_hash_crystal_authorized_observer_r2 as r2
base=r2.base
base.OUT=Path("runtime/hash-crystal-r2b-authorized")
base.PROTOCOL=Path("protocol/JANUS_HASH_CRYSTAL_MATCHED_R2B_AUTHORIZED.json")
NEED=base.NEED
DIAG={"identity_verified":False,"tcp_connected":False,"subscription_accepted":False,"authorization_accepted":False,"notify_seen":False,"wire_messages_sent":0,"difficulty_requested":300,"difficulty_suggestion_sent":False,"difficulty_server":None,"difficulty_confirmed":False}
SAFE={"FIRMWARE_BLOB","HISTORICAL_ACCOUNT_MISMATCH","HISTORICAL_POOL_MISMATCH","HTTP_BOUND","STRATUM_BOUND","STRATUM_COUNT","SUBSCRIBE_REJECTED","AUTHORIZE_REJECTED","NOTIFY","NOTIFY_LENGTH","HEX","HEX_SIZE","NO_AUTHORIZED_NOTIFY","SOCKET_CLOSED"}
def capture():
    user=r2.identity().rsplit(".",1)[0]+".JANUS-CrystalObserverR2B"
    DIAG["identity_verified"]=True
    with socket.create_connection(("pool.nerdminers.org",3333),timeout=8) as sock:
        DIAG["tcp_connected"]=True
        # Historical BUZZ sends both JSON-RPC messages immediately via println.
        requests=[{"id":1,"method":"mining.subscribe","params":["NerdMinerV2/JANUS-CrystalObserverR2B"]},
                  {"id":2,"method":"mining.authorize","params":[user,"x"]}]
        NEED([m["method"] for m in requests]==["mining.subscribe","mining.authorize"],"WIRE")
        sock.sendall(b"".join(json.dumps(m,separators=(",",":")).encode()+b"\r\n" for m in requests))
        DIAG["wire_messages_sent"]=2
        deadline=time.monotonic()+30;buf=b"";notify=None;count=0
        while time.monotonic()<deadline and count<40:
            sock.settimeout(max(.1,min(5,deadline-time.monotonic())))
            try:part=sock.recv(8192)
            except socket.timeout:continue
            if not part:raise ValueError("SOCKET_CLOSED")
            buf+=part;NEED(len(buf)<=256*1024,"STRATUM_BOUND")
            while b"\n" in buf:
                line,buf=buf.split(b"\n",1);count+=1;NEED(count<=40,"STRATUM_COUNT")
                obj=json.loads(line)
                if not isinstance(obj,dict):continue
                if obj.get("id")==1:
                    NEED(obj.get("error") is None and isinstance(obj.get("result"),list),"SUBSCRIBE_REJECTED")
                    DIAG["subscription_accepted"]=True
                elif obj.get("id")==2:
                    NEED(obj.get("error") is None and obj.get("result") is True,"AUTHORIZE_REJECTED")
                    DIAG["authorization_accepted"]=True
                    suggestion={"id":3,"method":"mining.suggest_difficulty","params":[300]}
                    sock.sendall(json.dumps(suggestion,separators=(",",":")).encode()+b"\r\n")
                    DIAG["wire_messages_sent"]+=1
                    DIAG["difficulty_suggestion_sent"]=True
                elif obj.get("method")=="mining.set_difficulty":
                    params=obj.get("params")
                    if isinstance(params,list) and params and isinstance(params[0],(int,float)) and not isinstance(params[0],bool):
                        DIAG["difficulty_server"]=params[0]
                        DIAG["difficulty_confirmed"]=params[0]==300
                elif obj.get("method")=="mining.notify" and notify is None:
                    DIAG["notify_seen"]=True
                    j=obj.get("params");NEED(isinstance(j,list) and 9<=len(j)<=12,"NOTIFY_LENGTH")
                    notify=r2.job(j[:9],line)
                if DIAG["subscription_accepted"] and DIAG["authorization_accepted"] and notify is not None:
                    return {**notify,**DIAG,"worker_suffix":"JANUS-CrystalObserverR2B","identity_verified_against_buzz_and_zim":True}
        raise ValueError("NO_AUTHORIZED_NOTIFY")
def observe():
    base.scope();q=base.validate_plan()
    try:obj=capture()
    except (OSError,ValueError,KeyError,TypeError,UnicodeError) as exc:
        reason=str(exc) if type(exc) is ValueError and str(exc) in SAFE else type(exc).__name__
        base.save(base.OUT/"event.json",{"schema":"janus.hash.crystal.r2b.event","plan":q["sha256"],"status":"HOLD_NO_REAL_SOURCE","reason":reason,**DIAG,"no_fallback":True,"mining_submit":False,"nonce_search":False,"authority":False})
        print("HASH_CRYSTAL_R2B_HOLD",reason,json.dumps(DIAG,sort_keys=True),flush=True);return
    base.save(base.OUT/"event.json",{"schema":"janus.hash.crystal.r2b.event","plan":q["sha256"],"status":"OBSERVED",**obj,
          "observed_after_plan_freeze":True,"independent_future_grade":False,"mining_submit":False,"nonce_search":False,"authority":False})
    print("HASH_CRYSTAL_R2B_SOURCE",obj["transport"],obj["source_hash"],"AUTH_ACCEPTED__NO_SUBMIT",flush=True)
if __name__=="__main__":
    {"freeze":base.freeze,"observe":observe,"train":base.train,"exam":base.exam}[sys.argv[1]]()
