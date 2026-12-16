"""Read-only authenticated NerdMiner repeat, explicitly owner-authorized.
Existing public BUZZ/ZIM address is resolved at runtime, never printed or stored.
Exactly one subscribe and authorize; never mine, submit or reconnect.
Training/exam reuse the frozen R1 implementation, separate R2 state.
"""
import hashlib,json,os,re,socket,sys,time
from pathlib import Path
from tools import janus_hash_crystal_matched_r1 as base

base.OUT=Path("runtime/hash-crystal-r2-authorized")
base.PROTOCOL=Path("protocol/JANUS_HASH_CRYSTAL_MATCHED_R2_AUTHORIZED.json")
ROOT="https://raw.githubusercontent.com/Hawkar-usls/janus-distributed-ai-swarm/fab1d6a57632a089818e8ed68db3e3d2c12628d2/"
BUZZ="7152cde55f03466ad244eac04358f1ede8eb7b07"
ZIM="3f74550acff5dfb08f7d9743ad221ea730b38308"
NEED=base.NEED

def source(path,blob):
    raw=base.get(ROOT+path,500000)
    NEED(hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==blob,"FIRMWARE_BLOB")
    return raw.decode("utf-8-sig")
def identity():
    b=source("firmware/buzz/Buzz.ino",BUZZ)
    z=source("firmware/zim_geek/Zim.ino",ZIM)
    x=re.findall(r'const char\*\s+BTC_WALLET\s*=\s*"([^"]+)"',b)
    y=re.findall(r'#define\s+ZIM_WALLET_ADDRESS\s+"([^"]+)"',z)
    NEED(len(x)==len(y)==1 and x[0]==y[0] and re.fullmatch(r"(?:bc1[a-z0-9]{20,90}|[13][a-km-zA-HJ-NP-Z1-9]{25,35})",x[0]),"HISTORICAL_ACCOUNT_MISMATCH")
    NEED(re.search(r'const char\*\s+POOL_HOST\s*=\s*"pool\.nerdminers\.org"',b)
         and re.search(r'#define\s+ZIM_POOL_HOST\s+"pool\.nerdminers\.org"',z),"HISTORICAL_POOL_MISMATCH")
    return x[0]+".JANUS-CrystalObserverR2"
def job(j,line):
    NEED(isinstance(j,list) and len(j)==9 and isinstance(j[0],str) and len(j[0])<=256 and isinstance(j[4],list) and len(j[4])<=128 and type(j[8]) is bool,"NOTIFY")
    prev=base.hexbytes(j[1],32)
    ctx={"job_id_digest":base.SHA(j[0].encode()),"coinbase1_digest":base.SHA(base.hexbytes(j[2])) if j[2] else base.SHA(b""),
        "coinbase2_digest":base.SHA(base.hexbytes(j[3])) if j[3] else base.SHA(b""),
        "merkle_digest":base.SHA(b"".join(base.hexbytes(a,32) for a in j[4])),
        "version":base.hexbytes(j[5],4).hex(),"nbits":base.hexbytes(j[6],4).hex(),
        "ntime":base.hexbytes(j[7],4).hex(),"clean":j[8]}
    return {"transport":"AUTHORIZED_NERDMINER_STRATUM_NOTIFY","source_hash":prev.hex(),"source_hash_kind":"STRATUM_PREVHASH_WIRE_BYTES","source_context":ctx,
            "raw_message_sha256":base.SHA(line),"pool":"pool.nerdminers.org","direct_pool":True}
def capture():
    user=identity()
    with socket.create_connection(("pool.nerdminers.org",3333),timeout=8) as sock:
        def send(obj):
            NEED(obj["method"] in ("mining.subscribe","mining.authorize"),"WIRE_ALLOWLIST")
            sock.sendall(json.dumps(obj,separators=(",",":")).encode()+b"\n")
        send({"id":1,"method":"mining.subscribe","params":["JANUS-ReadOnly-R2"]})
        deadline=time.monotonic()+30;buf=b"";auth_sent=False;auth_ok=False;notify=None;count=0
        while time.monotonic()<deadline and count<40:
            sock.settimeout(max(.1,min(5,deadline-time.monotonic())))
            auth_sent_before_recv=auth_sent
            try:part=sock.recv(8192)
            except socket.timeout:continue
            if not part:break
            buf+=part;NEED(len(buf)<=256*1024,"STRATUM_BOUND")
            while b"\n" in buf:
                line,buf=buf.split(b"\n",1);count+=1;NEED(count<=40,"STRATUM_COUNT")
                obj=json.loads(line)
                if not isinstance(obj,dict):continue
                if obj.get("id")==1 and not auth_sent:
                    NEED(obj.get("error") is None and isinstance(obj.get("result"),list),"SUBSCRIBE_REJECTED")
                    send({"id":2,"method":"mining.authorize","params":[user,"x"]});auth_sent=True
                    # Only a notification observed after the authorization request can be selected.
                elif obj.get("id")==2:
                    NEED(auth_sent and obj.get("error") is None and obj.get("result") is True,"AUTHORIZE_REJECTED")
                    auth_ok=True
                elif obj.get("method")=="mining.notify" and auth_sent_before_recv and notify is None:
                    notify=job(obj.get("params"),line)
                if auth_ok and notify is not None:
                    return {**notify,"subscription_accepted":True,"authorization_accepted":True,
                        "identity_verified_against_buzz_and_zim":True,"wire_messages_sent":2,
                        "worker_suffix":"JANUS-CrystalObserverR2"}
        raise ValueError("NO_AUTHORIZED_NOTIFY")
def observe():
    base.scope();q=base.validate_plan()
    try:obj=capture()
    except (OSError,ValueError,KeyError,TypeError,UnicodeError) as exc:
        # Never echo network response text or account data.
        base.save(base.OUT/"event.json",{"schema":"janus.hash.crystal.r2.event","plan":q["sha256"],"status":"HOLD_NO_REAL_SOURCE",
          "failure_class":type(exc).__name__,"no_fallback":True,"mining_submit":False,"nonce_search":False,"authority":False})
        print("HASH_CRYSTAL_R2_HOLD_NO_AUTHORIZED_SOURCE",type(exc).__name__,flush=True);return
    base.save(base.OUT/"event.json",{"schema":"janus.hash.crystal.r2.event","plan":q["sha256"],"status":"OBSERVED",**obj,
      "observed_after_plan_freeze":True,"independent_future_grade":False,"mining_submit":False,"nonce_search":False,"authority":False})
    print("HASH_CRYSTAL_R2_SOURCE",obj["transport"],obj["source_hash"],"AUTH_ACCEPTED__NO_SUBMIT",flush=True)
if __name__=="__main__":
    {"freeze":base.freeze,"observe":observe,"train":base.train,"exam":base.exam}[sys.argv[1]]()
