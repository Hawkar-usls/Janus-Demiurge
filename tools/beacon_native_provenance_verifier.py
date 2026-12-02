"""R2.8G.2: read-only Ed25519 receipt and declared provenance verification.
Caller-supplied pins and time are trust inputs, not independently attested here.
Never grants execution, learning or conflict-release authority.
"""
import argparse
import base64
import hashlib
import itertools
import json
import re
import subprocess
import tempfile
from pathlib import Path

MAX_JSON=2_000_000
MAX_OUTPUT=65_536
PREFIX=b"JANUS-BEACON-ANCHOR-RECEIPT-V1\x00"
SPKI=bytes.fromhex("302a300506032b6570032100")

def require(ok,reason):
    if not ok:raise ValueError(reason)

def exact(x,keys):
    require(type(x) is dict and set(x)==set(keys.split()),"FIELDS")

def ident(x):
    require(type(x) is str and re.fullmatch(r"[A-Za-z0-9_.:-]{1,96}",x) is not None,"ID")
    return x

def digest(x):
    require(type(x) is str and re.fullmatch(r"[0-9a-f]{64}",x) is not None,"DIGEST")
    return x

def timestamp(x):
    require(type(x) is int and 0<=x<=2**53-1,"TIME")
    return x

def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")

def sha(raw):return hashlib.sha256(raw).hexdigest()
def pin(x,h):
    require(sha(canonical(x))==digest(h),"PIN_MISMATCH")

def decode(x,n=None):
    require(type(x) is str and len(x)<=4*((MAX_OUTPUT+2)//3),"BASE64")
    raw=base64.b64decode(x,validate=True)
    require(base64.b64encode(raw).decode()==x and (len(raw)==n if n is not None else len(raw)<=MAX_OUTPUT),"BASE64")
    return raw

def closure(graph,node,path=frozenset()):
    require(node in graph and node not in path,"PROVENANCE_GRAPH")
    out={node}
    for parent in graph[node]:
        out.update(closure(graph,parent,path|{node}))
    return out

def validate_registry(r):
    exact(r,"schema graph keys used_nonces")
    require(r["schema"]=="janus.beacon.anchor.registry.v1","SCHEMA")
    g=r["graph"];keys=r["keys"];used=r["used_nonces"]
    require(type(g) is dict and 0<len(g)<=64 and type(keys) is dict and 0<len(keys)<=32 and type(used) is list and len(used)<=4096,"CAPACITY")
    for node,parents in g.items():
        ident(node)
        require(type(parents) is list and len(parents)<=8,"GRAPH")
        for p in parents:ident(p)
        require(len(set(parents))==len(parents),"GRAPH")
    # bounded graph: memoized DFS detects cycles without exponential expansion
    memo={}
    def visit(node,path=frozenset()):
        require(node in g and node not in path,"PROVENANCE_GRAPH")
        if node not in memo:
            out={node}
            for p in g[node]:out.update(visit(p,path|{node}))
            memo[node]=out
        return memo[node]
    for node in g:visit(node)
    for key,k in keys.items():
        ident(key);exact(k,"operator node public_key_b64 not_before not_after revoked")
        ident(k["operator"]);ident(k["node"]);require(k["node"] in g,"PROVENANCE_GRAPH")
        decode(k["public_key_b64"],32)
        require(timestamp(k["not_before"])<timestamp(k["not_after"]) and type(k["revoked"]) is bool,"KEY_LIFECYCLE")
    for n in used:digest(n)
    require(len(set(used))==len(used),"NONCE_LEDGER")
    return memo

def validate_challenge(c,now):
    exact(c,"schema nonce issued_at expires_at input_sha256 code_sha256 kind")
    require(c["schema"]=="janus.beacon.anchor.challenge.v1" and c["kind"]=="DETERMINISTIC_CANARY_REPRODUCTION","SCHEMA")
    for k in ("nonce","input_sha256","code_sha256"):digest(c[k])
    start,end=timestamp(c["issued_at"]),timestamp(c["expires_at"])
    require(start<=timestamp(now)<=end and 0<end-start<=86400,"CHALLENGE_TIME")

def verify_ed25519(key,payload,sig):
    with tempfile.TemporaryDirectory() as t:
        p=Path(t)
        (p/"key.der").write_bytes(SPKI+key)
        (p/"message").write_bytes(PREFIX+canonical(payload))
        (p/"sig").write_bytes(sig)
        q=subprocess.run(["openssl","pkeyutl","-verify","-pubin","-keyform","DER","-inkey",str(p/"key.der"),"-rawin","-in",str(p/"message"),"-sigfile",str(p/"sig")],capture_output=True,timeout=5)
        require(q.returncode==0,"SIGNATURE")

def verify_receipt(e,r,rh,c,ch,now):
    exact(e,"payload signature_b64 output_b64")
    p=e["payload"];exact(p,"schema registry_sha256 challenge_sha256 key_id observed_at output_sha256")
    require(p["schema"]=="janus.beacon.anchor.receipt.v1" and p["registry_sha256"]==rh and p["challenge_sha256"]==ch,"RECEIPT_BINDING")
    key=ident(p["key_id"]);require(key in r["keys"],"UNREGISTERED_KEY")
    k=r["keys"][key];at=timestamp(p["observed_at"])
    require(not k["revoked"] and k["not_before"]<=at<=now<=k["not_after"],"KEY_LIFECYCLE")
    require(c["issued_at"]<=at<=c["expires_at"],"RECEIPT_TIME")
    require(sha(decode(e["output_b64"]))==digest(p["output_sha256"]),"OUTPUT_BINDING")
    verify_ed25519(decode(k["public_key_b64"],32),p,decode(e["signature_b64"],64))
    return p

def evaluate(r,rh,c,ch,envelopes,now):
    pin(r,rh);pin(c,ch);graph=validate_registry(r);validate_challenge(c,now)
    require(c["nonce"] not in r["used_nonces"],"REPLAY_NONCE")
    require(type(envelopes) is list and len(envelopes)<=32,"CAPACITY")
    valid=[];errors=[]
    for i,e in enumerate(envelopes):
        try:valid.append(verify_receipt(e,r,rh,c,ch,now))
        except (ValueError,TypeError,KeyError,subprocess.TimeoutExpired,OSError) as ex:errors.append({"index":i,"reason":str(ex)[:96]})
    outputs=sorted({p["output_sha256"] for p in valid})
    ids=sorted({p["key_id"] for p in valid})
    pairs=[]
    for a,b in itertools.combinations(ids,2):
        x,y=r["keys"][a],r["keys"][b]
        if x["operator"]!=y["operator"] and x["public_key_b64"]!=y["public_key_b64"] and graph[x["node"]].isdisjoint(graph[y["node"]]):pairs.append([a,b])
    decision=("CONFLICT_HOLD" if len(outputs)>1 else "INVALID_RECEIPT_HOLD" if errors else "STRUCTURAL_RECOVERY_CANDIDATE" if pairs and len(outputs)==1 else "INDEPENDENCE_HOLD")
    result={"schema":"janus.beacon.anchor.verification.v1","registry_sha256":rh,"challenge_sha256":ch,"as_of":now,"valid_receipts":len(valid),"distinct_keys":ids,"disjoint_declared_pairs":pairs,"output_digests":outputs,"rejected":errors,"decision":decision,"registry_external_ratification":None,"source_independence_attested":None,"external_time_attested":None,"execution_attested":None,"durable_replay_protection":None,"conflict_release":False,"authority":False,"learning_authorized":False,"production":False}
    return {**result,"sha256":sha(canonical(result))}

def load(path):
    def pairs(items):
        out={}
        for k,v in items:
            require(k not in out,"DUPLICATE_JSON_KEY");out[k]=v
        return out
    require(path.is_file() and not path.is_symlink() and path.stat().st_size<=MAX_JSON,"FILE")
    return json.loads(path.read_bytes(),object_pairs_hook=pairs,parse_constant=lambda x:require(False,"NONFINITE"))

def main():
    p=argparse.ArgumentParser()
    for name in ("registry","challenge","receipts"):p.add_argument("--"+name,type=Path,required=True)
    for name in ("registry-sha256","challenge-sha256"):p.add_argument("--"+name,required=True)
    p.add_argument("--as-of",type=int,required=True)
    a=p.parse_args()
    report=evaluate(load(a.registry),a.registry_sha256,load(a.challenge),a.challenge_sha256,load(a.receipts),a.as_of)
    print(json.dumps(report,sort_keys=True),flush=True)

if __name__=="__main__":main()
