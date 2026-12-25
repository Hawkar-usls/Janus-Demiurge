"""R2.3b bounded, non-executable portable tensor state format.
Canonical JSON typed tree and little-endian tensor bytes. No pickle on portable import.
Only the historical trusted, hash-pinned importer uses torch.load(weights_only=True).
"""
import hashlib,json,math,sys
from pathlib import Path
import torch
from research.mcp_orchestrator.r21.recovery_policy import canonical,seal,verify,sha
DTYPES={"float32":torch.float32,"float64":torch.float64,"int64":torch.int64,"int32":torch.int32,"uint8":torch.uint8,"bool":torch.bool}
LIMIT=10_000_000
NODE_LIMIT=20000
PARENT="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
def digest(b):return hashlib.sha256(b).hexdigest()
def read(p):
    if not p.is_file() or p.is_symlink() or p.stat().st_size>LIMIT:raise ValueError("FILE_BOUND")
    return p.read_bytes()
def save(p,b):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        if read(p)!=b:raise ValueError("IMMUTABLE_CONFLICT")
    else:
        with p.open("xb") as f:f.write(b)
def pack(obj):
    if sys.byteorder!="little":raise ValueError("ENDIAN_UNSUPPORTED")
    raw=bytearray();nodes=0
    def encode(x,depth=0):
        nonlocal nodes
        nodes+=1
        if nodes>NODE_LIMIT or depth>32:raise ValueError("TREE_BOUND")
        if isinstance(x,torch.Tensor):
            if x.layout!=torch.strided or x.device.type!="cpu":raise ValueError("TENSOR_LAYOUT")
            name=str(x.dtype).removeprefix("torch.")
            if name not in DTYPES or x.ndim>8 or x.numel()>LIMIT:raise ValueError("TENSOR_TYPE")
            if x.is_floating_point() and not torch.isfinite(x).all():raise ValueError("NONFINITE")
            y=x.detach().contiguous().reshape(-1).view(torch.uint8)
            b=bytes(y.tolist())
            if len(raw)+len(b)>LIMIT:raise ValueError("BYTE_BOUND")
            item={"t":"tensor","dtype":name,"shape":list(x.shape),"offset":len(raw),"length":len(b),"sha256":digest(b)}
            raw.extend(b);return item
        if type(x) is dict or isinstance(x,dict):
            if any(type(k) not in (str,int) for k in x):raise ValueError("KEY_TYPE")
            return {"t":"dict","v":[[encode(k,depth+1),encode(v,depth+1)] for k,v in x.items()]}
        if type(x) in (tuple,list):return {"t":"tuple" if type(x) is tuple else "list","v":[encode(v,depth+1) for v in x]}
        if x is None or type(x) in (bool,int,str):
            if isinstance(x,str) and len(x)>16384:raise ValueError("STRING_BOUND")
            if type(x) is int and abs(x)>2**64:raise ValueError("INT_BOUND")
            return {"t":"scalar","v":x}
        if type(x) is float and math.isfinite(x):return {"t":"float","hex":x.hex()}
        raise ValueError("UNSUPPORTED_OBJECT")
    tree=encode(obj)
    return tree,bytes(raw)
def unpack(tree,raw):
    if sys.byteorder!="little" or len(raw)>LIMIT:raise ValueError("BYTE_BOUND")
    cursor=0;nodes=0
    def decode(x,depth=0):
        nonlocal cursor,nodes
        nodes+=1
        if nodes>NODE_LIMIT or depth>32 or type(x) is not dict:raise ValueError("TREE_BOUND")
        t=x.get("t")
        if t=="tensor":
            if set(x)!={"t","dtype","shape","offset","length","sha256"}:raise ValueError("TENSOR_SCHEMA")
            dtype=DTYPES.get(x["dtype"]);shape=x["shape"]
            if dtype is None or type(shape) is not list or len(shape)>8 or any(type(n) is not int or not 0<=n<=LIMIT for n in shape):raise ValueError("SHAPE")
            count=math.prod(shape)
            n=count*torch.empty((),dtype=dtype).element_size()
            if type(x["offset"]) is not int or type(x["length"]) is not int or x["offset"]!=cursor or n!=x["length"] or n>LIMIT or cursor+n>len(raw):raise ValueError("OFFSET")
            b=raw[cursor:cursor+n];cursor+=n
            if digest(b)!=x["sha256"]:raise ValueError("TENSOR_HASH")
            y=torch.frombuffer(bytearray(b),dtype=dtype).clone().reshape(shape) if n else torch.empty(shape,dtype=dtype)
            if y.is_floating_point() and not torch.isfinite(y).all():raise ValueError("NONFINITE")
            return y
        if t=="scalar" and set(x)=={"t","v"}:
            v=x["v"]
            if v is not None and type(v) not in (str,bool,int):raise ValueError("SCALAR")
            if type(v) is str and len(v)>16384 or type(v) is int and abs(v)>2**64:raise ValueError("SCALAR_BOUND")
            return v
        if t=="float" and set(x)=={"t","hex"}:
            v=float.fromhex(x["hex"])
            if not math.isfinite(v):raise ValueError("FLOAT")
            return v
        if t in ("list","tuple","dict") and set(x)=={"t","v"} and type(x["v"]) is list:
            if t=="dict":
                result={}
                for pair in x["v"]:
                    if type(pair) is not list or len(pair)!=2:raise ValueError("PAIR")
                    k=decode(pair[0],depth+1)
                    if type(k) not in (str,int) or k in result:raise ValueError("DUPLICATE_KEY")
                    result[k]=decode(pair[1],depth+1)
                return result
            values=[decode(v,depth+1) for v in x["v"]]
            return tuple(values) if t=="tuple" else values
        raise ValueError("NODE_SCHEMA")
    obj=decode(tree)
    if cursor!=len(raw):raise ValueError("TRAILING_BYTES")
    return obj
def validate_state(state):
    required={"identity","step","adapter","optimizer","python_rng","torch_rng","trace"}
    if type(state) is not dict or set(state) not in (required,required|{"probe_logits"}):raise ValueError("STATE_SCHEMA")
    i=state["identity"]
    if i.get("parent")!=PARENT or i.get("profile") not in ("fp32","fp64") or state["step"] not in (9,24):raise ValueError("LINEAGE")
    if [r["step"] for r in state["trace"]]!=list(range(1,state["step"]+1)):raise ValueError("TRACE")
    if set(state["adapter"])!={"0.weight","0.bias"} or set(state["optimizer"])!={"state","param_groups"}:raise ValueError("ADAPTER_OPTIMIZER_SCHEMA")
    dtype=torch.float32 if i["profile"]=="fp32" else torch.float64
    if state["adapter"]["0.weight"].shape!=(258,128) or state["adapter"]["0.bias"].shape!=(258,) or any(v.dtype!=dtype for v in state["adapter"].values()):raise ValueError("ADAPTER_SHAPE")
    if type(state["python_rng"]) is not tuple or state["torch_rng"].dtype!=torch.uint8:raise ValueError("RNG_SCHEMA")
    groups=state["optimizer"]["param_groups"];opt=state["optimizer"]["state"]
    if len(groups)!=1 or groups[0]["params"]!=[0,1] or set(opt)!={0,1}:raise ValueError("OPTIMIZER_BINDING")
    for key,name in [(0,"0.weight"),(1,"0.bias")]:
        r=opt[key]
        if set(r)!={"step","exp_avg","exp_avg_sq"} or r["step"].numel()!=1 or r["step"].item()!=state["step"]:raise ValueError("OPTIMIZER_STEP")
        if any(r[k].shape!=state["adapter"][name].shape or r[k].dtype!=dtype for k in ("exp_avg","exp_avg_sq")):raise ValueError("OPTIMIZER_TENSOR")
    return state
def export(state,out,version,source,migration=None):
    validate_state(state);tree,raw=pack(state)
    common={"schema":"janus.intelligence.genome","version":version,"endian":"little","source":source,"base_sha256":PARENT,"step":state["step"],"profile":state["identity"]["profile"],"tree":tree,"payload_sha256":digest(raw),"payload_bytes":len(raw),"production_authority":False}
    if version==2:
        if not migration:raise ValueError("MIGRATION_REQUIRED")
        common["migration"]=migration
        common["state_contract"]={"adapter":"linear_128_258","optimizer":"AdamW","rng":["python","torch"],"trace":"stepwise","execution_authority":False}
    elif version!=1:raise ValueError("VERSION")
    manifest=seal(common)
    save(out/"tensors.bin",raw);save(out/"genome.json",canonical(manifest)+b"\n")
    return manifest
def import_state(root,expected_seal=None):
    m=json.loads(read(root/"genome.json"));raw=read(root/"tensors.bin")
    if not verify(m) or expected_seal is not None and m["sha256"]!=expected_seal or m.get("schema")!="janus.intelligence.genome" or m.get("version") not in (1,2) or m.get("endian")!="little" or m.get("base_sha256")!=PARENT or m.get("production_authority") is not False or digest(raw)!=m["payload_sha256"] or len(raw)!=m["payload_bytes"]:raise ValueError("GENOME_INTEGRITY")
    if m["version"]==2 and (not isinstance(m.get("migration"),dict) or m.get("state_contract",{}).get("execution_authority") is not False):raise ValueError("V2_CONTRACT")
    state=validate_state(unpack(m["tree"],raw))
    if m["profile"]!=state["identity"]["profile"] or m["step"]!=state["step"]:raise ValueError("METADATA_BINDING")
    return state,m
def migrate_v1_v2(src,dst,expected_seal):
    state,m=import_state(src,expected_seal)
    if m["version"]!=1:raise ValueError("MIGRATION_PATH")
    return export(state,dst,2,m["source"],{"from_version":1,"from_manifest_sha256":m["sha256"],"policy":"LOSSLESS_METADATA_ONLY","rollback_manifest_sha256":m["sha256"]})
