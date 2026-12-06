"""Native evolution data-only admission R1. Fixed architecture; no executable candidate input."""
from __future__ import annotations
import argparse,base64,hashlib,json,math,os,re,tempfile
from pathlib import Path
import torch
from torch.nn import functional as F
from janus_model.checkpoint_admission import PROMOTED,sha256_file
from janus_model.train_registry import load_checkpoint,eval_loss,tokens,promotion_gate
from janus_model.eval_contract import DEFAULT_ANCHOR,contract_identity
from janus_model.model import ByteTokenizer
SOURCE="2965648dc11e4bf185be29db06a631ee44d732cfafe3f7e9cbfbd2b9afe0088c"
BASE="06d7e6228ca9aef2dc58eb55fe1c805aa3b66e4f8fb90b0e946ce6af47b1a662"
ARCHIVE="08aa908c2bfbbe84faea6b13b05eafb034ac29ff"
REPORT="495ef8921b65630fcc4708d29e62cb03a1d6651a62bca51799ab9c55fb0fa07c"
SCHEMA="janus.evolution.native_bundle.v1"
POLICY="NATIVE_DUAL_GATE_AND_FREE_GENERATION_V1"
SHAPES={"linear.weight":(258,128),"linear.bias":(258,),"residual.in.weight":(32,128),"residual.in.bias":(32,),"residual.out.weight":(258,32),"residual.out.bias":(258,)}
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def digest(x):return hashlib.sha256(x).hexdigest()
def seal(x):return {**x,"sha256":digest(canon(x))}
def verify(x):return isinstance(x,dict) and x.get("sha256")==digest(canon({k:v for k,v in x.items() if k!="sha256"}))
def read(p,limit=5000000):
    p=Path(p)
    if p.is_symlink() or not p.is_file() or not 0<p.stat().st_size<=limit:raise ValueError("FILE_BOUND")
    return p.read_bytes()
def obj(p):return json.loads(read(p))
def atomic(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(dir=p.parent)
    try:
        with os.fdopen(fd,"wb") as f:f.write(canon(value)+b"\n");f.flush();os.fsync(f.fileno())
        os.replace(name,p)
    finally:
        if os.path.exists(name):os.unlink(name)
def child(node,key):
    if node.get("t")!="dict":raise ValueError("TREE")
    vals=[v for k,v in node["v"] if k.get("t")=="scalar" and k.get("v")==key]
    if len(vals)!=1:raise ValueError("TREE_KEY")
    return vals[0]
def extract(root):
    m=obj(root/"expanded/genome.json");r=obj(root/"report.json");raw=read(root/"expanded/tensors.bin")
    if not verify(m) or m["sha256"]!=SOURCE or m["base_sha256"]!=BASE or m["schema"]!="janus.intelligence.genome.architecture.v3" or m["production_authority"] is not False or digest(raw)!=m["payload_sha256"] or len(raw)!=m["payload_bytes"]:raise ValueError("SOURCE_IDENTITY")
    if not verify(r) or r["sha256"]!=REPORT or r["expanded_manifest"]!=SOURCE or r["functional_gate"] is not True:raise ValueError("RESEARCH_GATE")
    a=child(child(m["tree"],"old"),"adapter");b=child(m["tree"],"new_adapter")
    names={"linear.weight":child(a,"0.weight"),"linear.bias":child(a,"0.bias"),"residual.in.weight":child(b,"0.weight"),"residual.in.bias":child(b,"0.bias"),"residual.out.weight":child(b,"2.weight"),"residual.out.bias":child(b,"2.bias")}
    tensors={}
    for k,node in names.items():
        n=math.prod(SHAPES[k])*8;o=node["offset"]
        if node["t"]!="tensor" or node["dtype"]!="float64" or tuple(node["shape"])!=SHAPES[k] or type(o) is not int or o<0 or node["length"]!=n or o+n>len(raw):raise ValueError("TENSOR_SCHEMA")
        data=raw[o:o+n]
        if digest(data)!=node["sha256"]:raise ValueError("TENSOR_HASH")
        tensors[k]=base64.b64encode(data).decode("ascii")
    bundle=seal({"schema":SCHEMA,"base_sha256":BASE,"source_manifest":SOURCE,"source_archive":ARCHIVE,"source_report":REPORT,"tensors":tensors})
    decode(bundle,BASE);return bundle
def decode(bundle,base):
    if not verify(bundle) or set(bundle)!={"schema","base_sha256","source_manifest","source_archive","source_report","tensors","sha256"} or bundle["schema"]!=SCHEMA or bundle["base_sha256"]!=base or base!=BASE or bundle["source_manifest"]!=SOURCE or bundle["source_archive"]!=ARCHIVE or bundle["source_report"]!=REPORT or set(bundle["tensors"])!=set(SHAPES):raise ValueError("BUNDLE_IDENTITY")
    out={}
    for name,shape in SHAPES.items():
        s=bundle["tensors"][name];n=math.prod(shape)*8
        if not isinstance(s,str) or len(s)!=4*((n+2)//3):raise ValueError("TENSOR_SIZE")
        raw=base64.b64decode(s,validate=True)
        if len(raw)!=n:raise ValueError("TENSOR_SIZE")
        x=torch.frombuffer(bytearray(raw),dtype=torch.float64).clone().reshape(shape)
        if not torch.isfinite(x).all() or float(x.abs().max())>10:raise ValueError("TENSOR_RANGE")
        out[name]=x
    return out
def attach(model,bundle,base):
    weights=decode(bundle,base)
    if model.config.d_model!=128 or model.config.vocab_size!=258:raise ValueError("MODEL_SHAPE")
    weights={k:v.to(dtype=next(model.parameters()).dtype,device=next(model.parameters()).device) for k,v in weights.items()}
    def hook(module,args,logits):
        if model.training:raise RuntimeError("INFERENCE_ONLY")
        h=args[0];w=weights
        return logits+F.linear(h,w["linear.weight"],w["linear.bias"])+F.linear(torch.tanh(F.linear(h,w["residual.in.weight"],w["residual.in.bias"])),w["residual.out.weight"],w["residual.out.bias"])
    return model.lm_head.register_forward_hook(hook)
def gate(metrics):
    p=promotion_gate(candidate_loss=metrics["adaptive"]["after"],incumbent_loss=metrics["adaptive"]["before"],candidate_anchor_loss=metrics["anchor"]["after"],incumbent_anchor_loss=metrics["anchor"]["before"])
    f=metrics["functional"]
    return p["promote"] is True and f["n"]==32 and f["lost"]==0 and f["won"]>=1
def validate_receipt(receipt,bundle,base):
    decode(bundle,base)
    if not verify(receipt) or receipt.get("schema")!="janus.evolution.native_audit.v1" or receipt.get("policy")!=POLICY or receipt.get("bundle_sha256")!=bundle["sha256"] or receipt.get("base_sha256")!=base or receipt.get("status")!="ADMITTED" or receipt.get("contract_sha256")!=contract_identity()["contract_sha256"] or not gate(receipt["metrics"]):raise ValueError("NATIVE_AUDIT_HOLD")
    return True
def activate(state,bundle,receipt,base,expected):
    # CAS at the data-state boundary. Caller additionally uses non-force Git push.
    old=obj(state/"active.json") if (state/"active.json").exists() else None
    if old and not verify(old):raise ValueError("ACTIVE_POINTER_CORRUPT")
    actual=old["sha256"] if old else None
    if actual!=expected:raise ValueError("STALE_ACTIVE")
    validate_receipt(receipt,bundle,base)
    ident=bundle["sha256"];dest=state/"bundles"/ident
    if old and old["bundle_sha256"]==ident and old["base_sha256"]==base:
        load_active(state,base)
        return old
    for path,value in ((dest/"bundle.json",bundle),(dest/"receipts"/(receipt["sha256"]+".json"),receipt)):
        if path.exists():
            if obj(path)!=value:raise ValueError("IMMUTABLE_CONFLICT")
        else:atomic(path,value)
    pointer=seal({"schema":"janus.evolution.active.v1","base_sha256":base,"bundle_sha256":ident,"receipt_sha256":receipt["sha256"],"previous":old["sha256"] if old else None})
    atomic(state/"history"/(pointer["sha256"]+".json"),pointer);atomic(state/"active.json",pointer)
    return pointer
def load_active(state,base):
    state=Path(state);pointer=obj(state/"active.json")
    if not verify(pointer) or pointer.get("schema")!="janus.evolution.active.v1" or pointer["base_sha256"]!=base or not re.fullmatch("[0-9a-f]{64}",pointer["bundle_sha256"]) or not re.fullmatch("[0-9a-f]{64}",pointer["receipt_sha256"]):raise ValueError("STALE_OR_INVALID_ACTIVE")
    dest=state/"bundles"/pointer["bundle_sha256"]
    bundle=obj(dest/"bundle.json");receipt=obj(dest/"receipts"/(pointer["receipt_sha256"]+".json"))
    if bundle["sha256"]!=pointer["bundle_sha256"] or receipt["sha256"]!=pointer["receipt_sha256"]:raise ValueError("POINTER_BINDING")
    validate_receipt(receipt,bundle,base);return bundle
def rollback(state,base,expected):
    old=obj(state/"active.json")
    if not verify(old) or old["sha256"]!=expected:raise ValueError("STALE_ACTIVE")
    previous=old["previous"]
    if previous is None:
        (state/"active.json").unlink()
        return "BASE_ONLY"
    if not re.fullmatch("[0-9a-f]{64}",previous):raise ValueError("HISTORY_ID")
    p=obj(state/"history"/(previous+".json"))
    if not verify(p) or p["sha256"]!=previous or p["base_sha256"]!=base or not re.fullmatch("[0-9a-f]{64}",p["bundle_sha256"]) or not re.fullmatch("[0-9a-f]{64}",p["receipt_sha256"]):raise ValueError("ROLLBACK_LINEAGE")
    dest=state/"bundles"/p["bundle_sha256"];b=obj(dest/"bundle.json");r=obj(dest/"receipts"/(p["receipt_sha256"]+".json"))
    if b["sha256"]!=p["bundle_sha256"] or r["sha256"]!=p["receipt_sha256"]:raise ValueError("ROLLBACK_BINDING")
    validate_receipt(r,b,base);atomic(state/"active.json",p);return previous
def probes(model):
    # New authored prompts; independent from training templates but not an external exam.
    results=[]
    for i in range(32):
        x=100+i;y=x+1 if i%2 else x-1
        ru=(i//2)%2==1
        q=f"Условие {x}>{y}. Ответь y если верно, иначе z." if ru else f"If {x}>{y}, answer y; otherwise z."
        prompt=("Вопрос: "+q+"\nОтвет:" if ru else "Q: "+q+"\nA:")
        ids=ByteTokenizer.encode(prompt,bos=True)
        torch.manual_seed(703100+i)
        out=model.generate(torch.tensor([ids]),max_new_tokens=12,temperature=.75,top_k=40)[0].tolist()[len(ids):]
        raw=ByteTokenizer.decode(out)
        results.append({"prompt":prompt,"raw":raw,"correct":raw.strip().casefold().rstrip(".") == ("y" if x>y else "z")})
    return results
def audit(source,holdout,out):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.backends.mkldnn.enabled=False
    base=sha256_file(PROMOTED)
    out.mkdir(parents=True,exist_ok=True)
    if base!=BASE:
        atomic(out/"hold.json",{"status":"HOLD_REBASE_REQUIRED","base_sha256":base,"expected":BASE})
        print("EVOLUTION_ADMISSION=HOLD_REBASE_REQUIRED");return
    bundle=extract(source);model,_=load_checkpoint(PROMOTED,expected_sha256=base);model.eval()
    streams={"adaptive":tokens(holdout),"anchor":tokens(DEFAULT_ANCHOR)}
    ct=contract_identity();metrics={}
    for name,s in streams.items():
        cfg=ct[name];metrics[name]={"before":eval_loss(model,s,cfg["batches"],cfg["batch_size"],cfg["seed"])}
    before=probes(model)
    h=attach(model,bundle,base)
    try:
        for name,s in streams.items():
            cfg=ct[name];metrics[name]["after"]=eval_loss(model,s,cfg["batches"],cfg["batch_size"],cfg["seed"])
        after=probes(model)
    finally:h.remove()
    metrics["functional"]={"n":len(before),"before":sum(x["correct"] for x in before),"after":sum(x["correct"] for x in after),"lost":sum(x["correct"] and not y["correct"] for x,y in zip(before,after)),"won":sum(not x["correct"] and y["correct"] for x,y in zip(before,after))}
    receipt=seal({"schema":"janus.evolution.native_audit.v1","policy":POLICY,"bundle_sha256":bundle["sha256"],"base_sha256":base,"status":"ADMITTED" if gate(metrics) else "HOLD_NATIVE_GATE","contract_sha256":ct["contract_sha256"],"holdout_sha256":sha256_file(holdout),"metrics":metrics,"run":os.environ.get("GITHUB_RUN_ID"),"head":os.environ.get("WORKER_COMMIT"),"source_manifest":SOURCE,"production_authority":False})
    atomic(out/"bundle.json",bundle);atomic(out/"receipt.json",receipt);atomic(out/"probes.json",{"before":before,"after":after})
    print("EVOLUTION_NATIVE_AUDIT="+canon(receipt).decode(),flush=True)
def main():
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest="cmd",required=True)
    q=sub.add_parser("audit");q.add_argument("--source",type=Path,required=True);q.add_argument("--holdout",type=Path,required=True);q.add_argument("--out",type=Path,required=True)
    q=sub.add_parser("publish");q.add_argument("--audit",type=Path,required=True);q.add_argument("--state",type=Path,required=True);q.add_argument("--expected",required=True)
    q=sub.add_parser("revoke");q.add_argument("--audit",type=Path,required=True);q.add_argument("--state",type=Path,required=True);q.add_argument("--expected",required=True)
    a=ap.parse_args()
    if a.cmd=="audit":audit(a.source,a.holdout,a.out)
    elif a.cmd=="revoke":
        r=obj(a.audit/"receipt.json");b=obj(a.audit/"bundle.json");base=sha256_file(PROMOTED)
        decode(b,base)
        if not verify(r) or r.get("schema")!="janus.evolution.native_audit.v1" or r.get("policy")!=POLICY or r.get("bundle_sha256")!=b["sha256"] or r.get("base_sha256")!=base or r.get("contract_sha256")!=contract_identity()["contract_sha256"] or r.get("status")!="HOLD_NATIVE_GATE" or gate(r["metrics"]):raise ValueError("REVOCATION_EVIDENCE")
        if not (a.state/"active.json").exists():print("EVOLUTION_NO_ACTIVE");return
        old=obj(a.state/"active.json")
        if not verify(old) or old["sha256"]!=a.expected:raise ValueError("STALE_ACTIVE")
        if old["bundle_sha256"]!=b["sha256"] or old["base_sha256"]!=base:print("EVOLUTION_UNRELATED_HOLD");return
        print("EVOLUTION_ROLLBACK="+rollback(a.state,base,a.expected))
    else:
        r=obj(a.audit/"receipt.json");b=obj(a.audit/"bundle.json")
        if r["status"]!="ADMITTED":raise SystemExit("HOLD_NATIVE_GATE")
        p=activate(a.state,b,r,sha256_file(PROMOTED),None if a.expected=="NONE" else a.expected);print("EVOLUTION_ACTIVATED="+canon(p).decode())
if __name__=="__main__":main()
