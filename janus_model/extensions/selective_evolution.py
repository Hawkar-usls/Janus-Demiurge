"""Scoped native admission: bounded data, request-local routing, no answer rules."""
from __future__ import annotations
import argparse,json,math,os,re,random
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from janus_model.extensions import evolution_admission as a
from janus_model.cli import _pack_prompt
from janus_model.checkpoint_admission import PROMOTED,sha256_file
from janus_model.train_registry import load_checkpoint,batch_from,tokens
from janus_model.eval_contract import DEFAULT_ANCHOR,contract_identity
from janus_model.model import ByteTokenizer as T
POLICY="SCOPED_CONDITIONAL_ROUTER_V1"
THRESHOLD=.70
# Restrict to a whole, explicit conditional instruction, never evaluate the
# relation or supply the answer. A learned router still decides within scope.
PATTERNS=(r"If [0-9]{1,3}>[0-9]{1,3}, answer [a-z]; otherwise [a-z]\.",
          r"When [0-9]{1,3}>[0-9]{1,3}, reply [a-z]; else [a-z]\.",
          r"Условие [0-9]{1,3}>[0-9]{1,3}\. Ответь [a-z] если верно, иначе [a-z]\.",
          r"Если [0-9]{1,3}>[0-9]{1,3}, напиши [a-z], иначе [a-z]\.")
def scope(prompt,packed):
    if not isinstance(prompt,str) or len(prompt.encode())>100:return False
    if not any(re.fullmatch(p,prompt) for p in PATTERNS):return False
    return prompt in packed # reject truncated instructions
def feature(prompt):
    # Byte occurrence and adjacent byte hashed counts. No semantic calculation.
    raw=prompt.encode();v=torch.zeros(512,dtype=torch.float64)
    for b in raw:v[b]+=1
    for x,y in zip(raw,raw[1:]):v[256+((x*257+y)%256)]+=1
    return v/(v.norm()+1e-12)
def probability(router,prompt):
    w=torch.tensor(router["weight"],dtype=torch.float64);b=float(router["bias"])
    return float(torch.sigmoid(w@feature(prompt)+b))
def choose(router,prompt,packed):
    return scope(prompt,packed) and probability(router,prompt)>=THRESHOLD
def valid_router(router):
    if not isinstance(router,dict) or set(router)!={"weight","bias","threshold"} or router["threshold"]!=THRESHOLD or len(router["weight"])!=512:raise ValueError("ROUTER_SCHEMA")
    if any(type(v) not in (float,int) or not math.isfinite(v) or abs(v)>100 for v in [*router["weight"],router["bias"]]):raise ValueError("ROUTER_RANGE")
def data(split):
    seed,lo={"cal":(1321,140),"test":(1322,240)}[split]
    rng=random.Random(seed);rows=[]
    for i in range(32):
        x=lo+i;y=x+1 if i%2 else x-1
        ru=(i//2)%2==1;variant=(i//4)%2
        # Match the prior acquired task domain, vary number ranges and instruction.
        u,v=("y","z") if i%8<4 else ("a","b")
        if ru:q=f"Условие {x}>{y}. Ответь {u} если верно, иначе {v}." if not variant else f"Если {x}>{y}, напиши {u}, иначе {v}."
        else:q=f"If {x}>{y}, answer {u}; otherwise {v}." if not variant else f"When {x}>{y}, reply {u}; else {v}."
        rows.append({"prompt":q,"expected":u if x>y else v,"scope":True,"context":None if i%4<2 else "M17|VERIFY|V1"})
    for i in range(32):
        x=lo+i
        q=(f"Explain the number {x} in a sentence." if i%4==0 else f"Copy {x} into JSON." if i%4==1 else f"Объясни число {x}." if i%4==2 else f"If {x}>0, explain why.")
        rows.append({"prompt":q,"expected":None,"scope":False,"context":None if i%2==0 else "M17|VERIFY|V1"})
    return rows
def packed(r):return _pack_prompt(r["prompt"],r["context"],128) if r["context"] else r["prompt"]
@torch.no_grad()
def gen(model,r):
    ids=T.encode(packed(r),bos=True)
    torch.manual_seed(20260901) # exact CLI seed and sampling defaults
    out=model.generate(torch.tensor([ids]),max_new_tokens=120,temperature=.75,top_k=40)[0].tolist()[len(ids):]
    raw=T.decode(out)
    return {"raw":raw,"correct":r["expected"] is not None and raw.strip().casefold().rstrip(".")==r["expected"]}
def pair(model,bundle,rows):
    before=[gen(model,r) for r in rows]
    after=[]
    for r,b in zip(rows,before):
        if scope(r["prompt"],packed(r)):
            h=a.attach(model,bundle,a.BASE)
            try:after.append(gen(model,r))
            finally:h.remove()
        else:after.append(b)
    return before,after
def train(rows,before,after):
    y=torch.tensor([float(r["scope"] and z["correct"] and not b["correct"]) for r,b,z in zip(rows,before,after)],dtype=torch.float64)
    pos=int(y.sum())
    if pos<4 or len(y)-pos<4:return None,{"positives":pos,"negatives":len(y)-pos,"steps":0}
    x=torch.stack([feature(r["prompt"]) for r in rows])
    torch.manual_seed(1323);net=nn.Linear(512,1).double();opt=torch.optim.AdamW(net.parameters(),lr=.03,foreach=False,fused=False)
    weight=torch.where(y>0,torch.full_like(y,(len(y)-pos)/pos),torch.ones_like(y))
    for _ in range(240):
        opt.zero_grad(set_to_none=True);loss=F.binary_cross_entropy_with_logits(net(x).flatten(),y,weight=weight);loss.backward();opt.step()
    r={"weight":net.weight.detach().flatten().tolist(),"bias":float(net.bias.detach()),"threshold":THRESHOLD}
    valid_router(r);return r,{"positives":pos,"negatives":len(y)-pos,"steps":240}
def verify_gate(m):
    # No relaxation of the global model gate: scoped improvement requires exact
    # ordinary-route nonregression, actual novel benefit, no lost correct item.
    return (m["target"]["n"]==32 and m["target"]["won"]>=4 and m["target"]["lost"]==0 and m["target"]["activated"]>=4
        and m["outside"]["n"]==32 and m["outside"]["activated"]==0 and m["outside"]["same"]==32
        and all(m[k]["n"]==24 and m[k]["exact"]==24 and m[k]["activated"]==0 and m[k]["before"]==m[k]["after"] for k in ("adaptive","anchor"))
        and m["calibration"]["positives"]>=4 and m["calibration"]["negatives"]>=4 and m["calibration"]["steps"]==240)
def validate(b,r,base):
    a.decode(b,base)
    if not a.verify(r) or r.get("schema")!="janus.evolution.selective.receipt.v1" or r.get("policy")!=POLICY or r.get("base_sha256")!=base or r.get("bundle_sha256")!=b["sha256"] or r.get("status")!="ADMITTED_SCOPED" or r.get("contract_sha256")!=contract_identity()["contract_sha256"] or not verify_gate(r["metrics"]):raise ValueError("SELECTIVE_GATE_HOLD")
    valid_router(r["router"]);return r["router"]
def activate(root,b,r,base,expected):
    root=Path(root);old=a.obj(root/"active.json") if (root/"active.json").exists() else None
    if old and not a.verify(old):raise ValueError("POINTER")
    if (old["sha256"] if old else None)!=expected:raise ValueError("STALE_ACTIVE")
    validate(b,r,base);ident=r["sha256"];dest=root/"versions"/ident
    if old and old["receipt"]==ident:return old
    for path,value in ((dest/"bundle.json",b),(dest/"receipt.json",r)):
        if path.exists():
            if a.obj(path)!=value:raise ValueError("IMMUTABLE_CONFLICT")
        else:a.atomic(path,value)
    pointer=a.seal({"schema":"janus.evolution.selective.active.v1","base_sha256":base,"receipt":ident,"previous":old["sha256"] if old else None})
    a.atomic(root/"history"/(pointer["sha256"]+".json"),pointer);a.atomic(root/"active.json",pointer);return pointer
def load_active(root,base):
    root=Path(root);p=a.obj(root/"active.json")
    if not a.verify(p) or p.get("schema")!="janus.evolution.selective.active.v1" or p["base_sha256"]!=base or not re.fullmatch("[0-9a-f]{64}",p["receipt"]):raise ValueError("SELECTIVE_POINTER")
    b=a.obj(root/"versions"/p["receipt"]/"bundle.json");r=a.obj(root/"versions"/p["receipt"]/"receipt.json")
    if r["sha256"]!=p["receipt"]:raise ValueError("SELECTIVE_BINDING")
    return b,validate(b,r,base),p
def rollback(root,expected):
    p=a.obj(root/"active.json")
    if not a.verify(p) or p["sha256"]!=expected:raise ValueError("STALE_ACTIVE")
    # Fail closed to intact base, retain all versions and prior pointers.
    a.atomic(root/"revocations"/(expected+".json"),a.seal({"pointer":expected,"fallback":"BASE_ONLY"}))
    (root/"active.json").unlink()
def apply(model,root,base,prompt,packed_prompt):
    b,r,p=load_active(root,base)
    active=choose(r,prompt,packed_prompt)
    if active:a.attach(model,b,base)
    return {"active":active,"receipt":p["receipt"],"scope":scope(prompt,packed_prompt),"probability":probability(r,prompt) if scope(prompt,packed_prompt) else None}
@torch.no_grad()
def ordinary(model,b,router,stream,config):
    rng=torch.Generator().manual_seed(config["seed"]);same=active=0;before=[];after=[]
    for _ in range(config["batches"]):
        x,y=batch_from(stream,config["batch_size"],model.config.context_length,rng)
        z,l=model(x,y);before.append(float(l))
        decisions=[choose(router,T.decode(row.tolist()),T.decode(row.tolist())) if router else False for row in x]
        # Ordinary corpus must never activate; evaluate actual routed logits per row.
        out=z.clone()
        for i,use in enumerate(decisions):
            if use:
                active+=1;h=a.attach(model,b,a.BASE)
                try:out[i:i+1]=model(x[i:i+1])[0]
                finally:h.remove()
        same+=int(torch.equal(z,out));after.append(float(F.cross_entropy(out.reshape(-1,out.shape[-1]),y.reshape(-1))))
    return {"n":len(before),"exact":same,"activated":active,"before":sum(before)/len(before),"after":sum(after)/len(after)}
def audit(source,holdout,out):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.backends.mkldnn.enabled=False
    out.mkdir(parents=True,exist_ok=True);base=sha256_file(PROMOTED)
    if base!=a.BASE:
        a.atomic(out/"hold.json",{"status":"HOLD_REBASE_REQUIRED","base_sha256":base});return
    b=a.extract(source);model,_=load_checkpoint(PROMOTED,expected_sha256=base);model.eval()
    cal=data("cal");test=data("test");assert not {r["prompt"] for r in cal}&{r["prompt"] for r in test}
    cb,ca=pair(model,b,cal);router,training=train(cal,cb,ca)
    tb,ta=pair(model,b,test);chosen=[];decisions=[]
    for r,old,new in zip(test,tb,ta):
        use=bool(router and choose(router,r["prompt"],packed(r)));decisions.append(use)
        # Execute selected route, not just offline select of precomputed text.
        h=a.attach(model,b,base) if use else None
        try:actual=gen(model,r)
        finally:
            if h:h.remove()
        assert actual==(new if use else old);chosen.append(actual)
    target={"n":32,"before":sum(x["correct"] for x in tb[:32]),"after":sum(x["correct"] for x in chosen[:32]),"lost":sum(x["correct"] and not y["correct"] for x,y in zip(tb[:32],chosen[:32])),"won":sum(not x["correct"] and y["correct"] for x,y in zip(tb[:32],chosen[:32])),"activated":sum(decisions[:32]),"global_candidate_correct":sum(x["correct"] for x in ta[:32])}
    outside={"n":32,"same":sum(x==y for x,y in zip(tb[32:],chosen[32:])),"activated":sum(decisions[32:])}
    ct=contract_identity();metrics={"calibration":training,"target":target,"outside":outside,"adaptive":ordinary(model,b,router,tokens(holdout),ct["adaptive"]),"anchor":ordinary(model,b,router,tokens(DEFAULT_ANCHOR),ct["anchor"])}
    status="ADMITTED_SCOPED" if router and verify_gate(metrics) else "HOLD_SELECTIVE_GATE"
    r=a.seal({"schema":"janus.evolution.selective.receipt.v1","policy":POLICY,"base_sha256":base,"bundle_sha256":b["sha256"],"source_manifest":a.SOURCE,"contract_sha256":ct["contract_sha256"],"holdout_sha256":sha256_file(holdout),"router":router,"metrics":metrics,"status":status,"run":os.environ.get("GITHUB_RUN_ID"),"head":os.environ.get("WORKER_COMMIT")})
    a.atomic(out/"bundle.json",b);a.atomic(out/"receipt.json",r);a.atomic(out/"probes.json",{"calibration":cal,"calibration_before":cb,"calibration_after":ca,"test":test,"base":tb,"candidate":ta,"routed":chosen,"decisions":decisions})
    print("EVOLUTION_SELECTIVE_AUDIT="+a.canon(r).decode(),flush=True)
    if status=="ADMITTED_SCOPED":
        # Real candidate transaction and runtime readback, then rollback.
        import tempfile,subprocess,sys
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);ptr=activate(root,b,r,base,None);load_active(root,base)
            idx=next(i for i,u in enumerate(decisions) if u and test[i]["context"] is None) if any(u and test[i]["context"] is None for i,u in enumerate(decisions)) else None
            if idx is not None:
                cmd=[sys.executable,"-m","janus_model.cli","run","--prompt",test[idx]["prompt"],"--max-new-tokens","120"]
                env={**os.environ,"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
                actual=subprocess.run(cmd+["--selective-evolution-state",tmp],check=True,capture_output=True,text=True,env=env)
                assert "JANUS_SELECTIVE_ROUTE=" in actual.stderr and '"active": true' in actual.stderr
                rollback(root,ptr["sha256"]);assert not (root/"active.json").exists()
                a.atomic(out/"transaction.json",{"activated":True,"actual_cli_route":True,"rollback":True,"stdout":actual.stdout,"stderr":actual.stderr})
            else:
                rollback(root,ptr["sha256"]);a.atomic(out/"transaction.json",{"activated":True,"actual_cli_route":False,"rollback":True})
def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest="cmd",required=True)
    q=s.add_parser("audit");q.add_argument("--source",type=Path,required=True);q.add_argument("--holdout",type=Path,required=True);q.add_argument("--out",type=Path,required=True)
    q=s.add_parser("publish");q.add_argument("--audit",type=Path,required=True);q.add_argument("--state",type=Path,required=True)
    args=p.parse_args()
    if args.cmd=="audit":audit(args.source,args.holdout,args.out)
    else:
        if not (args.audit/"receipt.json").exists():return
        r=a.obj(args.audit/"receipt.json");b=a.obj(args.audit/"bundle.json");base=sha256_file(PROMOTED)
        a.decode(b,base)
        if not a.verify(r) or r["bundle_sha256"]!=b["sha256"] or r["base_sha256"]!=base or r["policy"]!=POLICY:raise ValueError("AUDIT_BINDING")
        old=a.obj(args.state/"active.json") if (args.state/"active.json").exists() else None
        if r["status"]=="ADMITTED_SCOPED":
            transaction=a.obj(args.audit/"transaction.json")
            if not transaction["actual_cli_route"] or not transaction["rollback"]:raise ValueError("RUNTIME_GATE_HOLD")
            ptr=activate(args.state,b,r,base,old["sha256"] if old else None);print("EVOLUTION_SELECTIVE_ACTIVATED="+ptr["sha256"])
        elif old and r["status"]=="HOLD_SELECTIVE_GATE" and not verify_gate(r["metrics"]):
            if old["base_sha256"]==base:rollback(args.state,old["sha256"]);print("EVOLUTION_SELECTIVE_ROLLBACK=BASE_ONLY")
if __name__=="__main__":main()
