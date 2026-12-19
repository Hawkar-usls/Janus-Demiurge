"""Bounded real JANUS adapter cross-runner/version diagnostic. No promotion."""
import argparse,hashlib,json,os,platform,random,sys,math
from pathlib import Path
import torch
from torch import nn
from research.mcp_orchestrator.r22 import recovery_exam as e
from research.mcp_orchestrator.r21.recovery_policy import canonical,seal,sha,verify
PROFILES=("fp32","fp64")
STEPS=24
SAVED=9
FIELDS=("adapter","optimizer","python_rng","torch_rng","trace","probe_logits")
TOL={"fp32":(1e-6,1e-5),"fp64":(1e-10,1e-8)}
def digest_file(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(canonical(x)+b"\n")
def read(p):return json.loads(p.read_text())
def ident(profile):
    return {"run":int(os.environ["GITHUB_RUN_ID"]),"attempt":int(os.environ["GITHUB_RUN_ATTEMPT"]),"head":os.environ["WORKER_COMMIT"],"profile":profile,"parent":e.PARENT,"contract":sha({"steps":STEPS,"saved":SAVED,"sampler":2719,"torch_seed":2721,"batch":8,"profile":profile,"schema":1})}
def fingerprint(profile):
    fields={}
    for line in Path("/proc/cpuinfo").read_text().split("\n\n")[0].splitlines():
        if ":" in line:
            k,v=line.split(":",1)
            if k.strip() in ("vendor_id","model name","cpu family","model","stepping","flags"):fields[k.strip()]=v.strip()
    result={"cpu":fields,"machine":platform.machine(),"python":sys.version.split()[0],"torch":str(torch.__version__),"torch_build":torch.__config__.show(),"cpu_capability":torch.backends.cpu.get_cpu_capability(),"threads":torch.get_num_threads(),"interop_threads":torch.get_num_interop_threads(),"mkldnn":torch.backends.mkldnn.enabled,"deterministic":torch.are_deterministic_algorithms_enabled(),"profile":profile,"environment":{k:os.environ.get(k) for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","ATEN_CPU_CAPABILITY","MKL_CBWR","OPENBLAS_NUM_THREADS")},"mha_fastpath":torch.backends.mha.get_fastpath_enabled()}
    return seal(result)
def configure(profile):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.backends.mkldnn.enabled=False
    torch.set_float32_matmul_precision("highest")
    if profile=="fp64":
        torch.backends.mha.set_fastpath_enabled(False)
        torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
def prepare(profile):
    torch.manual_seed(2721)
    model,_=e.load_checkpoint(e.PROMOTED,e.PARENT)
    route=e.LanguageRoute(model,"linear")
    route.adapter=nn.Sequential(route.adapter,nn.Dropout(0.15))
    if profile=="fp64":route.double()
    route.train()
    optimizer=torch.optim.AdamW(route.adapter.parameters(),lr=0.002,foreach=False,fused=False)
    return route,optimizer,random.Random(2719)
def state(route,opt,rng,trace,step,profile):
    return {"identity":ident(profile),"step":step,"adapter":route.adapter.state_dict(),"optimizer":opt.state_dict(),"python_rng":rng.getstate(),"torch_rng":torch.get_rng_state(),"trace":trace}
def tensor_tree(x):
    if isinstance(x,torch.Tensor):return x.detach().cpu().clone()
    if isinstance(x,dict):return {k:tensor_tree(v) for k,v in x.items()}
    if isinstance(x,list):return [tensor_tree(v) for v in x]
    if isinstance(x,tuple):return tuple(tensor_tree(v) for v in x)
    return x
def train(profile,out,saved=None):
    route,opt,rng=prepare(profile);base=e.model_digest(route.base)
    start=0;trace=[]
    if saved is not None:
        route.adapter.load_state_dict(saved["adapter"],strict=True);opt.load_state_dict(saved["optimizer"])
        rng.setstate(saved["python_rng"]);torch.set_rng_state(saved["torch_rng"])
        trace=list(saved["trace"]);start=saved["step"]
    rows=e.make_rows("train")
    for step in range(start+1,STEPS+1):
        ids=[rng.randrange(len(rows)) for _ in range(8)]
        x,y=e.make_batch(rows,ids,answer_only=True);opt.zero_grad(set_to_none=True)
        _,loss=route(x,y)
        if not torch.isfinite(loss):raise ValueError("NONFINITE_LOSS")
        loss.backward()
        gradients=sha(e.tree_digest({k:v.grad for k,v in route.adapter.named_parameters()}))
        opt.step()
        trace.append({"step":step,"batch_sha256":sha(ids),"loss_hex":float(loss.detach()).hex(),"adapter_sha256":sha(e.tree_digest(route.adapter.state_dict())),"optimizer_sha256":sha(e.tree_digest(opt.state_dict())),"gradient_sha256":gradients})
        if saved is None and step==SAVED:
            torch.save(state(route,opt,rng,trace,step,profile),out/"step09.pt")
    if e.model_digest(route.base)!=base or e.sha256_file(e.PROMOTED)!=e.PARENT:raise ValueError("FROZEN_PARENT_CHANGED")
    final=tensor_tree(state(route,opt,rng,trace,STEPS,profile))
    route.eval();probes,_=e.make_batch(e.make_rows("test"),list(range(8)),answer_only=True)
    with torch.no_grad():logits,_=route(probes)
    final["probe_logits"]=logits.detach().cpu()
    return final,base,STEPS-start
def exact(x,y):return sha(e.tree_digest(x))==sha(e.tree_digest(y))
def numerical(a,b,atol,rtol):
    stats={"tensors":0,"elements":0,"max_abs":0.0,"max_scaled":0.0,"within":True}
    def visit(x,y):
        if isinstance(x,torch.Tensor):
            if not isinstance(y,torch.Tensor) or x.shape!=y.shape or x.dtype!=y.dtype:raise ValueError("TENSOR_SCHEMA")
            if not torch.isfinite(x).all() or not torch.isfinite(y).all():raise ValueError("NONFINITE_STATE")
            d=(x.double()-y.double()).abs();scale=atol+rtol*x.double().abs()
            stats["tensors"]+=1;stats["elements"]+=x.numel()
            if x.numel():
                stats["max_abs"]=max(stats["max_abs"],float(d.max()));stats["max_scaled"]=max(stats["max_scaled"],float((d/scale).max()))
                stats["within"] &= bool((d<=scale).all())
        elif isinstance(x,dict):
            if not isinstance(y,dict) or x.keys()!=y.keys():raise ValueError("DICT_SCHEMA")
            for k in x:visit(x[k],y[k])
        elif isinstance(x,(tuple,list)):
            if not isinstance(y,type(x)) or len(x)!=len(y):raise ValueError("LIST_SCHEMA")
            for u,v in zip(x,y):visit(u,v)
        elif x!=y:stats["within"]=False
    visit(a,b);return stats
def load_bound(p,expected):
    if p.is_symlink() or not p.is_file() or p.stat().st_size>10000000 or digest_file(p)!=expected:raise ValueError("CHECKPOINT_INTEGRITY")
    return torch.load(p,map_location="cpu",weights_only=True)
def producer(profile,out):
    fp=fingerprint(profile);final,base,n=train(profile,out)
    torch.save(final,out/"baseline.pt")
    m=seal({"schema":"janus.mcp.r23a.producer","identity":ident(profile),"fingerprint":fp,"files":{n:digest_file(out/n) for n in ("step09.pt","baseline.pt")},"steps":n,"frozen_base":base,"production_authority":False})
    write(out/"manifest.json",m);print("MCP_R23A_PRODUCER="+canonical(m).decode(),flush=True)
def consumer(profile,source,out):
    m=read(source/"manifest.json")
    if not verify(m) or not verify(m["fingerprint"]) or m["identity"]!=ident(profile) or m["steps"]!=STEPS:raise ValueError("PRODUCER_IDENTITY")
    saved=load_bound(source/"step09.pt",m["files"]["step09.pt"]);base=load_bound(source/"baseline.pt",m["files"]["baseline.pt"])
    if saved["identity"]!=ident(profile) or base["identity"]!=ident(profile) or saved["step"]!=SAVED or base["step"]!=STEPS or saved["trace"]!=base["trace"][:SAVED]:raise ValueError("SAVED_PREFIX")
    fp=fingerprint(profile);prior=m["fingerprint"]
    # Pre-execution risk label is a rule, not a trained predictive model.
    risk="LOWER_RISK_UNPROVEN" if prior["sha256"]==fp["sha256"] else "RUNTIME_DIFFERENCE__EXACT_RISK"
    print("MCP_R23A_RISK="+risk,flush=True)
    result,frozen,n=train(profile,out,saved);torch.save(result,out/"resumed.pt")
    if frozen!=m["frozen_base"] or n!=STEPS-SAVED:raise ValueError("BASE_OR_STEP_MISMATCH")
    pairs={k:[sha(e.tree_digest(base[k])),sha(e.tree_digest(result[k]))] for k in FIELDS}
    steps=[]
    atol,rtol=TOL[profile]
    for a,b in zip(base["trace"],result["trace"],strict=True):
        la,lb=float.fromhex(a["loss_hex"]),float.fromhex(b["loss_hex"])
        steps.append({"step":a["step"],"batch_equal":a["batch_sha256"]==b["batch_sha256"],"loss_exact":a["loss_hex"]==b["loss_hex"],"loss_abs":abs(la-lb),"loss_within":abs(la-lb)<=atol+rtol*abs(la),"gradient_equal":a["gradient_sha256"]==b["gradient_sha256"],"adapter_equal":a["adapter_sha256"]==b["adapter_sha256"],"optimizer_equal":a["optimizer_sha256"]==b["optimizer_sha256"]})
    measures={k:numerical(base[k],result[k],atol,rtol) for k in ("adapter","optimizer","probe_logits")}
    exact_pass=all(x==y for x,y in pairs.values()) and all(all(s[k] for k in ("batch_equal","loss_exact","gradient_equal","adapter_equal","optimizer_equal")) for s in steps)
    portable_pass=all(v["within"] for v in measures.values()) and all(s["batch_equal"] and s["loss_within"] for s in steps) and pairs["python_rng"][0]==pairs["python_rng"][1] and pairs["torch_rng"][0]==pairs["torch_rng"][1]
    report=seal({"schema":"janus.mcp.r23a.diagnostic","identity":ident(profile),"source_manifest":m["sha256"],"producer_fingerprint":prior,"consumer_fingerprint":fp,"pre_execution_risk":risk,"exact_pass":exact_pass,"portable_diagnostic_pass":portable_pass,"exact_pairs":sum(x==y for x,y in pairs.values()),"digests":pairs,"per_step":steps,"numerical":measures,"atol":atol,"rtol":rtol,"resumed_steps":n,"repeat_saved_steps":0,"frozen_base_unchanged":True,"resumed_sha256":digest_file(out/"resumed.pt"),"production_authority":False,"gs_credit":0})
    write(out/"report.json",report);print("MCP_R23A_REPORT="+canonical(report).decode(),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("produce","consume"));p.add_argument("--profile",choices=PROFILES,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--source",type=Path);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);configure(a.profile)
    if a.mode=="produce":producer(a.profile,a.out)
    else:consumer(a.profile,a.source,a.out)
if __name__=="__main__":main()
