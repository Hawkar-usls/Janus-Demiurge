"""R2.3 verified branch restoration and gradient projection; research only."""
import hashlib,json,os,base64,itertools,io
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from tools.cinema_r19 import fixtures
from tools.algorithmic_r21_academy import oracle
from tools.cinema_r16_train import encode,weights
from janus_model.checkpoint_admission import PROMOTED,preflight
from janus_model.train_registry import load_checkpoint
from tools.algorithmic_r21_queue import request
from tools.algorithmic_r22_vault import save
from tools.key_cat_log_daily import sha,write_once,REPO
def metric(p,y):
    return {"correct":int((p.argmax(-1)==y).sum()),"n":len(y),"brier":float(((p-F.one_hot(y,2))**2).sum(-1).mean())}
def project(g,r):
    dot=sum((a*b).sum() for a,b in zip(g,r));norm=sum((b*b).sum() for b in r)
    c=bool(dot<0 and norm>0)
    return ([a-dot/norm*b for a,b in zip(g,r)] if c else g),c
def main():
    if os.environ.get("GITHUB_REPOSITORY")!=REPO or os.environ.get("GITHUB_REF")!="refs/heads/main" or os.environ.get("GITHUB_RUN_ATTEMPT")!="1":raise ValueError("scope")
    torch.set_num_threads(2);torch.manual_seed(2303);token=os.environ["KEY_HISTORY_WRITE_TOKEN"]
    cfg=json.loads(Path("protocol/ALGORITHMIC_EVOLUTION_R23.json").read_text())
    ck=preflight(PROMOTED);m,_=load_checkpoint(PROMOTED);m.eval();m.requires_grad_(False);before=weights(m)
    seen=set();replay=fixtures(1909,320,seen);oldcal=fixtures(1910,80,seen);oldtest=fixtures(1911,120,seen)
    for seed,n in [(2101,320),(2102,100),(2103,160),(2201,320),(2202,120),(2203,200)]:fixtures(seed,n,seen)
    tr=fixtures(2301,320,seen);cal=fixtures(2302,160,seen);test=fixtures(2303,240,seen);fresh=fixtures(2304,160,seen)
    rows=replay+oldcal+oldtest+tr+cal+test+fresh
    assert all(oracle(r)==y for _,y,r in rows)
    def feat(rows):return torch.stack([encode(m,s) for s,y,r in rows]),torch.tensor([y for s,y,r in rows])
    x,y=feat(tr);xr,yr=feat(replay);xc,yc=feat(cal);xo,yo=feat(oldcal)
    def head():return nn.Sequential(nn.Linear(x.shape[1],64),nn.GELU(),nn.Linear(64,2))
    models={};restored=[]
    for name,pin in cfg["branches"].items():
        obj=json.loads(request("https://api.github.com/repos/"+REPO+"/contents/key-history/genome-vault/"+pin+".pt?ref="+cfg["vault_ref"],token))
        raw=base64.b64decode(obj["content"]);assert hashlib.sha256(raw).hexdigest()==pin
        d=torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True);assert d["checkpoint"]==ck
        a=head();a.load_state_dict(d["state_dict"]);models[name]=a;restored.append({"name":name,"sha256":pin})
    parent=models["PARENT"]
    def grads(a,i,j):
        p=list(a.parameters())
        return torch.autograd.grad(F.cross_entropy(a(x[i]),y[i]),p),torch.autograd.grad(F.cross_entropy(a(xr[j]),yr[j]),p)
    conflicts=0
    for _ in range(24):
        g,r=grads(parent,torch.randperm(len(y))[:32],torch.randperm(len(yr))[:32]);_,c=project(g,r);conflicts+=c
    pre={"conflicts":conflicts,"batches":24,"rate":conflicts/24,"scope":"pre-update gradient conflict heuristic, not calibrated probability","preferred_strategy":"PROJECTED" if conflicts>=6 else "REPLAY"}
    out=Path("runtime/r23");out.mkdir(parents=True,exist_ok=True);(out/"PRETRAIN_FORECAST.json").write_text(json.dumps(pre))
    training={};archives=[]
    for name in ("REPLAY","PROJECTED"):
        torch.manual_seed(2303);a=head();a.load_state_dict(parent.state_dict());opt=torch.optim.SGD(a.parameters(),lr=.005);nc=nv=0
        for _ in range(120):
            g,r=grads(a,torch.randperm(len(y))[:32],torch.randperm(len(yr))[:32]);p,c=project(g,r);nc+=c
            u=p if name=="PROJECTED" else g
            if name=="PROJECTED":nv+=int(sum((v*w).sum() for v,w in zip(u,r)) < -1e-6)
            opt.zero_grad()
            for param,v,w in zip(a.parameters(),u,r):param.grad=.5*v+.5*w
            opt.step()
        models[name]=a;training[name]={"steps":120,"conflicts":nc,"projection_violations":nv if name=="PROJECTED" else None}
        p=out/(name+".pt");torch.save({"state_dict":a.state_dict(),"checkpoint":ck,"parent_adapter":cfg["branches"]["PARENT"],"scope":"research only"},p);raw=p.read_bytes();archives.append({"name":name,**save(raw,hashlib.sha256(raw).hexdigest(),token)})
    @torch.no_grad()
    def probs(z):return {k:a(z).softmax(-1) for k,a in models.items()}
    def mix(p,route):return sum(p[k] for k in route)/len(route)
    keys=list(models);routes=[(k,) for k in keys]+list(itertools.combinations(keys,2))+[tuple(cfg["branches"]),tuple(keys)]
    pc,po=probs(xc),probs(xo)
    reports=[{"route":list(r),"new":metric(mix(pc,r),yc),"retention":metric(mix(po,r),yo),"head_calls":len(r)} for r in routes]
    base=reports[0];eligible=[r for r in reports if r["new"]["correct"]>base["new"]["correct"] and r["retention"]["correct"]>=base["retention"]["correct"]]
    chosen=max(eligible,key=lambda r:(r["new"]["correct"],r["retention"]["correct"],-r["head_calls"],-r["new"]["brier"])) if eligible else base
    (out/"SELECTION.json").write_text(json.dumps(chosen))
    xt,yt=feat(test);xf,yf=feat(fresh);xh,yh=feat(oldtest);pt,pf,ph=probs(xt),probs(xf),probs(xh)
    def check(r):return {"new":metric(mix(pt,r),yt),"fresh_retention":metric(mix(pf,r),yf),"historical_retention":metric(mix(ph,r),yh)}
    a,b=check(("PARENT",)),check(chosen["route"])
    preferred=chosen["route"] if b["new"]["correct"]>a["new"]["correct"] and all(b[k]["correct"]>=a[k]["correct"] for k in ("fresh_retention","historical_retention")) else ["PARENT"]
    assert weights(m)==before and preflight(PROMOTED)==ck
    d={"schema":"janus.algorithmic.r23.receipt.v1","run_id":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"],"restored":restored,"forecast":pre,"training":training,"routes":len(routes),"calibration":reports,"selected":chosen,"holdout":{"parent":a,"selected":b},"preferred":preferred,"archives":archives,"oracle_cases":len(rows),"core_unchanged":True,"exact_authority":True,"home":False,"independent_snap":False,"gs_delta":None,"paid_budget":0,"provider_calls":0}
    d["receipt_sha256"]=sha(d);(out/"RECEIPT.json").write_text(json.dumps(d,indent=2));print("RESULT",json.dumps({k:v for k,v in d.items() if k!="calibration"}));print("RECEIPT_COMMIT",write_once("metabolism","algorithmic-r23-"+d["run_id"],d,token))
if __name__=="__main__":main()
