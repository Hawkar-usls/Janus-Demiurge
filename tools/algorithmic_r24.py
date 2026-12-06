"""R2.4 specialized experts and learned pre-inference router, exact fallback in research."""
import base64,hashlib,io,json,os,time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from tools.cinema_r19 import fixtures
from tools.algorithmic_r21_academy import oracle
from tools.cinema_r16_train import encode,weights
from janus_model.algorithmic.skill_coverage import exact,greedy
from janus_model.checkpoint_admission import PROMOTED,preflight
from janus_model.train_registry import load_checkpoint
from tools.algorithmic_r21_queue import request
from tools.algorithmic_r22_vault import save
from tools.key_cat_log_daily import sha,write_once,REPO
def desc(r):
    a=r["agents"];c=[v["cost"] for v in a];sizes=[len(v["skills"]) for v in a];counts=[sum(s in v["skills"] for v in a) for s in r["required"]]
    return [r["budget"]/12,min(c)/7,max(c)/7,sum(c)/28,sum(sizes)/12,max(sizes)/3]+[v/4 for v in counts]
def metrics(pred,y):return {"correct":int((pred==y).sum()),"n":len(y)}
def main():
    if os.environ.get("GITHUB_REPOSITORY")!=REPO or os.environ.get("GITHUB_REF")!="refs/heads/main" or os.environ.get("GITHUB_RUN_ATTEMPT")!="1":raise ValueError("scope")
    torch.set_num_threads(2);torch.manual_seed(2404);token=os.environ["KEY_HISTORY_WRITE_TOKEN"]
    cfg=json.loads(Path("protocol/ALGORITHMIC_SPECIALIZATION_R24.json").read_text());ck=preflight(PROMOTED);m,_=load_checkpoint(PROMOTED);m.eval();m.requires_grad_(False);before=weights(m)
    seen=set();replay=fixtures(1909,320,seen);oldcal=fixtures(1910,80,seen);oldtest=fixtures(1911,120,seen)
    for seed,n in [(2101,320),(2102,100),(2103,160),(2201,320),(2202,120),(2203,200),(2301,320),(2302,160),(2303,240),(2304,160)]:fixtures(seed,n,seen)
    tr=fixtures(2401,480,seen);route=fixtures(2402,480,seen);cal=fixtures(2403,240,seen);test=fixtures(2404,320,seen);rows=replay+oldcal+oldtest+tr+route+cal+test
    assert all(oracle(r)==y for _,y,r in rows)
    def features(rows):return torch.stack([encode(m,s) for s,y,r in rows]),torch.tensor([y for s,y,r in rows]),torch.tensor([desc(r) for s,y,r in rows])
    x,y,z=features(tr);xr,yr,_=features(replay);xx,yy,zz=features(route);xc,yc,zc=features(cal)
    def head():return nn.Sequential(nn.Linear(x.shape[1],64),nn.GELU(),nn.Linear(64,2))
    models={};restored=[]
    for name,pin in cfg["branches"].items():
        obj=json.loads(request("https://api.github.com/repos/"+REPO+"/contents/key-history/genome-vault/"+pin+".pt?ref="+cfg["vault_ref"],token));raw=base64.b64decode(obj["content"])
        assert hashlib.sha256(raw).hexdigest()==pin
        d=torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True);assert d["checkpoint"]==ck
        a=head();a.load_state_dict(d["state_dict"]);a.eval();models[name]=a;restored.append({"name":name,"sha256":pin})
    parent=models["PARENT"];out=Path("runtime/r24");out.mkdir(parents=True,exist_ok=True);archives=[];training={}
    with torch.no_grad():err=parent(x).argmax(-1)!=y
    for name,mask in [("LOW_BUDGET",z[:,0]<=.5),("HIGH_BUDGET",z[:,0]>.5)]:
        a=head();a.load_state_dict(parent.state_dict());w=mask.float()*(1+2*err.float());opt=torch.optim.AdamW(a.parameters(),lr=.0005)
        for _ in range(120):
            i=torch.multinomial(w,32,replacement=True);j=torch.randperm(len(yr))[:32]
            loss=.65*F.cross_entropy(a(x[i]),y[i])+.35*F.cross_entropy(a(xr[j]),yr[j]);opt.zero_grad();loss.backward();opt.step()
        a.eval();models[name]=a;training[name]={"steps":120,"eligible":int(mask.sum()),"parent_errors":int((mask&err).sum())}
        p=out/(name+".pt");torch.save({"state_dict":a.state_dict(),"checkpoint":ck,"parent_adapter":cfg["branches"]["PARENT"],"scope":"research specialization"},p);raw=p.read_bytes();archives.append({"name":name,**save(raw,hashlib.sha256(raw).hexdigest(),token)})
    names=list(models)
    @torch.no_grad()
    def all_probs(x):return torch.stack([models[n](x).softmax(-1) for n in names],dim=1)
    pr=all_probs(xx);targets=(pr.argmax(-1)==yy[:,None]).float()
    fingerprints={n:{"route_fit_correct":int(targets[:,i].sum()),"n":len(yy),"unique_correct":int(((targets.sum(-1)==1)&targets[:,i].bool()).sum()),"low_budget_correct":int(targets[zz[:,0]<=.5,i].sum()),"high_budget_correct":int(targets[zz[:,0]>.5,i].sum())} for i,n in enumerate(names)}
    router=nn.Sequential(nn.Linear(9,24),nn.GELU(),nn.Linear(24,len(names)));opt=torch.optim.AdamW(router.parameters(),lr=.005)
    for _ in range(160):
        i=torch.randperm(len(yy))[:64];loss=F.binary_cross_entropy_with_logits(router(zz[i]),targets[i]);opt.zero_grad();loss.backward();opt.step()
    router.eval()
    with torch.no_grad():
        cp=all_probs(xc);forecast=router(zc).sigmoid();idx=forecast.argmax(-1);chosen=cp[torch.arange(len(yc)),idx];base=cp[:,0]
        reports=[]
        for t in [0,.55,.65,.75,.85,.95,1.01]:
            for q in [0,.65,.8,.9,.95,1.01]:
                ok=(forecast.max(-1).values>=t)&(chosen.max(-1).values>=q)
                reports.append({"route_threshold":t,"expert_threshold":q,"accepted":int(ok.sum()),"errors":int(((chosen.argmax(-1)!=yc)&ok).sum())})
        # Zero-error calibration gate; exact fallback always allowed. No guarantee on future tasks.
        policy=max((r for r in reports if r["errors"]==0),key=lambda r:r["accepted"])
        cal_report={"parent":metrics(base.argmax(-1),yc),"router":metrics(chosen.argmax(-1),yc),"policy":policy}
    (out/"POLICY.json").write_text(json.dumps(policy))
    xt,yt,zt=features(test);xh,yh,zh=features(oldtest)
    @torch.no_grad()
    def evaluate(x,y,z,rows):
        p=all_probs(x);f=router(z).sigmoid();idx=f.argmax(-1);ch=p[torch.arange(len(y)),idx]
        picked=[];hy=[];fallback=0;calls=0;start=time.perf_counter()
        # Actual lazy head path, does not use all-expert predictions computed for comparison.
        for j,(s,label,r) in enumerate(rows):
            pred=router(z[j:j+1]).sigmoid()[0];v,i=pred.max(0)
            if float(v)<policy["route_threshold"]:
                fallback+=1;hy.append(int(exact(**r)["status"]=="COVERED"));continue
            q=models[names[int(i)]](x[j:j+1]).softmax(-1)[0];calls+=1
            if float(q.max())<policy["expert_threshold"]:
                fallback+=1;hy.append(int(exact(**r)["status"]=="COVERED"))
            else:picked.append(j);hy.append(int(q.argmax()))
        elapsed=time.perf_counter()-start;hp=torch.tensor(hy)
        correct=p.argmax(-1)==y[:,None]
        return {"parent":metrics(p[:,0].argmax(-1),y),"each_expert":{n:metrics(p[:,i].argmax(-1),y) for i,n in enumerate(names)},"router":metrics(ch.argmax(-1),y),"ensemble":metrics(p.mean(1).argmax(-1),y),"oracle_best_expert":int(correct.any(-1).sum()),"hybrid":metrics(hp,y),"accepted":len(picked),"accepted_errors":sum(int(hp[j]!=y[j]) for j in picked),"exact_fallback":fallback,"head_calls":calls,"route_counts":{n:int((idx==i).sum()) for i,n in enumerate(names)},"greedy":sum(int(greedy(**r)["status"]=="COVERED")==label for _,label,r in rows),"lazy_seconds_excludes_frozen_encoding":elapsed}
    a=evaluate(xt,yt,zt,test);ret=evaluate(xh,yh,zh,oldtest)
    assert weights(m)==before and preflight(PROMOTED)==ck
    rp=out/"router.pt";torch.save({"state_dict":router.state_dict(),"names":names,"policy":policy,"checkpoint":ck,"scope":"research only"},rp);raw=rp.read_bytes();archives.append({"name":"ROUTER",**save(raw,hashlib.sha256(raw).hexdigest(),token)})
    d={"schema":"janus.algorithmic.r24.receipt.v1","run_id":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"],"restored":restored,"training":training,"router_steps":160,"fingerprints":fingerprints,"fit":{"specialist":len(tr),"router":len(route),"calibration":len(cal)},"calibration":cal_report,"holdout":a,"retention":ret,"oracle_cases":len(rows),"archives":archives,"core_unchanged":True,"admission":"RESEARCH_ONLY_EXACT_AUTHORITY","home":False,"independent_snap":False,"gs_delta":None,"paid_budget":0,"provider_calls":0}
    d["receipt_sha256"]=sha(d);(out/"RECEIPT.json").write_text(json.dumps(d,indent=2));print("RESULT",json.dumps({k:v for k,v in d.items() if k!="fingerprints"}));print("RECEIPT_COMMIT",write_once("metabolism","algorithmic-r24-"+d["run_id"],d,token))
if __name__=="__main__":main()
