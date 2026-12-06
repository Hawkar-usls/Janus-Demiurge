"""R2.2 controlled strategies and pre-holdout risk estimate; no production activation."""
import hashlib,json,os,copy
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from tools.cinema_r19 import fixtures,score
from tools.algorithmic_r21_academy import oracle
from tools.cinema_r16_train import encode,weights
from janus_model.checkpoint_admission import PROMOTED,preflight
from janus_model.train_registry import load_checkpoint
from tools.algorithmic_r22_vault import save,PINS
from tools.key_cat_log_daily import sha,write_once
def main():
    torch.set_num_threads(2);torch.manual_seed(2202);token=os.environ["KEY_HISTORY_WRITE_TOKEN"]
    p=Path("runtime/r22-input/r19/student.pt");raw=p.read_bytes();pin=PINS[1][2]
    if hashlib.sha256(raw).hexdigest()!=pin:raise ValueError("parent pin")
    parent=torch.load(p,map_location="cpu",weights_only=True);ck=preflight(PROMOTED)
    if ck!=parent["checkpoint"]:raise ValueError("checkpoint")
    m,_=load_checkpoint(PROMOTED);m.eval();m.requires_grad_(False);before=weights(m)
    seen=set();replay=fixtures(1909,320,seen);oldcal=fixtures(1910,80,seen);oldtest=fixtures(1911,120,seen)
    used=[fixtures(2101,320,seen),fixtures(2102,100,seen),fixtures(2103,160,seen)]
    tr=fixtures(2201,320,seen);cal=fixtures(2202,120,seen);test=fixtures(2203,200,seen)
    allrows=replay+oldcal+oldtest+tr+cal+test
    if not all(oracle(r)==y for _,y,r in allrows):raise ValueError("oracle")
    def feature(rows):return torch.stack([encode(m,s) for s,y,r in rows]),torch.tensor([y for s,y,r in rows])
    x,y=feature(tr);xr,yr=feature(replay);xc,yc=feature(cal);xoc,yoc=feature(oldcal)
    def head():
        a=nn.Sequential(nn.Linear(x.shape[1],64),nn.GELU(),nn.Linear(64,2));a.load_state_dict(parent["state_dict"]);return a
    base=head()
    with torch.no_grad():teacher=base(xr).softmax(-1);difficulty=1-base(x).softmax(-1)[torch.arange(len(y)),y]
    baseline={"new":score(base,xc,yc),"retention":score(base,xoc,yoc)}
    candidates={"PARENT":base};reports={"PARENT":baseline};archives=[]
    for name,lr,replay_weight,kl,adaptive in [("BALANCED",.0005,.5,0,False),("PROTECTED",.0003,.6,.5,False),("CURRICULUM",.0005,.5,.25,True)]:
        torch.manual_seed(2202);a=head();opt=torch.optim.AdamW(a.parameters(),lr=lr);losses=[]
        for step in range(120):
            w=(1+2*(1-difficulty)) if adaptive and step<60 else (1+difficulty) if adaptive else torch.ones_like(difficulty)
            i=torch.multinomial(w,32,replacement=True);j=torch.randperm(len(yr))[:32];pr=a(xr[j])
            loss=(1-replay_weight)*F.cross_entropy(a(x[i]),y[i])+replay_weight*F.cross_entropy(pr,yr[j])+kl*F.kl_div(pr.log_softmax(-1),teacher[j],reduction="batchmean")
            opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
        candidates[name]=a;reports[name]={"new":score(a,xc,yc),"retention":score(a,xoc,yoc),"steps":120,"first_loss":losses[0],"last_loss":losses[-1]}
    eligible=[n for n,r in reports.items() if r["retention"]["correct"]>=baseline["retention"]["correct"] and r["new"]["correct"]>baseline["new"]["correct"]]
    selected=max(eligible,key=lambda n:(reports[n]["new"]["correct"],reports[n]["retention"]["correct"],-reports[n]["new"]["brier"])) if eligible else "PARENT"
    # Forecast is fixed from calibration before touching the fresh holdout.
    prediction={"candidate":selected,"new_accuracy":reports[selected]["new"]["correct"]/len(yc),"retention_accuracy":reports[selected]["retention"]["correct"]/len(yoc),"regression_risk_indicator":reports[selected]["retention"]["correct"]<baseline["retention"]["correct"],"scope":"post-training calibration, before holdout; not pre-training calibrated risk"}
    out=Path("runtime/r22-evolution");out.mkdir(parents=True,exist_ok=True)
    (out/"FORECAST.json").write_text(json.dumps(prediction,indent=2))
    xt,yt=feature(test);xo,yo=feature(oldtest)
    result={"parent_new":score(base,xt,yt),"selected_new":score(candidates[selected],xt,yt),"parent_retention":score(base,xo,yo),"selected_retention":score(candidates[selected],xo,yo)}
    retain=selected if selected!="PARENT" and result["selected_new"]["correct"]>result["parent_new"]["correct"] and result["selected_retention"]["correct"]>=result["parent_retention"]["correct"] else "PARENT"
    if weights(m)!=before or preflight(PROMOTED)!=ck:raise ValueError("core changed")
    for name,a in candidates.items():
        if name=="PARENT":continue
        f=out/(name+".pt");torch.save({"state_dict":a.state_dict(),"checkpoint":ck,"parent_adapter":pin,"scope":"research only"},f);raw=f.read_bytes();h=hashlib.sha256(raw).hexdigest()
        archives.append({"strategy":name,**save(raw,h,token)})
    d={"schema":"janus.algorithmic.r22.evolution.v1","run_id":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"],"parent_adapter":pin,"calibration":reports,"selected":selected,"forecast":prediction,"holdout":result,"preferred_research_generation":retain,"archives":archives,"core_unchanged":True,"train":len(tr),"replay":len(replay),"calibration_n":len(cal),"test_n":len(test),"oracle_cases":len(allrows),"home":False,"independent_snap":False,"gs_delta":None,"paid_budget":0,"provider_calls":0}
    d["receipt_sha256"]=sha(d);(out/"RECEIPT.json").write_text(json.dumps(d,indent=2));print("RESULT",json.dumps(d));print("RECEIPT_COMMIT",write_once("metabolism","algorithmic-r22-evolution-"+d["run_id"],d,token))
if __name__=="__main__":main()
