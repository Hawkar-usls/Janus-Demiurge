"""R2.1 selective distillation, replay and independently coded finite oracle."""
import hashlib,itertools,json,os,sys
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from tools.cinema_r19 import fixtures,score
from tools.cinema_r16_train import encode,weights
from janus_model.checkpoint_admission import PROMOTED,preflight
from janus_model.train_registry import load_checkpoint
from tools.key_cat_log_daily import sha,write_once
def oracle(req):
    agents=req["agents"];required=set(req["required"])
    return int(any(sum(a["cost"] for a in g)<=req["budget"] and required<=set(s for a in g for s in a["skills"]) for n in range(len(agents)+1) for g in itertools.combinations(agents,n)))
def main():
    if os.environ.get("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge" or os.environ.get("GITHUB_REF")!="refs/heads/main" or os.environ.get("GITHUB_RUN_ATTEMPT")!="1":raise ValueError("scope")
    torch.set_num_threads(2);torch.manual_seed(2101)
    config=json.loads(Path("protocol/ALGORITHMIC_ACADEMY_R21.json").read_text());t=max(config["teachers"],key=lambda x:(x["teacher"]-x["student"])/x["total"])
    if t["id"]!="SKILL_COVERAGE":raise ValueError("unsupported teacher route")
    p=Path("runtime/r21-parent/student.pt")
    if hashlib.sha256(p.read_bytes()).hexdigest()!=t["adapter_sha256"]:raise ValueError("adapter pin")
    parent=torch.load(p,map_location="cpu",weights_only=True)
    ck=preflight(PROMOTED);m,_=load_checkpoint(PROMOTED);m.eval();m.requires_grad_(False);before=weights(m)
    if parent["checkpoint"]!=ck:raise ValueError("checkpoint drift")
    seen=set();replay=fixtures(1909,320,seen);oldcal=fixtures(1910,80,seen);oldtest=fixtures(1911,120,seen);train=fixtures(2101,320,seen);cal=fixtures(2102,100,seen);test=fixtures(2103,160,seen)
    assert all(oracle(r)==y for _,y,r in replay+oldcal+oldtest+train+cal+test)
    def features(rows):return torch.stack([encode(m,s) for s,y,r in rows]),torch.tensor([y for s,y,r in rows])
    x,y=features(train);xr,yr=features(replay);xc,yc=features(cal);xt,yt=features(test);xo,yo=features(oldtest)
    a=nn.Sequential(nn.Linear(x.shape[1],64),nn.GELU(),nn.Linear(64,2));a.load_state_dict(parent["state_dict"])
    start=score(a,xt,yt);prior=score(a,xo,yo)
    with torch.no_grad():errors=(a(x).argmax(-1)!=y);w=1+2*errors.float()
    opt=torch.optim.AdamW(a.parameters(),lr=.001);losses=[]
    for _ in range(200):
        i=torch.multinomial(w,32,replacement=True);j=torch.randperm(len(yr))[:32]
        loss=.65*F.cross_entropy(a(x[i]),y[i])+.35*F.cross_entropy(a(xr[j]),yr[j])
        opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
    final=score(a,xt,yt);ret=score(a,xo,yo)
    with torch.no_grad():
        conf,pred=a(xc).softmax(-1).max(-1);options=[]
        for th in (.5,.65,.8,.9,.95,.99,1.01):
            mask=conf>=th;options.append([th,int(mask.sum()),int(((pred!=yc)&mask).sum())])
        th=max((v for v in options if v[2]==0),key=lambda v:v[1])[0]
        conf,pred=a(xt).softmax(-1).max(-1);mask=conf>=th
        shadow={"threshold":th,"accepted":int(mask.sum()),"wrong":int(((pred!=yt)&mask).sum()),"production_skip":False}
    assert weights(m)==before and preflight(PROMOTED)==ck
    out=Path("runtime/r21-academy");out.mkdir(parents=True,exist_ok=True);q=out/"student.pt";torch.save({"state_dict":a.state_dict(),"checkpoint":ck,"parent_adapter":t["adapter_sha256"],"scope":"feasibility shadow only"},q)
    d={"schema":"janus.algorithmic.r21.academy.receipt.v1","run_id":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"],"teacher":t,"selection_scope":"two known teachers, fixed receipt metrics","oracle_cases":len(replay+oldcal+oldtest+train+cal+test),"train":len(train),"replay":len(replay),"calibration":len(cal),"test":len(test),"steps":200,"error_weighted_new_examples":int(errors.sum()),"first_loss":losses[0],"last_loss":losses[-1],"baseline":start,"student":final,"retention_before":prior,"retention_after":ret,"core_unchanged":True,"checkpoint":ck,"adapter_sha256":hashlib.sha256(q.read_bytes()).hexdigest(),"shadow":shadow,"calibration_options":options,"candidate_gate":"RESEARCH_CANDIDATE" if final["correct"]>start["correct"] and ret["correct"]>=prior["correct"] else "HOLD_NO_GAIN_OR_REGRESSION","home":False,"independent_snap":False,"gs_delta":None,"paid_budget":0,"provider_calls":0}
    d["receipt_sha256"]=sha(d);(out/"RECEIPT.json").write_text(json.dumps(d,indent=2)+"\n");print("RESULT",json.dumps(d));print("RECEIPT_COMMIT",write_once("metabolism","algorithmic-r21-academy-"+d["run_id"],d,os.environ["KEY_HISTORY_WRITE_TOKEN"]))
if __name__=="__main__":main()
