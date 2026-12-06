"""Mixed-family benchmark, actual encoding cost and selective distillation."""
import json,os,hashlib,base64,io,random,itertools,time,subprocess,sys
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from janus_model.algorithmic.orchestration import run,team,witness
from janus_model.algorithmic.nervous import load,plan
from janus_model.algorithmic.skill_coverage import exact
from tools.cinema_r19 import fixtures
from tools.algorithmic_r21_academy import oracle as team_oracle
from tools.algorithmic_r20_exam import case,oracle as eye_oracle
from tools.cinema_r16_train import encode,weights
from tools.algorithmic_r21_queue import request
from tools.algorithmic_r22_vault import save
from tools.key_cat_log_daily import sha,write_once,REPO
from janus_model.checkpoint_admission import PROMOTED,preflight
from janus_model.train_registry import load_checkpoint
def eye_text(m):
    return "k"+str(m["requirements"]["required_independent_separators_per_pair"])+";"+";".join(str(t["cost"])+t["failure_domains"][0]+str(int(t["available"]))+":"+",".join("".join(p) for p in t["distinguishes"]) for t in m["tests"])
def main():
    if os.environ.get("GITHUB_REPOSITORY")!=REPO or os.environ.get("GITHUB_REF")!="refs/heads/main" or os.environ.get("GITHUB_RUN_ATTEMPT")!="1":raise ValueError("scope")
    torch.set_num_threads(2);torch.manual_seed(2505);token=os.environ["KEY_HISTORY_WRITE_TOKEN"];cfg=json.loads(Path("protocol/ALGORITHMIC_ORCHESTRATION_R25.json").read_text())
    ck=preflight(PROMOTED);m,_=load_checkpoint(PROMOTED);m.eval();m.requires_grad_(False);before=weights(m);loaded=load()
    def restore(name,width):
        pin=cfg["pins"][name];obj=json.loads(request("https://api.github.com/repos/"+REPO+"/contents/key-history/genome-vault/"+pin+".pt?ref="+cfg["vault_ref"],token));raw=base64.b64decode(obj["content"])
        assert hashlib.sha256(raw).hexdigest()==pin
        d=torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True);assert d["checkpoint"]==ck
        a=nn.Sequential(nn.Linear(m.config.d_model*2,width),nn.GELU(),nn.Linear(width,2));a.load_state_dict(d["state_dict"]);a.eval();return a
    experts={"team":restore("team_parent",64),"eye":restore("eye",48)}
    seen=set()
    for seed,n in [(1909,320),(1910,80),(1911,120),(2101,320),(2102,100),(2103,160),(2201,320),(2202,120),(2203,200),(2301,320),(2302,160),(2303,240),(2304,160),(2401,480),(2402,480),(2403,240),(2404,320)]:fixtures(seed,n,seen)
    teamrows=fixtures(2505,200,seen);es=set()
    def erows(seed,n):
        rng=random.Random(seed);out=[]
        while len(out)<n:
            r=case(rng);h=sha(r)
            if h in es:continue
            es.add(h);out.append((eye_text(r),int(eye_oracle(r) is not None),r))
        return out
    replay=erows(2020,240);erows(2021,100);train=erows(2501,240);cal=erows(2502,100);test=erows(2503,200)
    a=experts["eye"];student=restore("eye",48)
    def feat(rows):return torch.stack([encode(m,s) for s,y,r in rows]),torch.tensor([y for s,y,r in rows])
    x,y=feat(train);xr,yr=feat(replay);xc,yc=feat(cal)
    with torch.no_grad():w=1+2*(student(x).argmax(-1)!=y).float()
    opt=torch.optim.AdamW(student.parameters(),lr=.0005)
    for _ in range(120):
        i=torch.multinomial(w,32,replacement=True);j=torch.randperm(len(yr))[:32]
        loss=.5*F.cross_entropy(student(x[i]),y[i])+.5*F.cross_entropy(student(xr[j]),yr[j]);opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():base=int((a(xc).argmax(-1)==yc).sum());new=int((student(xc).argmax(-1)==yc).sum())
    selected=student if new>base else a
    out=Path("runtime/r25");out.mkdir(parents=True,exist_ok=True);p=out/"eye.pt";torch.save({"state_dict":student.state_dict(),"checkpoint":ck,"parent_adapter":cfg["pins"]["eye"],"scope":"research only"},p);raw=p.read_bytes();archive=save(raw,hashlib.sha256(raw).hexdigest(),token)
    result={}
    for name,rows,expert in [("team",teamrows,experts["team"]),("eye",test,selected)]:
        stats={"n":len(rows),"correct":0,"exact_correct":0,"neural_correct":0,"parent_neural_correct":0,"methods":{},"certificate_seconds":0.0,"exact_seconds":0.0,"neural_seconds_includes_encoding":0.0}
        for s,y,r in rows:
            if name=="team":assert team_oracle(r)==y;req={"kind":"team_feasibility",**r}
            else:req={"kind":"witness_feasibility","model":r}
            t=time.perf_counter();v,method=team(r) if name=="team" else witness(r);stats["certificate_seconds"]+=time.perf_counter()-t
            stats["correct"]+=int(v==y);stats["methods"][method]=stats["methods"].get(method,0)+1
            t=time.perf_counter();q=exact(**r)["status"]=="COVERED" if name=="team" else plan(r)["status"]=="PLAN_CANDIDATE";stats["exact_seconds"]+=time.perf_counter()-t;stats["exact_correct"]+=int(q==y)
            t=time.perf_counter()
            with torch.no_grad():z=encode(m,s)[None,:];pred=int(expert(z).argmax(-1));stats["neural_seconds_includes_encoding"]+=time.perf_counter()-t;stats["parent_neural_correct"]+=int(int(experts[name](z).argmax(-1))==y)
            stats["neural_correct"]+=int(pred==y)
            receipt=run(req,loaded);assert receipt["result"]["feasible"]==v
        assert stats["correct"]==stats["exact_correct"]==len(rows)
        result[name]=stats
    # Native CLI parity and unchanged legacy routes, not production portal.
    reqs=[{"kind":"team_feasibility",**teamrows[0][2]},{"kind":"witness_feasibility","model":test[0][2]},{"kind":"theme","text":"duty and obligation"},{"kind":"evidence","reports":[]},{"kind":"claim","claim":{}}]
    for req in reqs:assert json.loads(subprocess.check_output([sys.executable,"-m","janus_model.cli","capability","--request-json",json.dumps(req)],text=True,timeout=30))==run(req,loaded)
    assert weights(m)==before and preflight(PROMOTED)==ck
    d={"schema":"janus.algorithmic.r25.exam.v1","run_id":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"],"results":result,"cli_parity":len(reqs),"eye_training":{"steps":120,"train":240,"replay":240,"calibration":100,"parent_calibration":base,"candidate_calibration":new,"selected":"CANDIDATE" if new>base else "PARENT","archive":archive},"core_unchanged":True,"home":False,"independent_snap":False,"gs_delta":None,"paid_budget":0,"provider_calls":0}
    d["receipt_sha256"]=sha(d);(out/"RECEIPT.json").write_text(json.dumps(d,indent=2));print("RESULT",json.dumps(d));print("RECEIPT_COMMIT",write_once("metabolism","algorithmic-r25-"+d["run_id"],d,token))
if __name__=="__main__":main()
