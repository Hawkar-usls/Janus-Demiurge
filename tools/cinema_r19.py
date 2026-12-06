"""Actual cross-organ CLI exam and bounded teacher-to-neural feasibility distillation."""
import hashlib,json,os,random,itertools,subprocess,sys
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from janus_model.algorithmic.metabolism import run,load
from janus_model.algorithmic.skill_coverage import exact,greedy
from janus_model.algorithmic.runtime import digest
from janus_model.checkpoint_admission import PROMOTED,preflight
from janus_model.train_registry import load_checkpoint
from tools.cinema_r16_train import weights,encode
from tools.key_cat_log_daily import sha,write_once
def claim():
    return {"claim_id":"C1","origin_agent_id":"exam","claim_text":"A claim requiring a test.","claim_kind":"HYPOTHESIS","status":"HYPOTHESIS_ONLY","evidence_class":"HYPOTHESIS_ONLY","falsification_tests":["specified test"]}
def fixtures(seed,n,seen):
    rng=random.Random(seed);out=[]
    while len(out)<n:
        agents=[{"id":str(i),"cost":rng.randint(1,7),"skills":[s for s in "abc" if rng.random()<0.5]} for i in range(4)]
        budget=rng.randint(1,12);req={"required":list("abc"),"agents":agents,"budget":budget};key=digest(req)
        if key in seen:continue
        seen.add(key)
        text="budget "+str(budget)+"; "+ "; ".join(str(a["cost"])+":"+"".join(a["skills"]) for a in agents)
        y=int(exact(**req)["status"]=="COVERED");out.append((text,y,req))
    return out
def score(m,x,y):
    with torch.no_grad():p=m(x).softmax(-1);return {"n":len(y),"correct":int((p.argmax(-1)==y).sum()),"brier":float(((p-F.one_hot(y,2))**2).sum(-1).mean())}
def main():
    if os.environ.get("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge" or os.environ.get("GITHUB_REF")!="refs/heads/main":raise ValueError("scope")
    torch.set_num_threads(2);torch.manual_seed(1909);d,g=load()
    good=claim();bad={**good,"consensus_as_truth":True};reports=[{"root":x,"value":"dispatch","verified":True} for x in ("a","b")]
    traces=[]
    for obj,expected in [(good,True),(bad,False),({**good,"falsification_tests":[]},False),({**good,"status":"PROVED_IN_SCOPE"},False),({**good,"confidence":0.99},False)]:
        r=run({"kind":"claim","claim":obj},(d,g));assert r["result"]["assessment"]["admissible"]==expected;traces.append(r)
    for obj,expected in [(good,"SUPPORTED_CANDIDATE"),(bad,"HOLD")]:
        req={"kind":"gated_evidence","claim":obj,"reports":reports}
        r=run(req,(d,g));assert r["result"]["evidence"]["status"]==expected;traces.append(r)
        cli=json.loads(subprocess.check_output([sys.executable,"-m","janus_model.cli","capability","--request-json",json.dumps(req)],text=True,timeout=30));assert cli==r
    ck=preflight(PROMOTED);m,_=load_checkpoint(PROMOTED);m.eval();m.requires_grad_(False);before=weights(m)
    seen=set();tr=fixtures(1909,320,seen);cal=fixtures(1910,80,seen);test=fixtures(1911,120,seen)
    def features(rows):return torch.stack([encode(m,s) for s,y,r in rows]),torch.tensor([y for s,y,r in rows])
    x,y=features(tr);xc,yc=features(cal);xt,yt=features(test)
    head=nn.Sequential(nn.Linear(x.shape[1],64),nn.GELU(),nn.Linear(64,2));initial=score(head,xt,yt)
    opt=torch.optim.AdamW(head.parameters(),lr=0.002);losses=[]
    for i in range(240):
        ids=torch.randperm(len(y))[:32];loss=F.cross_entropy(head(x[ids]),y[ids]);opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
    final=score(head,xt,yt)
    # Forecast policy fitted only on calibration; exact teacher retains decision authority.
    with torch.no_grad():p=head(xc).softmax(-1);conf,labels=p.max(-1);options=[]
    for t in (0.5,0.65,0.8,0.9,0.95,0.99,1.01):
        mask=conf>=t;options.append((t,int(mask.sum()),int(((labels!=yc)&mask).sum())))
    threshold=max((z for z in options if z[2]==0),key=lambda z:z[1])[0]
    with torch.no_grad():conf,pred=head(xt).softmax(-1).max(-1);mask=conf>=threshold
    nfast=int(mask.sum());wrong=int(((pred!=yt)&mask).sum())
    majority=int((yt==int(y.float().mean()>=0.5)).sum());greedy_ok=sum(int(greedy(**r)["status"]=="COVERED")==label for _,label,r in test)
    assert before==weights(m) and preflight(PROMOTED)==ck
    out=Path("runtime/cinema-r19");out.mkdir(parents=True,exist_ok=True);p=out/"student.pt";torch.save({"state_dict":head.state_dict(),"checkpoint":ck,"scope":"feasibility only"},p)
    receipt={"schema":"janus.algorithmic.r19.exam.v1","run_id":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"],"dna_sha256":digest(d),"cross_organ":{"cases":7,"pass":7,"cli_compositions":2,"traces":traces},"distillation":{"train":320,"calibration":80,"test":120,"steps":240,"first_loss":losses[0],"last_loss":losses[-1],"untrained":initial,"student":final,"majority_correct":majority,"greedy_correct":greedy_ok,"teacher_correct":120,"teacher_scope":"exact solver labels; no independent oracle in R1.9","adapter_sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"core_unchanged":True,"checkpoint":ck},"routing":{"calibration":options,"threshold":threshold,"test_shadow_fast":nfast,"test_shadow_errors":wrong,"actual_exact_authority":True,"production_skip":False},"home":False,"independent_snap":False,"gs_delta":None,"paid_budget":0,"provider_calls":0}
    receipt["receipt_sha256"]=sha(receipt);(out/"RECEIPT.json").write_text(json.dumps(receipt,indent=2)+"\n");print("RESULT",json.dumps({**receipt,"cross_organ":{k:v for k,v in receipt["cross_organ"].items() if k!="traces"}}));print("RECEIPT_COMMIT",write_once("metabolism","cinema-r19-"+receipt["run_id"],receipt,os.environ["KEY_HISTORY_WRITE_TOKEN"]))
if __name__=="__main__":main()
