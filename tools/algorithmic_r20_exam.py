"""EYE cross-organ exam with independent brute-force oracle; isolated student training."""
import hashlib,itertools,json,os,random,subprocess,sys
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from janus_model.algorithmic.nervous import run,load
from janus_model.algorithmic.runtime import digest
from janus_model.checkpoint_admission import PROMOTED,preflight
from janus_model.train_registry import load_checkpoint
from tools.cinema_r16_train import weights,encode
from tools.key_cat_log_daily import sha,write_once
def case(rng):
    return {"cause_classes":["a","b","c"],"tests":[{"id":str(i),"cost":rng.randint(1,5),"distinguishes":[list(p) for p in itertools.combinations("abc",2) if rng.random()<.45],"failure_domains":[rng.choice("xyz")],"depends_on":[],"available":rng.random()>.1} for i in range(4)],"requirements":{"required_independent_separators_per_pair":rng.choice([1,2]),"unknown_independence_conflicts":True,"max_exact_tests":8,"max_tied_solutions":8},"already_acquired":[]}
def oracle(m):
    k=m["requirements"]["required_independent_separators_per_pair"];costs=[]
    for n in range(5):
        for group in itertools.combinations(m["tests"],n):
            if not all(t["available"] for t in group):continue
            if all(len({t["failure_domains"][0] for t in group if list(p) in t["distinguishes"]})>=k for p in itertools.combinations("abc",2)):costs.append(sum(t["cost"] for t in group))
    return min(costs) if costs else None
def data(seed,n,seen,loaded):
    rng=random.Random(seed);rows=[];checks=[]
    while len(rows)<n:
        m=case(rng);key=digest(m)
        if key in seen:continue
        seen.add(key);r=run({"kind":"witness_plan","model":m},loaded);o=oracle(m)
        assert (r["result"].get("cost")==o and (r["result"]["status"]=="HOLD")== (o is None))
        text="k"+str(m["requirements"]["required_independent_separators_per_pair"])+";"+";".join(str(t["cost"])+t["failure_domains"][0]+str(int(t["available"]))+":"+",".join("".join(p) for p in t["distinguishes"]) for t in m["tests"])
        rows.append((text,int(o is not None)));checks.append({"request_sha256":key,"receipt_sha256":r["receipt_sha256"],"oracle_cost":o})
    return rows,checks
def score(a,x,y):
    with torch.no_grad():p=a(x).softmax(-1);return {"correct":int((p.argmax(-1)==y).sum()),"n":len(y),"brier":float(((p-F.one_hot(y,2))**2).sum(-1).mean())}
def main():
    torch.set_num_threads(2);torch.manual_seed(2020);loaded=load();seen=set()
    train,_=data(2020,240,seen,loaded);test,checks=data(2021,100,seen,loaded)
    model=case(random.Random(5));claim={"claim_id":"x","origin_agent_id":"exam","claim_text":"Testable hypothesis","claim_kind":"HYPOTHESIS","status":"HYPOTHESIS_ONLY","evidence_class":"HYPOTHESIS_ONLY","falsification_tests":["measurement"]}
    req={"kind":"claim_witness_plan","model":model,"claim":claim};r=run(req,loaded)
    assert json.loads(subprocess.check_output([sys.executable,"-m","janus_model.cli","capability","--request-json",json.dumps(req)],text=True,timeout=30))==r
    bad=run({**req,"claim":{**claim,"consensus_as_truth":True}},loaded);assert bad["result"]["reason"]=="TOPA_REJECT"
    # Deliberate shared-failure case, requires two independent separators.
    shared={"cause_classes":["a","b"],"tests":[{"id":str(i),"cost":1,"distinguishes":[["a","b"]],"failure_domains":["same"],"depends_on":[],"available":True} for i in range(2)],"requirements":model["requirements"]|{"required_independent_separators_per_pair":2},"already_acquired":[]}
    assert run({"kind":"witness_plan","model":shared},loaded)["result"]["status"]=="HOLD"
    ck=preflight(PROMOTED);m,_=load_checkpoint(PROMOTED);m.eval();m.requires_grad_(False);before=weights(m)
    def features(rows):return torch.stack([encode(m,s) for s,y in rows]),torch.tensor([y for s,y in rows])
    x,y=features(train);xt,yt=features(test)
    a=nn.Sequential(nn.Linear(x.shape[1],48),nn.GELU(),nn.Linear(48,2));initial=score(a,xt,yt);opt=torch.optim.AdamW(a.parameters(),lr=.002);losses=[]
    for i in range(160):
        ids=torch.randperm(len(y))[:32];loss=F.cross_entropy(a(x[ids]),y[ids]);opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
    final=score(a,xt,yt);assert weights(m)==before and preflight(PROMOTED)==ck
    p=Path("runtime/r20-exam");p.mkdir(parents=True,exist_ok=True);torch.save({"state_dict":a.state_dict(),"checkpoint":ck,"scope":"EYE feasibility shadow only"},p/"student.pt")
    d={"schema":"janus.algorithmic.r20.exam.v1","run_id":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"],"dna_sha256":digest(loaded[0]),"oracle":{"train":240,"test":100,"correct":100,"scope":"four tests, three causes, no dependencies, known singleton failure domains"},"checks":checks,"cli":{"parity":True,"topa_reject":True,"shared_failure_hold":True},"student":{"initial":initial,"final":final,"majority_correct":int((yt==int(y.float().mean()>=.5)).sum()),"steps":160,"first_loss":losses[0],"last_loss":losses[-1],"adapter_sha256":hashlib.sha256((p/"student.pt").read_bytes()).hexdigest(),"core_unchanged":True},"home":False,"independent_snap":False,"gs_delta":None,"paid_budget":0,"provider_calls":0}
    d["receipt_sha256"]=sha(d);(p/"RECEIPT.json").write_text(json.dumps(d,indent=2)+"\n");print("RESULT",json.dumps({k:v for k,v in d.items() if k!="checks"}));print("RECEIPT_COMMIT",write_once("metabolism","algorithmic-r20-exam-"+d["run_id"],d,os.environ["KEY_HISTORY_WRITE_TOKEN"]))
if __name__=="__main__":
    if os.environ.get("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge" or os.environ.get("GITHUB_REF")!="refs/heads/main" or os.environ.get("GITHUB_RUN_ATTEMPT")!="1":raise ValueError("scope")
    main()
