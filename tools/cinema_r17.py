"""R1.7 cloud research experiment: reuse exact R1.6 adapter, train bounded routing policy."""
import hashlib,json,os,itertools,time,unittest
from pathlib import Path
import torch
from janus_model.checkpoint_admission import PROMOTED,preflight
from janus_model.train_registry import load_checkpoint
from janus_model.logical_cortex import fit,classify,combine,choose,LABELS
from tools.cinema_r16_train import weights,feature,memory,Adapter
from tools.cinema_r15_train import anchor,retention
from tools.key_cat_log_daily import sha,write_once
OUT=Path("runtime/cinema-r17")
PIN="9c50ac0dd4a9d35d011c77ba2beae5b6ae4bd18bab55c670255fed4edbcb5018"
def rowscore(rows,p):
    results=[combine(r["logical"],r["neural"],p) for r in rows]
    return {"correct":sum(a["label"]==r["expected"] for a,r in zip(results,rows)),"n":len(rows),"neural_calls":sum(a["neural_calls"] for a in results)}
def policies():
    for margin,matched,mode in itertools.product((0.0,0.05,0.1,0.2,0.35,0.6,2.0),(0,2,4),("neural","blend")):
        for alpha,temp in ((0.5,0.2),) if mode=="neural" else itertools.product((0.25,0.5,0.75),(0.1,0.25,0.5)):
            yield {"margin":margin,"matched":matched,"mode":mode,"alpha":alpha,"temperature":temp}
def main():
    if os.environ.get("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge" or os.environ.get("GITHUB_REF")!="refs/heads/main":raise ValueError("scope")
    torch.set_num_threads(2);torch.manual_seed(1707)
    ck=preflight(PROMOTED);m,_=load_checkpoint(PROMOTED);m.eval();m.requires_grad_(False);before=weights(m);anc0=anchor(m);fixed0=retention(m)
    path=Path("runtime/r16-input/semantic_adapter.pt")
    if hashlib.sha256(path.read_bytes()).hexdigest()!=PIN:raise ValueError("adapter hash")
    astate=torch.load(path,map_location="cpu",weights_only=True)
    nodes,graph=memory()
    if astate["origin_checkpoint"]!=ck or astate["graph_sha256"]!=graph or tuple(astate["labels"])!=LABELS:raise ValueError("adapter parent")
    a=Adapter(4*m.config.d_model);a.load_state_dict(astate["state_dict"]);a.eval();a.requires_grad_(False)
    old=json.loads(Path("janus_model/curricula/CINEMA_R15.json").read_text());r16=json.loads(Path("protocol/CINEMA_R16_CONTRAST.json").read_text());doc=json.loads(Path("protocol/CINEMA_R17_EXAM.json").read_text())
    tr=[(s,k) for k,ss in old["train"].items() for s in ss]+[tuple(r) for p in r16["train_pairs"] for r in p]
    seen={s for s,k in tr}|{s for _,s,k in old["holdout"]}|{s for p in r16["challenge_pairs"] for s,k in p}
    cal=doc["calibration"];test=doc["test"];allnew=[s for s,k in cal+test]
    if len(set(allnew))!=len(allnew) or seen&set(allnew):raise ValueError("split overlap")
    logical=fit(tr)
    @torch.no_grad()
    def neural(s):
        f,_=feature(m,s,nodes,True);logit,_=a(f[None]);return logit.softmax(-1)[0].tolist()
    def observe(rows):
        return [{"text":s,"expected":k,"logical":classify(logical,s),"neural":neural(s)} for s,k in rows]
    calibration=observe(cal)
    # Fit strictly on calibration; all ties prefer lower neural cost; deterministic.
    ranking=[(rowscore(calibration,p),p) for p in policies()]
    score,p=max(ranking,key=lambda z:(z[0]["correct"],-z[0]["neural_calls"]))
    test_rows=observe(test)
    lexical={"correct":sum(r["logical"]["label"]==r["expected"] for r in test_rows),"n":len(test_rows),"neural_calls":0}
    neur={"correct":sum(LABELS[max(range(len(LABELS)),key=lambda i:r["neural"][i])]==r["expected"] for r in test_rows),"n":len(test_rows),"neural_calls":len(test_rows)}
    calls=[0];trace=[];elapsed=0
    for s,k in test:
        def invoke():
            calls[0]+=1;return neural(s)
        start=time.perf_counter();r=choose(classify(logical,s),invoke,p);elapsed+=time.perf_counter()-start
        trace.append({"expected":k,**r})
    hybrid={"correct":sum(r["expected"]==r["label"] for r in trace),"n":len(trace),"neural_calls":calls[0],"seconds":elapsed,"rows":trace}
    if hybrid["correct"]!=rowscore(test_rows,p)["correct"] or calls[0]!=rowscore(test_rows,p)["neural_calls"]:raise ValueError("runtime route mismatch")
    anc1=anchor(m);fixed1=retention(m)
    if before!=weights(m) or preflight(PROMOTED)!=ck or any(x.grad is not None or x.requires_grad for x in m.parameters()):raise ValueError("core changed")
    # TACHYON candidate forecasts success using observed calibration rates, not test labels.
    predicted=score["correct"]/score["n"];actual=hybrid["correct"]/hybrid["n"]
    candidate={"schema":"janus.cinema.neurosymbolic.candidate.v1","parent_adapter_sha256":PIN,"parent_checkpoint":ck,"logical":logical,"routing":p,"calibration":score,"graph_sha256":graph,"native_admission":False}
    candidate["candidate_sha256"]=sha(candidate)
    OUT.mkdir(parents=True,exist_ok=True);(OUT/"CANDIDATE.json").write_text(json.dumps(candidate,indent=2)+"\n")
    receipt={"schema":"janus.cinema.r17.receipt.v1","run_id":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"],"candidate":candidate,"train_examples":len(tr),"calibration_n":len(cal),"test_n":len(test),"policies_compared":len(ranking),"test":{"logical":lexical,"neural":neur,"hybrid":hybrid},"forecast":{"calibration_accuracy":predicted,"test_accuracy":actual,"absolute_gap":abs(predicted-actual),"scope":"aggregate calibration estimate only"},"retention":{"anchor_before":anc0,"anchor_after":anc1,"fixed_before":fixed0,"fixed_after":fixed1,"core_bitwise_unchanged":True},"cost":{"hybrid_live_neural_calls":calls[0],"all_neural_baseline_calls":len(test),"benchmark_control_calls_not_in_runtime_count":len(cal)+len(test)},"admission":{"status":"RESEARCH_ONLY","independent_snap":False,"home":False,"native_rubicon":False,"gs_delta":None},"provider_calls":0,"paid_budget":0}
    receipt["receipt_sha256"]=sha(receipt);(OUT/"RECEIPT.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("RESULT",json.dumps({"test":{k:{a:b for a,b in v.items() if a!="rows"} for k,v in receipt["test"].items()},"policy":p,"calibration":score,"retention":receipt["retention"]}))
    print("RECEIPT_COMMIT",write_once("metabolism","cinema-r17-"+receipt["run_id"],receipt,os.environ["KEY_HISTORY_WRITE_TOKEN"]))
class Tests(unittest.TestCase):
    def test_lazy(self):
        lex={"label":"trust","margin":1,"matched":3}
        p={"margin":0.2,"matched":2,"mode":"neural"}
        def fail():self.fail("unneeded neural call")
        self.assertEqual(choose(lex,fail,p)["method"],"LOGICAL")
    def test_neural(self):
        lex={"label":"trust","margin":0,"matched":0}
        p={"margin":0.2,"matched":2,"mode":"neural"}
        self.assertEqual(choose(lex,lambda:[0,1,0,0,0],p)["label"],"duty")
    def test_deterministic(self):
        rows=[(k,k) for k in LABELS];m=fit(rows);self.assertEqual(classify(m,"team")["label"],"team")
if __name__=="__main__":
    import sys
    if len(sys.argv)>1 and sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]])
    else:main()
