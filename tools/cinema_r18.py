"""R1.8 exam: actual CLI, oracle-backed team selection and evidence discrimination."""
import itertools,json,os,random,subprocess,sys,unittest
from pathlib import Path
from janus_model.algorithmic.runtime import run,load,digest
from janus_model.algorithmic.skill_coverage import greedy
from tools.key_cat_log_daily import sha,write_once
def oracle(req):
    result=[]
    for n in range(len(req["agents"])+1):
        for group in itertools.combinations(req["agents"],n):
            cost=sum(a["cost"] for a in group)
            if cost<=req["budget"] and set(req["required"])<=set(s for a in group for s in a["skills"]):result.append(cost)
    return min(result) if result else None
def correct(r,o):return r["status"]=="HOLD" if o is None else r["status"]=="COVERED" and r["cost"]==o
def report(root,value="dispatch",verified=True):return {"root":root,"value":value,"verified":verified}
def main():
    if os.environ.get("GITHUB_REPOSITORY")!="Hawkar-usls/Janus-Demiurge" or os.environ.get("GITHUB_REF")!="refs/heads/main":raise ValueError("runtime")
    g=load();rng=random.Random(1808);traces=[];base=0;good=0;fast=0
    for i in range(120):
        skills=list("abcd")[:rng.randint(2,4)]
        req={"kind":"team","required":skills,"agents":[{"id":str(j),"cost":rng.randint(1,7),"skills":rng.sample(skills,rng.randint(1,len(skills)))} for j in range(rng.randint(3,7))],"budget":rng.randint(2,12)}
        r=run(req,g);o=oracle(req);ok=correct(r["result"],o);good+=ok;base+=correct(greedy(req["required"],req["agents"],req["budget"]),o);fast+=r["method"]=="SKILL_GREEDY_CERTIFIED"
        traces.append({"receipt":r,"oracle_cost":o,"correct":ok})
    evidence=[([report("a"),report("b")],"dispatch"),([report("a")]*12,None),([report("a"),report("b","stop")],None),([report("a",verified=False),report("b")],None),([report("a"),report("a","stop"),report("b")],None)]
    es=[run({"kind":"evidence","reports":x},g) for x,y in evidence]
    ev=sum(r["result"]["value"]==y for r,(x,y) in zip(es,evidence))
    req={"kind":"gated_team","required":["a"],"agents":[{"id":"x","cost":1,"skills":["a"]}],"budget":1,"reports":[report("a"),report("b")]}
    cli=json.loads(subprocess.check_output([sys.executable,"-m","janus_model.cli","capability","--request-json",json.dumps(req)],text=True,timeout=30))
    if cli!=run(req,g):raise ValueError("CLI mismatch")
    hold=dict(req,reports=[report("a")]*3);blocked=run(hold,g)
    if cli["result"]["status"]!="COVERED" or blocked["result"]["status"]!="HOLD":raise ValueError("composition")
    # Reuse the R1.7 exact new-test corpus; these are regression checks, not a new independent exam.
    old=json.loads(Path("protocol/CINEMA_R17_EXAM.json").read_text())["test"]
    theme=[run({"kind":"theme","text":s},g) for s,k in old];theme_correct=sum(r["result"].get("label")==k for r,(s,k) in zip(theme,old));theme_hold=sum(r["result"]["status"]=="HOLD" for r in theme)
    receipt={"schema":"janus.algorithmic.r18.exam.v1","run_id":os.environ["GITHUB_RUN_ID"],"source_commit":os.environ["GITHUB_SHA"],"genome_sha256":digest(g),"team":{"n":120,"candidate":good,"greedy":base,"exact_skipped":fast},"evidence":{"correct":ev,"n":len(evidence)},"theme_regression":{"correct":theme_correct,"n":len(old),"hold":theme_hold},"cli":{"parity":True,"composition_pass":True,"blocked_on_conflict":True},"traces":traces+es+theme+[cli,blocked],"provider_calls":0,"paid_budget":0,"native_weight_training":False,"independent_snap":False,"home_admission":False,"gs_delta":None}
    receipt["receipt_sha256"]=sha(receipt);p=Path("runtime/cinema-r18");p.mkdir(parents=True,exist_ok=True);(p/"RECEIPT.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("RESULT",json.dumps({k:v for k,v in receipt.items() if k!="traces"}))
    print("RECEIPT_COMMIT",write_once("metabolism","cinema-r18-"+receipt["run_id"],receipt,os.environ["KEY_HISTORY_WRITE_TOKEN"]))
    if good!=120 or ev!=len(evidence):raise ValueError("exam")
class Tests(unittest.TestCase):
    def test_untyped(self):
        with self.assertRaises(ValueError):run({"kind":"shell","command":"echo"})
    def test_unknown(self):
        with self.assertRaises(ValueError):run({"kind":"evidence","reports":[],"code":"x"})
    def test_empty(self):self.assertEqual(run({"kind":"evidence","reports":[]})["result"]["status"],"HOLD")
    def test_registry(self):self.assertEqual(len(load()["sources"]),3)
    def test_theme_unknown(self):self.assertEqual(run({"kind":"theme","text":"zzzzzz"})["result"]["status"],"HOLD")
if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]])
    else:main()
