"""Read-only Gear Score exam: real checkpoint, real native training, exact shadow rollback."""
import copy,hashlib,json,os,random,shutil,sys,unittest
from pathlib import Path
import torch
from janus_model.gear_score import *
from janus_model.eval_contract import contract_identity,DEFAULT_ANCHOR,EVAL_BATCHES,EVAL_BATCH_SIZE
from janus_model.train_registry import load_checkpoint,eval_loss,tokens,promotion_gate,save_checkpoint
from janus_model.checkpoint_admission import PROMOTED,preflight,sha256_file
class Rules(unittest.TestCase):
    def setUp(self):
        self.c="a"*64;self.items={r[0]:False for r in TASKS};self.base=evaluate(2,self.items,self.c)
    def test_lower(self):self.assertFalse(decide(self.base,evaluate(2.01,self.items,self.c),True)["allow"])
    def test_gain(self):self.assertTrue(decide(self.base,evaluate(1.9,self.items,self.c),True)["allow"])
    def test_tie(self):self.assertTrue(decide(self.base,self.base,True)["allow"])
    def test_original_veto(self):self.assertFalse(decide(self.base,evaluate(1,self.items,self.c),False)["allow"])
    def test_contract(self):self.assertFalse(decide(self.base,evaluate(1,self.items,"b"*64),True)["allow"])
    def test_nan(self):
        with self.assertRaises(ValueError):evaluate(float("nan"),self.items,self.c)
    def test_infinite(self):
        with self.assertRaises(ValueError):evaluate(float("inf"),self.items,self.c)
    def test_negative(self):
        with self.assertRaises(ValueError):evaluate(-1,self.items,self.c)
    def test_missing(self):
        with self.assertRaises(ValueError):evaluate(1,{},self.c)
    def test_forged(self):
        with self.assertRaises(ValueError):decide(self.base,{**self.base,"score":10000},True)
    def test_skill_loss(self):
        k=next(iter(self.items));old=evaluate(5,{**self.items,k:True},self.c);new=evaluate(.01,self.items,self.c);self.assertFalse(decide(old,new,True)["allow"])
    def test_anchor_masked(self):
        k=next(iter(self.items));new=evaluate(2.01,{**self.items,k:True},self.c);self.assertFalse(decide(self.base,new,True)["allow"])
def main(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);torch.manual_seed(195);torch.use_deterministic_algorithms(True)
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Rules);tests=unittest.TextTestRunner(verbosity=2).run(suite);assert tests.wasSuccessful()
    pin=preflight(PROMOTED);base,_=load_checkpoint(PROMOTED,pin);ac=contract_identity();gc=contract(ac["anchor"]);stream=tokens(DEFAULT_ANCHOR)
    def loss(m):return eval_loss(m,stream,EVAL_BATCHES,EVAL_BATCH_SIZE,ac["anchor"]["seed"])
    parent=measure(base,loss(base),gc["sha256"])
    # A real 40-step training trajectory on distinct replay text; no anchor training.
    m=copy.deepcopy(base);m.train();opt=torch.optim.AdamW(m.parameters(),lr=.001)
    from janus_model.model import ByteTokenizer as T
    s=T.encode("A verified record preserves earlier evidence. "*20,bos=True);rng=random.Random(195)
    for step in range(40):
        starts=[rng.randrange(len(s)-129) for _ in range(4)];x=torch.tensor([s[i:i+128] for i in starts]);y=torch.tensor([s[i+1:i+129] for i in starts])
        _,l=m(x,y);opt.zero_grad();l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    candidate=measure(m,loss(m),gc["sha256"]);trained=out/"trained.pt";save_checkpoint(trained,m,{"research":True})
    trained_sha=sha256_file(trained);trained_decision=decide(parent,candidate,True)
    # A deterministic destructive negative control validates actual file restore,
    # independently of whether the real training happens to improve the score.
    bad=copy.deepcopy(base)
    with torch.no_grad():
        for p in bad.parameters():p.zero_()
    badscore=measure(bad,loss(bad),gc["sha256"]);baddecision=decide(parent,badscore,True);assert not baddecision["allow"] and badscore["score"]<parent["score"]
    badpath=out/"negative.pt";save_checkpoint(badpath,bad,{"negative_control":True});badsha=sha256_file(badpath)
    active=out/"shadow-active.pt";shutil.copyfile(badpath,active);rollback=rollback_shadow(active,PROMOTED,badsha,pin);assert active.read_bytes()==PROMOTED.read_bytes()
    assert sha256_file(PROMOTED)==pin
    # Read all archived training receipt files, retain only matching frozen anchor.
    receipts=Path("janus_model/receipts");count=0;comparable=0;promoted=[];invalid=0
    for p in sorted(receipts.glob("training-*.json")):
        count+=1
        try:
            d=json.loads(p.read_text());a=d.get("candidate_anchor_eval_loss")
            if d.get("evaluation_contract_sha256")!=ac["contract_sha256"] or d.get("anchor_sha256")!=ac["anchor"]["sha256"] or type(a) not in (int,float) or not math.isfinite(a):continue
            comparable+=1
            if d.get("status")=="PROMOTED" and d.get("candidate_checkpoint_sha256"):
                promoted.append({"receipt":p.name,"checkpoint":d["candidate_checkpoint_sha256"],"anchor_nll":a})
        except (ValueError,OSError,TypeError):invalid+=1
    historical={"receipt_files":count,"comparable_anchor_receipts":comparable,"promoted_anchor_receipts":len(promoted),"invalid":invalid,"best_historical_anchor_only":min(promoted,key=lambda r:r["anchor_nll"]) if promoted else None,"historical_full_gear_score":"UNMEASURED_NO_MATCHING_COMPETENCY_RESULTS"}
    result={"schema":"janus.gear_score.exam.v1","tests":tests.testsRun,"contract":gc,"parent_checkpoint":pin,"parent":parent,"trained_candidate":candidate,"trained_sha256":trained_sha,"trained_steps":40,"trained_gear_only_decision":trained_decision,"negative":badscore,"negative_decision":baddecision,"rollback":rollback,"historical":historical,"production_changed":False,"limits":"Public four-item competency smoke test, frozen sampled anchor, not IQ or broad intelligence. Real training compared with Gear veto only, original adaptive holdout gate not run in this pilot. Negative is deliberate zero-weight control. Historical anchor-only receipts do not establish historical full Gear Score. Shadow restore only, no main activation."}
    result["receipt_sha256"]=digest(result);(out/"report.json").write_text(json.dumps(result,indent=2));print("GEAR_R1 "+json.dumps(result,sort_keys=True))
if __name__=="__main__":main(sys.argv[1])
