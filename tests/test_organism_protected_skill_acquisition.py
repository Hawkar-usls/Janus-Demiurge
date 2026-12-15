import copy
import unittest
import torch
from tools import organism_protected_skill_acquisition as s
from janus_model.model import ByteTokenizer

class SkillContracts(unittest.TestCase):
    def test_disjoint_relations(self):
        train,heldout,para=s.datasets()
        self.assertFalse({r["relation"] for r in train}&{r["relation"] for r in heldout})
        self.assertEqual({r["relation"] for r in train},{r["relation"] for r in para})
    def test_prompt_disjoint_and_prior_exam_excluded(self):
        train,test,para=s.datasets()
        a,b,c=({r["prompt"] for r in rows} for rows in (train,test,para))
        self.assertFalse(a&b or a&c or b&c)
        self.assertFalse(a&{"Q: "+q+"\nJANUS:" for _,q,_ in s.TASKS})
    def test_answer_only_mask_and_eos(self):
        train,_,_=s.datasets()
        x,y=s.batch(train[:8])
        for i,r in enumerate(train[:8]):
            self.assertEqual(y[i][y[i]!=-100].tolist(),ByteTokenizer.encode(r["answer"],eos=True))
            self.assertEqual(x[i,:len(ByteTokenizer.encode(r["prompt"],bos=True))].tolist(),ByteTokenizer.encode(r["prompt"],bos=True))
    def test_generation_not_repaired_or_masked(self):
        class Fake:
            config=type("Config",(),{"context_length":128})()
            def __call__(self,x):
                logits=torch.zeros((1,x.shape[1],258));logits[0,-1,ord("!")]=10
                return logits,None
        generated,ids=s.free_answer(Fake(),"Q: 1+1?\nJANUS:")
        self.assertEqual(generated,"!!!!")
        self.assertEqual(ids,[33]*4)
    def fixture(self,correct=False):
        rows=[{"correct":correct} for _ in range(10)]
        scores={k:{"n":5,"exact":5 if correct else 0} for k in ("ADD","NEXT")}
        return {"heldout":{"rows":copy.deepcopy(rows),"summary":copy.deepcopy(scores)},"paraphrase":{"rows":copy.deepcopy(rows),"summary":copy.deepcopy(scores)},"protected":{"loss":{"anchor":1.0,"probes":1.0},"tasks":[{"exact_match":True}]}}
    def test_gain_with_retention(self):
        self.assertEqual(s.assess(self.fixture(),self.fixture(True))["status"],"PUBLIC_SKILL_GAIN_CANDIDATE_ONLY")
    def test_regression_blocks_promotion(self):
        a=self.fixture();b=self.fixture(True);b["protected"]["loss"]["anchor"]=1.001
        self.assertEqual(s.assess(a,b)["status"],"HOLD")
    def test_lost_skill_blocks_aggregate_gain(self):
        a=self.fixture();b=self.fixture(True);a["heldout"]["rows"][0]["correct"]=True;b["heldout"]["rows"][0]["correct"]=False
        self.assertFalse(s.assess(a,b)["no_lost_answers"])
    def test_no_gain_blocks_pass(self):
        a=self.fixture(True)
        self.assertEqual(s.assess(a,a)["status"],"HOLD")

if __name__=="__main__": unittest.main()
