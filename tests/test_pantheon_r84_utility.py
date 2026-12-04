import tempfile, unittest
from pathlib import Path
from tools.pantheon_r84_utility import UtilityMemory
from tools.pantheon_r8 import Hold

class UtilityTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/"utility.db"; self.m=UtilityMemory(self.path)
    def put(self,i,provider="nvidia",baseline=False,external=True,latency=100,requests=1,approved=True):
        self.m.record(receipt=f"{i:064x}",case_id=f"{i+10000:064x}",provider=provider,task="retrieval",baseline=baseline,external=external,latency_ms=latency,requests=requests,evaluator_approved=approved)
    def decision(self,**kw):
        args=dict(baseline_pass=False,authorized_trial=True,public_input=True,eligible_providers=["nvidia","groq"]); args.update(kw)
        return self.m.decide("retrieval",**args)
    def test_no_history_hold(self):self.assertEqual(self.decision()["decision"],"HOLD_NO_POSITIVE_LOWER_BOUND")
    def test_local_bypass(self):self.assertEqual(self.decision(baseline_pass=True)["decision"],"LOCAL_SUFFICIENT")
    def test_private_hold(self):self.assertEqual(self.decision(public_input=False)["decision"],"HOLD")
    def test_unapproved_hold(self):self.assertEqual(self.decision(authorized_trial=False)["decision"],"HOLD")
    def test_evaluator_gate(self):
        with self.assertRaises(Hold):self.put(1,approved=False)
    def test_duplicate_receipt(self):
        self.put(1)
        with self.assertRaises(Hold):self.put(1)
    def test_persistence(self):
        self.put(1)
        self.assertEqual(UtilityMemory(self.path).forecast("nvidia","retrieval")["wins"],1)
    def test_small_sample_hold(self):
        for i in range(10):self.put(i)
        self.assertEqual(self.decision()["decision"],"HOLD_NO_POSITIVE_LOWER_BOUND")
    def test_parity_hold(self):
        for i in range(40):self.put(i,baseline=True)
        self.assertEqual(self.decision()["decision"],"HOLD_NO_POSITIVE_LOWER_BOUND")
    def test_loss_preserved(self):
        self.put(1,baseline=True,external=False)
        self.assertEqual(self.m.forecast("nvidia","retrieval")["losses"],1)
    def test_gain_shadow_not_admission(self):
        for i in range(40):self.put(i)
        r=self.decision()
        self.assertEqual(r["provider"],"nvidia")
        self.assertEqual(r["admission"],"HOLD_INDEPENDENT_SNAP_REQUIRED")
        self.assertFalse(r["forecast"]["independence_verified"])
    def test_cost_reject(self):
        for i in range(40):self.put(i,requests=4)
        self.assertEqual(self.decision(request_penalty=1)["decision"],"HOLD_NO_POSITIVE_LOWER_BOUND")
    def test_choose_less_cost(self):
        for i in range(40):self.put(i,requests=3)
        for i in range(40,80):self.put(i,provider="groq")
        self.assertEqual(self.decision()["provider"],"groq")
    def test_excluded_provider(self):
        for i in range(40):self.put(i)
        self.assertEqual(self.decision(eligible_providers=["groq"])["decision"],"HOLD_NO_POSITIVE_LOWER_BOUND")
    def test_bad_provider(self):
        with self.assertRaises(Hold):self.put(1,provider="unknown")
if __name__=="__main__":unittest.main()
