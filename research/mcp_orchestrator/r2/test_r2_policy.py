import unittest
import r2_policy as p
class Policy(unittest.TestCase):
    def test_plan(self):
        self.assertEqual(len(p.plan()["tasks"]),4);self.assertEqual(p.plan()["max_parallel"],2)
    def test_limits(self):
        for n in (0,3,True,"2",None):
            with self.assertRaises(ValueError):p.plan(n)
    def test_authority(self):
        self.assertFalse(p.plan()["production_authority"]);self.assertFalse(p.plan()["provider_dispatch"]);self.assertEqual(p.plan()["paid_budget_usd"],0)
    def test_identity(self):
        for v in (0,-1,True,"1"):
            with self.assertRaises(ValueError):p.run_key(v,1,"a"*40)
    def test_replay(self):
        e=p.event(1,1,"a"*40,"LEASED",{})
        self.assertTrue(p.valid_event(e,1,1,"a"*40,"LEASED"))
        self.assertFalse(p.valid_event(e,1,2,"a"*40,"LEASED"))
        self.assertFalse(p.valid_event(e,2,1,"a"*40,"LEASED"))
        self.assertFalse(p.valid_event(e,1,1,"b"*40,"LEASED"))
        self.assertFalse(p.valid_event(e,1,1,"a"*40,"FINALIZED"))
    def test_tamper(self):
        e=p.event(1,1,"a"*40,"LEASED",{});e["production_authority"]=True
        self.assertFalse(p.valid_event(e,1,1,"a"*40,"LEASED"))
    def test_invalid_receipt(self):
        self.assertFalse(p.validate_worker("digit_seed1",{}));self.assertFalse(p.validate_worker("arbitrary",{}))
if __name__=="__main__":unittest.main()
