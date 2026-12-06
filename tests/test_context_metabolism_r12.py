import unittest
from janus_model.context_metabolism_r12 import observe,pressure,admission_plan
class Metabolism(unittest.TestCase):
    def setUp(self):
        self.sha="a"*64
    def test_loss_and_eviction(self):
        x=observe(200,127,128,8,128,self.sha,"NATIVE_RUNTIME")
        self.assertEqual(x["prompt_bytes_lost"],73)
        self.assertEqual(x["rolling_prompt_tokens_evicted"],8)
        self.assertEqual(pressure([x],self.sha,128)["pressure"],1)
    def test_no_pressure(self):
        x=observe(30,30,31,8,128,self.sha,"CONTROLLED_NATIVE_PROBE")
        self.assertEqual(pressure([x],self.sha,128)["pressure"],0)
    def test_corrupt_or_stale(self):
        x=observe(30,30,31,8,128,self.sha,"NATIVE_RUNTIME")
        with self.assertRaises(ValueError): pressure([{**x,"prompt_bytes_lost":2}],self.sha,128)
        with self.assertRaises(ValueError): pressure([x],"b"*64,128)
    def test_mixed_sources(self):
        a=observe(30,30,31,8,128,self.sha,"NATIVE_RUNTIME")
        b=observe(30,30,31,8,128,self.sha,"CONTROLLED_NATIVE_PROBE")
        with self.assertRaises(ValueError): pressure([a,b],self.sha,128)
    def test_home_holds(self):
        r={"parent_sha256":self.sha,"candidate_sha256":"b"*64,"status":"HOLD"}
        p=admission_plan(self.sha,"b"*64,r,self.sha,"b"*64)
        self.assertEqual(p["status"],"HOLD")
        self.assertFalse(p["write_authority"])
        self.assertIn("ROWAN_QUOTA_UNVERIFIED",p["blockers"])
