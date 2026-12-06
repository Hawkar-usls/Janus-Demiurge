import unittest,copy
import recovery_policy as p
class T(unittest.TestCase):
 def q(self):return p.new(1,1,"a"*40)
 def test_success(self):
    q=self.q();t=p.claim(q,"lab_a");p.finish(q,"lab_a",t,True,"b"*64);self.assertNotIn("lab_a",p.pending(q))
 def test_replay(self):
    q=self.q();t=p.claim(q,"lab_a");p.finish(q,"lab_a",t,True,"b"*64)
    with self.assertRaises(ValueError):p.claim(q,"lab_a")
    with self.assertRaises(ValueError):p.finish(q,"lab_a",t,True,"b"*64)
 def test_failure_retry(self):
    q=self.q();t=p.claim(q,"lab_b");p.finish(q,"lab_b",t,False,None);self.assertIn("lab_b",p.pending(q));self.assertNotEqual(t,p.claim(q,"lab_b"))
 def test_old_token(self):
    q=self.q();t=p.claim(q,"lab_c");p.recover(q,"lab_c",t,"LOCAL_CHILD_EXIT_VERIFIED");u=p.claim(q,"lab_c")
    with self.assertRaises(ValueError):p.finish(q,"lab_c",t,True,"b"*64)
    p.finish(q,"lab_c",u,True,"b"*64)
 def test_no_proof(self):
    q=self.q();t=p.claim(q,"lab_c")
    with self.assertRaises(ValueError):p.recover(q,"lab_c",t,"EXPIRED")
 def test_limit(self):
    q=self.q()
    for _ in range(2):p.finish(q,"lab_d",p.claim(q,"lab_d"),False,None)
    self.assertEqual(q["tasks"]["lab_d"]["state"],"EXHAUSTED")
    with self.assertRaises(ValueError):p.claim(q,"lab_d")
 def test_tamper(self):
    x=p.seal({"x":1});self.assertTrue(p.verify(x));x["x"]=2;self.assertFalse(p.verify(x))
 def test_bad_result(self):
    q=self.q();t=p.claim(q,"lab_a")
    with self.assertRaises(ValueError):p.finish(q,"lab_a",t,True,"not-a-hash")
 def test_unknown(self):
    self.assertEqual(p.reconcile_known({},None,{},"a"*40")["retry"],[])
 def test_identity(self):
    with self.assertRaises(ValueError):p.new(True,1,"a"*40)
 def test_pending_lease(self):
    q=self.q();p.claim(q,"lab_a");self.assertNotIn("lab_a",p.pending(q))
 def test_readonly(self):
    q=self.q();before=copy.deepcopy(q);p.inspect_queue(q);self.assertEqual(q,before);self.assertFalse(p.policy()["provider_dispatch"])
if __name__=="__main__":unittest.main()
