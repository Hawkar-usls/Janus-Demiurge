import unittest
from janus_model.extensions import evolution_scheduler as s
I="a"*64
class Scheduler(unittest.TestCase):
    def test_first_and_terminal(self):
        a,d=s.decide(None,{"xEXAM.json":"b"*40},I,10000)
        self.assertTrue(d["audit"])
        b,e=s.decide(a,{"xEXAM.json":"b"*40},I,11000,{"run":a["attempts"][I]["run"],"status":"HOLD_SELECTIVE_GATE"})
        self.assertFalse(e["audit"]);self.assertEqual(e["reason"],"TERMINAL_ALREADY_EVALUATED")
    def test_new_identity(self):
        a,d=s.decide(None,{},I,10000)
        b,e=s.decide(a,{},"c"*64,11000)
        self.assertTrue(e["audit"])
    def test_retry_limit(self):
        a,d=s.decide(None,{},I,10000)
        b,e=s.decide(a,{},I,11000);self.assertFalse(e["audit"])
        c,f=s.decide(b,{},I,14000);self.assertTrue(f["audit"])
        z,g=s.decide(c,{},I,18000);self.assertFalse(g["audit"])
    def test_burst_and_unknown(self):
        a,d=s.decide(None,{},I,10000)
        b,e=s.decide(a,{str(i)+"EXAM.json":"b"*40 for i in range(4)},I,11000)
        self.assertEqual(e["interval_seconds"],900);self.assertEqual(e["unclassified_backlog"],4)
        self.assertFalse(e["audit"])
    def test_no_loss_of_disappearing_records(self):
        a,d=s.decide(None,{"xEXAM.json":"b"*40},I,10000)
        b,e=s.decide(a,{},I,11000)
        self.assertEqual(b["pending"]["xEXAM.json"]["status"],"SOURCE_NOT_CURRENTLY_VISIBLE")
    def test_corrupt_state(self):
        a,d=s.decide(None,{},I,10000);a["next_due"]=0
        with self.assertRaises(ValueError):s.decide(a,{},I,11000)
    def test_idle_expansion(self):
        a,d=s.decide(None,{},I,10000)
        b,e=s.decide(a,{},I,15000,{"run":a["attempts"][I]["run"],"status":"HOLD_SELECTIVE_GATE"})
        c,f=s.decide(b,{},I,20000)
        self.assertGreaterEqual(f["interval_seconds"],e["interval_seconds"])
if __name__=="__main__":unittest.main()
