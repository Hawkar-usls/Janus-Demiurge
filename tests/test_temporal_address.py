import unittest,tempfile,json
from pathlib import Path
from janus_model.extensions import temporal_address as t
A="a"*64;B="b"*64;C="c"*64;D="d"*64
def state(parents=(),checkpoint=A,evidence=B,outcome="SUCCESS"):
    return {"parents":list(parents),"checkpoint_sha256":checkpoint,"evidence_sha256":evidence,"outcome":outcome}
class Temporal(unittest.TestCase):
 def setUp(self):
    self.l=t.Ledger();self.a=self.l.append("GENESIS","root",state())["id"]
 def test_unbounded_decimal_representation(self):
    self.assertEqual(t.display("2026"),"02026")
    self.assertEqual(t.increment("9"*5000),"1"+"0"*5000)
    self.assertEqual(t.display("123456",5),"123456")
    self.assertEqual(t.maximum(["99","100"]),"100")
 def test_canonical_epoch(self):
    for v in ("00","01","-1","1.0","1e9",1):
        with self.assertRaises(ValueError):t.epoch(v)
 def test_restore_preserves_future(self):
    b=self.l.append("ADVANCE","next",state([self.a],C))["id"]
    f=self.l.append("FORK","restore",state([self.a]))["id"]
    self.assertIn(b,self.l.states);self.assertEqual(self.l.states[f]["epoch"],"1")
    self.assertNotEqual(self.l.states[f]["branch"],self.l.states[b]["branch"])
 def test_branch_advance_guard(self):
    self.l.append("ADVANCE","next",state([self.a],C))
    with self.assertRaisesRegex(ValueError,"USE_FORK"):self.l.append("ADVANCE","second",state([self.a],D))
 def test_fork_checkpoint_guard(self):
    with self.assertRaisesRegex(ValueError,"RESTORE_BINDING"):self.l.append("FORK","bad",state([self.a],C))
 def test_experience_union(self):
    b=self.l.append("ADVANCE","b",state([self.a],C))["id"]
    f=self.l.append("FORK","f",state([self.a],A,D,"FAILURE"))["id"]
    m=self.l.append("MERGE","m",state(sorted([b,f]),C))["id"]
    self.assertEqual(set(self.l.experience(m)),{self.a,b,f,m});self.assertEqual(self.l.states[m]["fusion"],"EVIDENCE_UNION_ONLY")
    self.assertEqual(self.l.states[m]["epoch"],"2")
 def test_no_fake_weight_fusion(self):
    b=self.l.append("ADVANCE","b",state([self.a],C))["id"];f=self.l.append("FORK","f",state([self.a]))["id"]
    with self.assertRaisesRegex(ValueError,"MERGE_CHECKPOINT"):self.l.append("MERGE","m",state(sorted([b,f]),D))
 def test_forecast_then_observation(self):
    f=self.l.append("FORECAST","prediction",{"anchor":self.a,"target":"future","predicted_sha256":C,"confidence_ppm":700000})["id"]
    self.assertNotIn(f,self.l.states)
    s=self.l.append("ADVANCE","future",state([self.a],A,C))["id"]
    r=self.l.append("RESOLVE","resolution",{"forecast":f,"observed_state":s})
    self.assertEqual(r["value"]["status"],"MATCH")
    with self.assertRaises(ValueError):self.l.append("RESOLVE","again",{"forecast":f,"observed_state":s})
 def test_forecast_miss_retained(self):
    f=self.l.append("FORECAST","prediction",{"anchor":self.a,"target":"future","predicted_sha256":D,"confidence_ppm":700000})["id"]
    s=self.l.append("ADVANCE","future",state([self.a],A,C))["id"]
    r=self.l.append("RESOLVE","resolution",{"forecast":f,"observed_state":s})
    self.assertEqual(r["value"]["status"],"MISS");self.assertIn(f,self.l.forecasts)
 def test_no_postdiction(self):
    with self.assertRaisesRegex(ValueError,"ALREADY"):self.l.append("FORECAST","late",{"anchor":self.a,"target":"root","predicted_sha256":C,"confidence_ppm":1})
 def test_idempotence_and_conflict(self):
    self.assertEqual(self.l.append("GENESIS","root",state())["id"],self.a)
    self.assertEqual(len(self.l.events),1)
    with self.assertRaisesRegex(ValueError,"REPLAY_CONFLICT"):self.l.append("GENESIS","root",state(checkpoint=C))
 def test_independent_order(self):
    other=t.Ledger(self.l.events)
    a=self.l.append("FORK","left",state([self.a]))["id"]
    self.l.append("FORK","right",state([self.a]))
    other.append("FORK","right",state([self.a]));self.assertEqual(other.append("FORK","left",state([self.a]))["id"],a)
    self.assertNotEqual(other.tip,self.l.tip)
 def test_disk_cas_and_reopen(self):
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/"ledger.json";r=t.append_file(p,None,"GENESIS","root",state())
        self.assertEqual(t.load(p,r["sha256"]).states[r["id"]]["epoch"],"0")
        with self.assertRaisesRegex(ValueError,"CAS_STALE"):t.append_file(p,None,"FORK","x",state([r["id"]]))
        q=t.append_file(p,r["sha256"],"ADVANCE","x",state([r["id"]]))
        self.assertEqual(t.load(p,q["sha256"]).experience(q["id"]),sorted([r["id"],q["id"]]))
 def test_tamper(self):
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/"ledger.json";r=t.append_file(p,None,"GENESIS","root",state())
        x=json.loads(p.read_bytes());x["events"][0]["value"]["epoch"]="42";p.write_bytes(t.canonical(x))
        with self.assertRaises(ValueError):t.load(p,r["sha256"])
 def test_duplicate_serialized_event(self):
    with self.assertRaisesRegex(ValueError,"REPLAY"):t.Ledger([self.l.events[0],self.l.events[0]])
 def test_return_detached(self):
    r=self.l.append("GENESIS","root",state());r["value"]["epoch"]="9"
    self.assertEqual(self.l.states[self.a]["epoch"],"0")
 def test_missing_parent(self):
    with self.assertRaisesRegex(ValueError,"PARENT_UNKNOWN"):self.l.append("ADVANCE","missing",state([D]))
 def test_receipt_binding(self):
    r=t.seal({"schema":"janus.native.training-continuity.receipt.v1","manifest_sha256":A,"payload_sha256":B,"identity_sha256":C,"trace_sha256":D,"step":3,"target":8,"promotion_authority":False})
    self.assertEqual(t.checkpoint_reference(r,r["sha256"])["checkpoint_sha256"],A)
    with self.assertRaises(ValueError):t.checkpoint_reference(r,D)
if __name__=="__main__":unittest.main()
