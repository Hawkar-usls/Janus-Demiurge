import copy, hashlib, hmac, unittest
from fractions import Fraction
from anarchy_r11_journal import canonical, digest
from anarchy_r19_predictive import advance
from tools.flow_r27_immune import step, ci_advice, Snapshot
from tools.flow_r26_exam import environment
from tools.flow_r2_flight import NAMES

KEYS = {"a": b"fixture-a", "b": b"fixture-b", "mirror": b"fixture-mirror"}
TRUST = {"a": "g1", "b": "g2", "mirror": "g1"}

def proof(source, raw):
    return hmac.new(KEYS[source], raw, hashlib.sha256).hexdigest()

def verify(source, raw, sig):
    return hmac.compare_digest(proof(source, raw), sig)

def env(source, organ, epoch, state, now=100):
    p = dict(source=source, organ=organ, epoch=str(epoch), state=state,
             observed_at=now, **{"class": "SYNTHETIC_ONLY"})
    return dict(payload=p, proof=proof(source, canonical(p).encode()))

def witnesses(epoch, state="FLOW", sources=("a", "b"), target=None):
    return {p: [env(s,p,epoch,state if p==target else "FLOW") for s in sources] for p in NAMES}

def checkpoint():
    def report(n, ts):
        r = dict(schema="janus.anarchy.public-witness.v1.6", observed_at=ts,
            collector_run=str(n), declared_count=1, organ_health_confirmed=0,
            native_admission=False, rows=[dict(repository="Hawkar-usls/TEST",
            organ_health="UNKNOWN", ci=[dict(run_id=1,status="completed",
            conclusion="failure",updated_at="2026-01-01T00:00:00Z")])])
        return dict(r,digest=digest(r))
    a=report(1,"2026-01-01T00:01:00Z")
    b=report(2,"2026-01-01T00:02:00Z")
    return advance(b,bootstrap=[a])

class ImmuneFlight(unittest.TestCase):
    def setUp(self):
        self.target=NAMES[0]
        self.obs=environment(42,"cold_start_good")[0][0]
    def run_step(self, ws, *, epoch=0, previous=None, cp=None, immune=True, cancelled=False):
        return step(previous if previous is not None else Snapshot(),epoch,ws,TRUST,verify,100,
            self.obs,[],80,0,56,[],checkpoint=cp,immune=immune,cancelled=cancelled)
    def test_ci_only_does_not_block(self):
        cp=checkpoint()
        self.assertEqual(ci_advice(cp)["forecasts"][0]["action"],"REQUEST_OBSERVATION")
        _,d0,r0=self.run_step(witnesses(0))
        _,d1,r1=self.run_step(witnesses(0),cp=cp)
        self.assertEqual(d0,d1); self.assertEqual(r0["restricted"],r1["restricted"])
        self.assertEqual(r1["ci"]["health"],"UNKNOWN")
    def test_checkpoint_tamper(self):
        cp=copy.deepcopy(checkpoint());cp["pending"][0]["p"]="1"
        with self.assertRaises(ValueError):ci_advice(cp)
    def test_verified_crisis(self):
        ws=witnesses(0,"CRITICAL",target=self.target)
        _,d,r=self.run_step(ws)
        self.assertIn(self.target,r["restricted"])
        self.assertTrue(d is None or d["provider"]!=self.target)
        self.assertFalse(r["authority"])
    def test_mirrors_not_independent(self):
        _,_,r=self.run_step(witnesses(0,"CRITICAL",("a","mirror"),self.target))
        self.assertEqual(r["semantic"][self.target]["state"],"UNKNOWN")
        self.assertEqual(r["restricted"],[])
    def test_conflicting_witness(self):
        ws=witnesses(0,"CRITICAL",target=self.target)
        ws[self.target][1]=env("b",self.target,0,"FLOW")
        _,_,r=self.run_step(ws)
        self.assertTrue(r["semantic"][self.target]["conflict"])
        self.assertEqual(r["restricted"],[])
    def test_replay_and_missing(self):
        ws=witnesses(0,"CRITICAL",target=self.target)
        s,_,_=self.run_step(ws)
        _,_,r=self.run_step(ws,epoch=1,previous=s)
        self.assertEqual(r["restricted"],[])
        self.assertEqual(r["semantic"][self.target]["state"],"UNKNOWN")
        _,_,r=self.run_step({p:[] for p in NAMES})
        self.assertEqual(r["restricted"],[])
    def test_bad_signature(self):
        ws=witnesses(0,"CRITICAL",target=self.target)
        ws[self.target][1]["proof"]="invalid"
        _,_,r=self.run_step(ws)
        self.assertEqual(r["restricted"],[])
    def test_cancel_and_claim_boundary(self):
        _,d,r=self.run_step(witnesses(0),cancelled=True)
        self.assertIsNone(d);self.assertEqual(r["home"],"HOLD")
        self.assertEqual(r["gs_delta"],0);self.assertEqual(r["paid_calls"],0)
        self.assertFalse(r["native_admission"])
