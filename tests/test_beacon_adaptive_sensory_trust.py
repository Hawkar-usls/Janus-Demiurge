import unittest
from tools.beacon_adaptive_sensory_trust import profile,evaluate
from tools.beacon_external_receiver import LINES
from tools.beacon_sensory_feedback import SEED
from test_beacon_sensory_feedback import row,iso
from test_beacon_sensory_metacognition import unknown,make

L=LINES[0]
def key(i):return f"00000000-0000-0000-0000-{i:012d}"
def good(i,t,run,completion=None):
    c=t-100 if completion is None else completion
    r=row(key(i),t,t,c)
    r["observation"]["lines"][L]["run_id"]=run
    r["crosscheck"][L]["run_id"]=run
    return r
def lost(i,t):
    r=unknown(key(i))
    x=r["observation"];x["observed_at_utc"]=x["source_completed_at"]=x["scheduled_for"]=iso(t)
    return r
def baseline():
    return {key(1):good(1,103000,1),key(2):lost(2,104000),key(3):lost(3,105000)}

class AdaptiveTrust(unittest.TestCase):
    def test_empty_and_seed(self):
        self.assertEqual(profile({},L)["state"],"INSUFFICIENT_EVIDENCE")
        self.assertEqual(profile({SEED:good(1,103000,1)},L)["delivered_non_seed"],0)
    def test_degradation_not_failure(self):
        q=profile(baseline(),L)
        self.assertEqual(q["state"],"DEGRADED")
        self.assertIsNone(q["organ_health_probability"])
    def test_repeats_never_recover(self):
        r=baseline()
        for i in range(4,24):r[key(i)]=good(i,105000+i*100,1,102900)
        q=profile(r,L)
        self.assertEqual(q["state"],"DEGRADED")
        self.assertEqual(q["duplicate_confirmations"],20)
    def test_distinct_advancing_recovery(self):
        r=baseline()
        for i in range(4,7):r[key(i)]=good(i,106000+i*100,i)
        q=profile(r,L)
        self.assertEqual(q["state"],"RECOVERY_CANDIDATE")
        self.assertEqual(q["recovery_run_ids"],[4,5,6])
        self.assertIsNone(q["source_independence"])
    def test_stale_distinct_and_uncorroborated(self):
        r=baseline();r[key(4)]=good(4,106000,4,102800)
        r[key(5)]=good(5,107000,5)
        r[key(5)]["crosscheck"][L]={"status":"UNCORROBORATED_NO_LABEL"}
        q=profile(r,L)
        self.assertEqual(q["state"],"DEGRADED")
        self.assertEqual(q["nonadvancing_completions"],1)
    def test_conflict_latched(self):
        r=baseline();r[key(4)]=good(4,106000,1,102901)
        for i in range(5,10):r[key(i)]=good(i,107000+i*100,i)
        q=profile(r,L)
        self.assertEqual(q["state"],"CONFLICT_HOLD")
        self.assertEqual(len(q["conflicts"]),1)
    def test_new_loss_resets_recovery(self):
        r=baseline();r[key(4)]=good(4,106000,4)
        r[key(5)]=lost(5,107000);r[key(6)]=lost(6,108000)
        r[key(7)]=good(7,109000,7)
        q=profile(r,L)
        self.assertEqual(q["state"],"RECOVERING");self.assertEqual(q["recovery_run_ids"],[7])
    def test_no_authority_and_determinism(self):
        b=make(baseline());before=dict(b)
        q=evaluate(b,"a"*40)
        self.assertEqual(q,evaluate(b,"a"*40));self.assertEqual(b,before)
        self.assertFalse(q["learning_authorized"]);self.assertFalse(q["authority"])
        print("R28E_DISTINCT_RECOVERY_IMMUNITY_PASS",flush=True)

    def test_backfill_after_loss_not_recovery(self):
        r=baseline()
        r[key(4)]=good(4,106000,4,104900)
        q=profile(r,L)
        self.assertEqual(q["state"],"DEGRADED")
        self.assertEqual(q["recovery_run_ids"],[])
        self.assertEqual(q["nonadvancing_completions"],1)
