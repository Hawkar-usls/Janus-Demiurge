import json
import unittest
from tools.beacon_sensory_metacognition import summarize,diagnose
from tools.beacon_atomic_cas import FILES
from tools.beacon_external_receiver import LINES,seal
from tools.beacon_sensory_feedback import initial,advance,SEED
from test_beacon_sensory_feedback import base,row,receiver
from test_beacon_atomic_cas import empty

KEY="00000000-0000-0000-0000-000000000101"
LINE=LINES[0]
def make(rows):
    s=receiver(rows)
    f,fr=advance(initial(base()),s,111000)
    _,r,_,_=empty()
    r.update(state_sha256=s["sha256"],accepted=len(rows))
    return dict(zip(FILES,[json.dumps(x).encode() for x in (s,r,f,fr)]))
def unknown(k):
    rec=row(k,103000,102000,102800)
    rec["observation"]["coverage"]={"pages":0,"records":0,"api_status":"UNAVAILABLE"}
    rec["observation"]["lines"]={line:{"status":"UNKNOWN"} for line in LINES}
    rec["crosscheck"]={line:{"status":"UNKNOWN_NO_LABEL"} for line in LINES}
    return rec

class Metacognition(unittest.TestCase):
    def test_zero_denominator_is_unknown(self):
        t=diagnose(make({}),"a"*40)
        self.assertIsNone(t["received_sample"]["lines"][LINE]["informative_among_received"]["value"])
        self.assertIsNone(t["organ_health_probability"])
        self.assertIsNone(t["scheduled_slot_availability"])
    def test_unknown_not_failure_or_learning(self):
        t=diagnose(make({KEY:unknown(KEY)}),"a"*40)
        self.assertEqual(t["received_sample"]["all_unknown"],1)
        self.assertEqual(t["received_sample"]["lines"][LINE]["unknown"],1)
        self.assertIsNone(t["received_sample"]["lines"][LINE]["corroborated_among_informative"]["value"])
        self.assertEqual(t["learning"][LINE]["updates"],0)
    def test_duplicate_run_not_distinct_knowledge(self):
        other="00000000-0000-0000-0000-000000000102"
        t=diagnose(make({KEY:row(KEY,103000,102000,102800),other:row(other,106600,105600,102800)}),"a"*40)
        v=t["received_sample"]["lines"][LINE]
        self.assertEqual((v["corroborated"],v["distinct_completed_run_ids"]),(2,1))
        self.assertEqual(t["learning"][LINE]["updates"],1)
        self.assertIsNone(t["transport_attestation"])
    def test_seed_separation(self):
        t=diagnose(make({SEED:row(SEED,103000,102000,102800),KEY:unknown(KEY)}),"a"*40)
        self.assertEqual(t["received_sample"]["received"],2)
        self.assertEqual(t["non_seed_sample"]["received"],1)
        self.assertEqual(t["non_seed_sample"]["all_unknown"],1)
    def test_forged_unknown_crosscheck(self):
        rec=unknown(KEY)
        rec["crosscheck"][LINE]=row(KEY,103000,102000,102800)["crosscheck"][LINE]
        with self.assertRaisesRegex(ValueError,"UNKNOWN_BINDING"):summarize({KEY:rec})
    def test_resealed_learning_origin(self):
        b=make({KEY:row(KEY,103000,102000,102800)})
        f=json.loads(b["feedback-state.json"]);r=json.loads(b["feedback-report.json"])
        f["lines"][LINE]["updates"][0]["importer_receipt_sha256"]="f"*64
        f=seal({k:v for k,v in f.items() if k!="sha256"});r["state_sha256"]=f["sha256"]
        b["feedback-state.json"]=json.dumps(f).encode();b["feedback-report.json"]=json.dumps(r).encode()
        with self.assertRaisesRegex(ValueError,"LEARNING_ORIGIN"):diagnose(b,"a"*40)
    def test_read_only_and_deterministic(self):
        b=make({KEY:row(KEY,103000,102000,102800)})
        before=dict(b);t=diagnose(b,"a"*40)
        self.assertEqual(t,diagnose(b,"a"*40));self.assertEqual(b,before)
        self.assertFalse(t["authority"]);self.assertFalse(t["learning_authorized"])
        print("R28D_METACOGNITION_READ_ONLY_PASS",flush=True)
