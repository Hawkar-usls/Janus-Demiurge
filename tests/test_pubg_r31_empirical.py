import unittest,tempfile,json,datetime as dt
from pathlib import Path
from tools.pubg_r31_empirical import validate_row,read_corpus,split,evaluate
def row(i):
    day=(dt.date(2026,10,1)+dt.timedelta(days=i//10)).isoformat()
    return {"match_key":f"{i:064x}","match_sha256":"a"*64,"telemetry_sha256":"b"*64,"match_day":day,"mode":"squad","events":500,"timestamp_reversals":0,"cohorts":{k:{"eligible_slots":30,"covered_slots":30,"observed_minutes":100,"vector":v} for k,v in (("user",[.8,.7,1.1]),("user_ai",[.2,.3,.4]))}}
class Exam(unittest.TestCase):
    def test_schema(self):self.assertEqual(validate_row(row(0)),row(0))
    def test_no_personal_fields(self):
        r=row(0);r["accountId"]="synthetic"
        with self.assertRaises(ValueError):validate_row(r)
    def test_small_group(self):
        r=row(0);r["cohorts"]["user"]["covered_slots"]=9
        with self.assertRaises(ValueError):validate_row(r)
    def test_missing(self):self.assertEqual(evaluate([row(i) for i in range(99)])["status"],"HOLD_CORPUS_OR_TEMPORAL_COVERAGE")
    def test_split(self):
        a,b,c=split([row(i) for i in range(100)])
        self.assertEqual((len(a),len(b)),(70,30));self.assertLess(max(r["match_day"] for r in a),min(r["match_day"] for r in b))
    def test_exam(self):
        r=evaluate([row(i) for i in range(100)])
        self.assertEqual(r["counts"]["correct"],60);self.assertEqual(r["baseline_correct"],30);self.assertFalse(r["home_admission"])
    def test_duplicate_match(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)
            for i in (1,2):
                d=f"2026-10-0{i}"
                (p/(d+".json")).write_text(json.dumps({"schema":"pubg.r31.batch.v1","collection_day":d,"sample_key":str(i)*64,"rows":[row(0)]}))
            with self.assertRaises(ValueError):read_corpus(p)
    def test_empty(self):
        with tempfile.TemporaryDirectory() as t:self.assertEqual(read_corpus(Path(t)),([],[]))
