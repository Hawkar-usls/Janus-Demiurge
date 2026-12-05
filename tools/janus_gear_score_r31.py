"""R3.1 research history. No model promotion or live score.
The caller must obtain reports from reviewed, pinned GitHub Actions artifacts.
A hash chain detects edits against an independently retained head; it is not
a signature, durable storage or authorization to trust a new exam.
"""
import copy
import json
import sys
import unittest
from pathlib import Path
from fractions import Fraction
from janus_gear_score_r3 import SLOTS, sha, verify_hash, observation, dashboard

BASE_RECEIPT = "551817fcc08fc4ef596cd2ed0ae4ec8131af59eef4692d778bfbdffcf0c32f40"
BASE_SOURCE = {"repo":"Hawkar-usls/Janus-Demiurge","run":47553748254,
               "artifact":15946573364,"commit":"10abe6da2eb4149bdebd4231b20f630d4fdb2608"}
STATUSES = {"HISTORICAL", "REEXECUTED", "REJECTED_CANDIDATE"}

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def validate(report, expected):
    verify_hash(expected)
    require(report["schema"] == "janus.gs.r3.exam.v1", "SCHEMA")
    require(report["receipt_sha256"] == expected == sha({k:v for k,v in report.items()
            if k != "receipt_sha256"}), "REPORT_RECEIPT")
    require(report["production_changed"] is False, "PRODUCTION_SCOPE")
    cat, rows = report["catalog"], report["observations"]
    require(report["dashboard"] == dashboard(cat, rows), "DASHBOARD")
    for r in rows:
        e = cat["entries"][r["metric"]]
        require(r["status"] in STATUSES, "STATUS")
        legacy = r["score"]["exact"] if e["kind"] == "legacy_r1" else None
        require(r == observation(e,r["receipt"],r["bundle"],r["source"],
                r["correct"],r["total"],legacy,r["status"],r["extra"]), "OBSERVATION")
    return report

def append(history, report, expected, source):
    validate(report, expected)
    require(source == BASE_SOURCE if not history else source != BASE_SOURCE, "SOURCE")
    require(set(source) == set(BASE_SOURCE), "SOURCE_FIELDS")
    require(all(type(source[k]) is int and source[k] > 0 for k in ("run","artifact")), "SOURCE_IDS")
    require(isinstance(source["repo"],str) and "/" in source["repo"], "SOURCE_REPO")
    require(isinstance(source["commit"],str) and len(source["commit"]) == 40
            and all(c in "0123456789abcdef" for c in source["commit"]), "SOURCE_COMMIT")
    if not history:
        require(expected == BASE_RECEIPT, "BASE_PIN")
    else:
        verify_chain(history)
        require(report["catalog"] == history[0]["report"]["catalog"], "UNREVIEWED_CATALOG_REVISION")
        require(all(x["source"] != source and x["report"]["receipt_sha256"] != expected
                    for x in history), "REPLAY")
    event = {"index":len(history), "previous":history[-1]["hash"] if history else None,
             "source":copy.deepcopy(source), "report":copy.deepcopy(report)}
    return history + [{**event, "hash":sha(event)}]

def verify_chain(history, expected_head=None):
    require(bool(history), "EMPTY_HISTORY")
    previous = None
    seen_sources, seen_receipts = set(), set()
    for i, e in enumerate(history):
        require(e["index"] == i and e["previous"] == previous, "CHAIN_LINK")
        require(e["hash"] == sha({k:v for k,v in e.items() if k != "hash"}), "CHAIN_HASH")
        receipt = e["report"]["receipt_sha256"]
        require(receipt not in seen_receipts and sha(e["source"]) not in seen_sources, "REPLAY")
        seen_receipts.add(receipt); seen_sources.add(sha(e["source"]))
        validate(e["report"], receipt)
        require(e["report"]["catalog"] == history[0]["report"]["catalog"], "CATALOG_CHANGE")
        previous = e["hash"]
    require(history[0]["source"] == BASE_SOURCE and
            history[0]["report"]["receipt_sha256"] == BASE_RECEIPT, "BASE_PIN")
    if expected_head is not None:
        require(previous == expected_head, "HEAD_ANCHOR")
    return previous

def project(history):
    head = verify_chain(history)
    slots = {k:{"profiles":{}, "rejected":{}, "live_score":None} for k in SLOTS}
    for e in history:
        for r in e["report"]["observations"]:
            target = slots[r["owner"]]["rejected" if r["status"] == "REJECTED_CANDIDATE" else "profiles"]
            target.setdefault(r["suite"],[]).append({"event":e["index"],"metric":r["metric"],
                "score":r["score"],"bundle":r["bundle"],"status":r["status"],
                "correct":r["correct"],"total":r["total"],"receipt":r["receipt"]})
    for v in slots.values():
        v["status"] = ("RESEARCH_MEASURED" if v["profiles"] else
                       "REJECTED_ONLY" if v["rejected"] else "UNMEASURED")
    return {"schema":"janus.gs.r31.projection.v1", "head":head, "slots":slots,
            "registered":len(slots), "any_exam":sum(v["status"]!="UNMEASURED" for v in slots.values()),
            "research_measured":sum(v["status"]=="RESEARCH_MEASURED" for v in slots.values()),
            "rejected_only":sum(v["status"]=="REJECTED_ONLY" for v in slots.values()),
            "unmeasured":[k for k,v in slots.items() if v["status"]=="UNMEASURED"],
            "live_total":None,"global_cap":None}

class Tests(unittest.TestCase):
    report = None
    def setUp(self):
        self.h = append([],self.report,BASE_RECEIPT,BASE_SOURCE)
    def test_baseline_counts(self):
        p=project(self.h)
        self.assertEqual((p["registered"],p["any_exam"],p["research_measured"],p["rejected_only"],len(p["unmeasured"])),(60,19,14,5,41))
    def test_rejected(self):
        p=project(self.h)["slots"]["SUPREME"]
        self.assertEqual(p["status"],"REJECTED_ONLY")
        self.assertFalse(p["profiles"])
        self.assertTrue(p["rejected"])
    def test_zero_vs_unknown(self):
        p=project(self.h)["slots"]
        self.assertEqual(p["TACHYON"]["status"],"RESEARCH_MEASURED")
        self.assertEqual(p["FATHER"]["status"],"UNMEASURED")
    def test_no_live_credit(self):
        p=project(self.h)
        self.assertIsNone(p["live_total"])
        self.assertTrue(all(v["live_score"] is None for v in p["slots"].values()))
    def test_tamper(self):
        h=copy.deepcopy(self.h); h[0]["report"]["observations"][0]["correct"]=0
        with self.assertRaises(ValueError): verify_chain(h)
    def test_head_anchor(self):
        with self.assertRaises(ValueError): verify_chain(self.h,"a"*64)
    def test_replay(self):
        with self.assertRaises(ValueError): append(self.h,self.report,BASE_RECEIPT,{**BASE_SOURCE,"run":1})
    def test_wrong_pin(self):
        with self.assertRaises(ValueError): append([],self.report,"a"*64,BASE_SOURCE)
    def test_repeated_history(self):
        # Synthetic unit fixture only: no credit or published observation.
        r=copy.deepcopy(self.report); r["scope"]+=" TEST"
        r["receipt_sha256"]=sha({k:v for k,v in r.items() if k!="receipt_sha256"})
        h=append(self.h,r,r["receipt_sha256"],{**BASE_SOURCE,"run":1,"artifact":2})
        p=project(h)
        self.assertEqual(p["research_measured"],14)
        self.assertEqual(len(next(iter(p["slots"]["INT"]["profiles"].values()))),2)
        self.assertEqual(len(self.h),1)
    def test_invalid_status_even_rehashed(self):
        r=copy.deepcopy(self.report); r["observations"][0]["status"]="PROMOTED"
        r["receipt_sha256"]=sha({k:v for k,v in r.items() if k!="receipt_sha256"})
        with self.assertRaises(ValueError): validate(r,r["receipt_sha256"])

def main(report_path, out_dir):
    report=json.loads(Path(report_path).read_text())
    Tests.report=report
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    require(result.wasSuccessful(),"TEST_FAILURE")
    history=append([],report,BASE_RECEIPT,BASE_SOURCE)
    p=project(history)
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    (out/"history.json").write_text(json.dumps(history,indent=2,ensure_ascii=False))
    (out/"projection.json").write_text(json.dumps(p,indent=2,ensure_ascii=False))
    print("R31",json.dumps({k:v for k,v in p.items() if k!="slots"}),flush=True)

if __name__=="__main__":
    main(*sys.argv[1:])
