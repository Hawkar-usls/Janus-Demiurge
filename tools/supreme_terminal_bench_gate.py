"""SUPREME external benchmark evidence gate. No provider calls or task execution."""
import json
import math
import sys
import unittest

REFERENCE = 71.2
REQUIRED = ("manifest_sha256", "harness_sha256", "candidate_sha256", "scoring_sha256", "receipt_sha256")
MODES = {"native", "composite", "external_teacher"}

def evaluate(receipt):
    """Gate descriptive pilot scores; never grant official status or GS."""
    if not isinstance(receipt, dict):
        raise ValueError("receipt must be an object")
    if receipt.get("benchmark") != "Terminal-Bench" or receipt.get("version") != "4.1":
        raise ValueError("wrong benchmark/version")
    if receipt.get("mode") not in MODES:
        raise ValueError("explicit agent mode required")
    if receipt.get("paid_usd") != 0 or receipt.get("paid_usd") is False:
        raise ValueError("paid or unknown cost prohibited")
    if receipt.get("runner") != "github-hosted-public":
        raise ValueError("unsupported runner")
    for field in REQUIRED:
        value = receipt.get(field)
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("missing/invalid " + field)
    if receipt.get("training_overlap") is not False:
        raise ValueError("test contamination unresolved")
    tasks = receipt.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("no task evidence")
    ids = set()
    passed = 0
    for task in tasks:
        if not isinstance(task, dict) or not isinstance(task.get("id"), str) or not task["id"] or task["id"] in ids:
            raise ValueError("missing/duplicate task")
        ids.add(task["id"])
        if task.get("status") not in ("PASS", "FAIL", "UNKNOWN"):
            raise ValueError("invalid task status")
        if task["status"] == "UNKNOWN":
            raise ValueError("incomplete assessment")
        passed += task["status"] == "PASS"
    n = len(tasks)
    p = passed / n
    z = 1.96
    center = (p + z*z/(2*n))/(1+z*z/n)
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return {"status":"PILOT_ONLY__EXTERNAL_PARITY_HOLD", "mode":receipt["mode"],
            "passed":passed, "total":n, "pilot_percent":100*p,
            "wilson95_percent":[100*(center-half),100*(center+half)],
            "external_reference_percent":REFERENCE, "official_score":None,
            "official_rank":None, "gs_delta":0,
            "evidence_authentication":"NOT_PERFORMED__DIGEST_SYNTAX_ONLY"}

class GateTests(unittest.TestCase):
    def fixture(self):
        return dict(benchmark="Terminal-Bench",version="4.1",mode="native",paid_usd=0,
                    runner="github-hosted-public",training_overlap=False,
                    tasks=[{"id":"synthetic-a","status":"PASS"},{"id":"synthetic-b","status":"FAIL"}],
                    **{key:"a"*64 for key in REQUIRED})
    def test_pilot(self):
        result=evaluate(self.fixture())
        self.assertEqual(result["pilot_percent"],50)
        self.assertIsNone(result["official_score"])
        self.assertEqual(result["gs_delta"],0)
    def test_rejections(self):
        for change in ({"paid_usd":1},{"paid_usd":None},{"training_overlap":None},
                       {"runner":"local"},{"manifest_sha256":"fake"},{"mode":"unknown"},
                       {"tasks":[{"id":"a","status":"UNKNOWN"}]},
                       {"tasks":[{"id":"a","status":"PASS"},{"id":"a","status":"PASS"}]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                evaluate(dict(self.fixture(),**change))
    def test_no_self_promotion(self):
        self.assertIsNone(evaluate(dict(self.fixture(),official=True))["official_rank"])

if __name__ == "__main__":
    if len(sys.argv)==2 and sys.argv[1]!="--self-test":
        with open(sys.argv[1], encoding="utf-8") as f:
            print(json.dumps(evaluate(json.load(f)),indent=2))
    else:
        unittest.main(argv=[sys.argv[0]])
