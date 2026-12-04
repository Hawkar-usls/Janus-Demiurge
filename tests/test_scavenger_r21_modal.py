import unittest,tempfile,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tools.scavenger_r21_atlas import QuotaLedger,Hold,choose,atlas_diff
from tools.modal_rowan_compute import estimate,plan,numbers
from decimal import Decimal

class AtlasTest(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup)
        self.q=QuotaLedger(Path(t.name)/"quota.sqlite")
        self.q.observe("or/account/day",2,10,20,30,"a"*64,reviewed=True)
        self.q.observe("or/model/min",1,10,20,30,"b"*64,reviewed=True)
    def route(self,**kw):
        r=dict(provider="openrouter",route="or/model",owner_authorized=True,terms_reviewed=True,nonbillable_verified=True,utility_reviewed=True,paid_fallback=False,terms_until=20,terms_evidence="c"*64,utility=.5,costs={"or/account/day":1});r.update(kw);return r
    def test_source_atlas(self):
        a=json.loads(Path("protocol/SCAVENGER_RESOURCE_ATLAS_R21.json").read_text())
        self.assertEqual(len(a["groups"]),26)
        self.assertEqual(sum(len(g["rows"]) for g in a["groups"]),173)
        self.assertTrue(all(not r["verified"] for g in a["groups"] for r in g["rows"]))
        self.assertEqual(next(g for g in a["groups"] if g["name"]=="Groq")["status"],"EXCLUDED_BY_OWNER")
    def test_shared_across_models(self):
        self.q.reserve("a",{"or/account/day":1},11);self.q.reserve("b",{"or/account/day":1},11)
        with self.assertRaises(Hold):self.q.reserve("c",{"or/account/day":1},11)
    def test_atomic_multi_bucket(self):
        with self.assertRaises(Hold):self.q.reserve("a",{"or/account/day":1,"or/model/min":2},11)
        self.assertEqual(self.q.inspect("or/account/day",11)["remaining"],2)
    def test_duplicate(self):
        self.q.reserve("a",{"or/account/day":1},11)
        with self.assertRaises(Hold):self.q.reserve("a",{"or/account/day":1},11)
    def test_stale_no_refill(self):
        with self.assertRaises(Hold):self.q.reserve("a",{"or/account/day":1},30)
        self.assertIsNone(self.q.inspect("or/account/day",30)["remaining"])
    def test_same_cycle_never_refills(self):
        self.q.reserve("a",{"or/account/day":1},11)
        self.q.observe("or/account/day",5,12,25,30,"d"*64,reviewed=True)
        self.assertEqual(self.q.inspect("or/account/day",12)["remaining"],1)
    def test_new_cycle_verified(self):
        self.q.observe("or/account/day",5,30,40,50,"d"*64,reviewed=True)
        self.assertEqual(self.q.inspect("or/account/day",31)["remaining"],5)
    def test_unreviewed(self):
        with self.assertRaises(Hold):self.q.observe("x",1,10,20,30,"a"*64)
    def test_concurrent(self):
        def work(i):
            try:self.q.reserve(str(i),{"or/account/day":1},11);return True
            except Hold:return False
        with ThreadPoolExecutor(max_workers=6) as p:self.assertEqual(sum(p.map(work,range(8))),2)
    def test_local(self):
        self.assertEqual(choose([],self.q,11,baseline_pass=True,public_input=True)["status"],"LOCAL_SUFFICIENT")
    def test_refuse_paid_and_groq(self):
        routes=[self.route(paid_fallback=True),self.route(provider="Groq"),self.route(terms_until=11),self.route(nonbillable_verified=False)]
        self.assertEqual(choose(routes,self.q,11,baseline_pass=False,public_input=True)["status"],"HIBERNATE_REVIEW")
    def test_private(self):
        self.assertEqual(choose([self.route()],self.q,11,baseline_pass=False,public_input=False)["status"],"HOLD_PRIVATE")
    def test_plan_only(self):
        self.assertFalse(choose([self.route()],self.q,11,baseline_pass=False,public_input=True)["execution_authority"])
    def test_diff(self):
        a={"groups":[{"name":"x","rows":[{"label":"a","url":"https://example.org"}]}]}
        b={"groups":[{"name":"x","rows":[{"label":"a","url":"https://example.org","reported_rpd":"2"},{"label":"b","url":"https://example.org"}]}]}
        self.assertEqual(atlas_diff(a,b)["changed"],[("x","a")])
        self.assertEqual(atlas_diff(a,b)["added"],[("x","b")])
class ModalTest(unittest.TestCase):
    def test_quote(self):
        self.assertEqual(estimate("T4",300,1,4),Decimal("0.05159400"))
    def test_compatible_cheapest(self):
        self.assertEqual(plan(["A10","L4"],300,1,4)["gpu"],"L4")
    def test_default_hold(self):
        self.assertEqual(plan(["T4"],300,1,4)["status"],"HOLD_CREDIT_OR_SPEND_LIMIT")
    def test_positive_spend_limit_hold(self):
        self.assertEqual(plan(["T4"],300,1,4,remaining_credit=1,spend_limit=1,verified=True)["status"],"HOLD_CREDIT_OR_SPEND_LIMIT")
    def test_review_never_execution(self):
        p=plan(["T4"],300,1,4,remaining_credit=1,spend_limit=0,verified=True)
        self.assertEqual(p["status"],"REVIEW_PLAN_ONLY");self.assertFalse(p["execution_authority"])
    def test_low_credit_hold(self):
        self.assertEqual(plan(["T4"],300,1,4,remaining_credit=".01",spend_limit=0,verified=True)["status"],"HOLD_CREDIT_OR_SPEND_LIMIT")
    def test_numbers(self):
        self.assertEqual(numbers({"GPU":Decimal(".04"),"secret":"hidden"}),{"GPU":"0.04"})
if __name__=="__main__":unittest.main()
