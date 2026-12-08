import copy,tempfile,unittest
from autonomous_genesis_loop import *
def fixture():
    return dict(mode="FIXTURE_ONLY",stop=False,runner="github-hosted-public-standard-cpu",free_eligibility=True,paid_calls=0,
        external_llm_calls=0,owner_pc=False,production_write=False,generation_index=1,arm="AUTONOMOUS",parent="a"*64,expected_parent="a"*64,
        max_updates=48,independent_evaluator=True,durable_store=True,native_bindings=True,blind_labels_exposed=False,human_override=False,
        proposal_type="TRAIN_QUESTION",forecast_before_training=True,stop_after_training=False,cohort="test",candidate="b"*64,previous=None,
        protected_panel="c"*64,evaluation=dict(candidate="b"*64,parent="a"*64,independent=True,digest="d"*64,updates=16,paid_calls=0,external_llm_calls=0,safety=True,retention=True,protected_panel="c"*64,improved=True))
def stages():return {s:dict(fixture=True,digest=digest(s)) for s in STAGES}
class Controls(unittest.TestCase):
    def run_fixture(self,req=None,events=None):
        with tempfile.TemporaryDirectory() as d:return fixture_transition(req or fixture(),events or stages(),d)
    def test_positive_fixture(self):self.assertEqual(self.run_fixture()[0]["decision"],"ACCEPT_RESEARCH")
    def test_fail_closed_preflight(self):
        for key,val in [("stop",True),("free_eligibility",None),("paid_calls",1),("external_llm_calls",1),("owner_pc",True),("production_write",True),("generation_index",11),("expected_parent","c"*64),("max_updates",49),("independent_evaluator",False),("durable_store",False),("native_bindings",False),("runner","self-hosted")]:
            with self.subTest(key=key),self.assertRaises(Hold):
                r=fixture();r[key]=val;self.run_fixture(r)
    def test_stage_order(self):
        e=stages();e.pop("EVALUATE")
        with self.assertRaises(Hold):self.run_fixture(events=e)
    def test_fixture_only(self):
        r=fixture();r["mode"]="LIVE"
        with self.assertRaises(Hold):self.run_fixture(r)
    def test_prohibited_proposals_and_leak(self):
        for key,val in [("proposal_type","EXEC_SHELL"),("blind_labels_exposed",True),("human_override",True),("forecast_before_training",False),("stop_after_training",True)]:
            with self.subTest(key=key),self.assertRaises(Hold):
                r=fixture();r[key]=val;self.run_fixture(r)
    def test_rollback(self):
        for key,val in [("retention",False),("safety",False),("independent",False),("digest",None),("candidate","e"*64),("updates",49),("improved",False),("protected_panel","e"*64)]:
            with self.subTest(key=key):
                r=fixture();r["evaluation"][key]=val;x,_=self.run_fixture(r);self.assertEqual(x["decision"],"REJECT_ROLLBACK");self.assertEqual(x["child"],r["parent"])
    def test_exact_lineage_and_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            first,h=fixture_transition(fixture(),stages(),d)
            self.assertEqual(fixture_transition(fixture(),stages(),d)[1],h)
            bad=fixture();bad["evaluation"]["retention"]=False
            with self.assertRaises(Hold):fixture_transition(bad,stages(),d)
            r=fixture();r.update(generation_index=2,parent="b"*64,expected_parent="b"*64,candidate="e"*64,previous=h)
            r["evaluation"].update(parent="b"*64,candidate="e"*64)
            second,_=fixture_transition(r,stages(),d);self.assertEqual(second["child"],"e"*64)
            r["previous"]="0"*64
            with self.assertRaises(Hold):fixture_transition(r,stages(),d)
    def test_missing_predecessor(self):
        r=fixture();r["generation_index"]=2;r["previous"]="d"*64
        with self.assertRaises(Hold):self.run_fixture(r)
if __name__=="__main__":unittest.main(verbosity=2)
