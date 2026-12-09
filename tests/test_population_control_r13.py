import copy,json,pathlib,sys,unittest
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research/ancestral"))
from population_control_r13 import *
class TestPopulation(unittest.TestCase):
    def setUp(self):
        self.obs=json.loads((ROOT/"research/ancestral/population_observations_r13.json").read_bytes())
        self.s=new_registry(self.obs)
    def test_budget_and_identity(self):
        s,t=plan(self.s,1000,sha(self.s))
        self.assertEqual(len(t),2)
        self.assertEqual(len({x["agent_id"] for x in t}),2)
        self.assertTrue(all(not x["dispatch_allowed"] for x in t))
        s2,t2=plan(s,1001,sha(s))
        self.assertEqual(t2,[])
        self.assertEqual(self.s["epoch"],0)
    def test_fair_rotation(self):
        s,t=plan(self.s,1000,sha(self.s))
        first={x["agent_id"] for x in t}
        for task in t:s=cancel_plan(s,task["task_id"],sha(s))
        s,t2=plan(s,1001,sha(s))
        self.assertTrue({x["agent_id"] for x in t2}-first)
    def test_expired_hold(self):
        s,t=plan(self.s,1000,sha(self.s))
        s,t2=plan(s,1900,sha(s))
        self.assertEqual(t2,[])
        self.assertEqual(sum(x["state"]=="HOLD_EXPIRED_UNRECONCILED" for x in s["agents"].values()),2)
    def test_stale_parent(self):
        with self.assertRaisesRegex(ValueError,"stale state"):plan(self.s,1000,"0"*64)
    def test_over_budget(self):
        with self.assertRaisesRegex(ValueError,"budget"):plan(self.s,1000,sha(self.s),3)
    def test_wrong_route(self):
        o=copy.deepcopy(self.obs);o["agents"][0]["repo"]="other/repo"
        with self.assertRaisesRegex(ValueError,"wrong route"):new_registry(o)
    def test_duplicate_identity(self):
        o=copy.deepcopy(self.obs);o["agents"][1]["agent_id"]=o["agents"][0]["agent_id"]
        with self.assertRaisesRegex(ValueError,"identity"):new_registry(o)
    def test_cancel_replay(self):
        s,t=plan(self.s,1000,sha(self.s));tid=t[0]["task_id"]
        s=cancel_plan(s,tid,sha(s))
        with self.assertRaisesRegex(ValueError,"replayed"):cancel_plan(s,tid,sha(s))
    def test_false_result_refused(self):
        s,t=plan(self.s,1000,sha(self.s))
        with self.assertRaisesRegex(ValueError,"HOLD_NO_AUTHENTICATED_DISPATCH"):
            admit_result(s,{"task_id":t[0]["task_id"],"status":"PASS"},sha(s))
    def test_cache_is_not_live_presence(self):
        self.assertTrue(all(a["live_presence"]=="UNKNOWN" for a in self.s["agents"].values()))
    def test_missing_genome_not_invented(self):
        self.assertEqual(sum(a["observation"]["genome_sha256"] is None for a in self.s["agents"].values()),2)
    def test_scientific_ceiling(self):
        s,t=plan(self.s,1000,sha(self.s))
        self.assertTrue(all(x["p_vs_np"]=="OPEN" and x["authority_delta"]==0 for x in t))
if __name__=="__main__":unittest.main()
