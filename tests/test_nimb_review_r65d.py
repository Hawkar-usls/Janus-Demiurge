"""R6 Git custody and routing contract tests; no model training."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from janus_model.extensions import temporal_address as t
from tools import nimb_r65d_continuation as c
from tools import nimb_review_admission as a

def git(*args):
    return subprocess.check_output(["git", *args], stderr=subprocess.PIPE).decode().strip()

class R65DContinuation(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        old=os.getcwd()
        self.addCleanup(os.chdir,old)
        root=Path(temp.name)
        git("init","--bare",str(root/"remote.git"))
        git("init","-b","main",str(root/"work"))
        os.chdir(root/"work")
        git("config","user.name","CI")
        git("config","user.email","ci@example.invalid")
        git("remote","add","origin",str(root/"remote.git"))
        checkpoint=Path(c.CHECKPOINT)
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"custody fixture, not model weights")
        parent=c.sha_bytes(checkpoint.read_bytes())
        state=Path(c.STATE)
        state.parent.mkdir(parents=True)
        state.write_text(json.dumps({"checkpoint_sha256":parent}))
        git("add",".")
        git("commit","-m","source")
        self.base=git("rev-parse","HEAD")
        v={"schema":c.SCHEMA,"run":"123","attempt":"1","parent":parent,
           "corpus":"a"*64,"native_plan_sha256":"b"*64,"state_sha256":c.sha_bytes(state.read_bytes()),
           "evaluation_contract_sha256":"c"*64,"r3a":"d"*64,
           "corpus_bytes":{name:"e"*64 for name in c.CORPUS},
           "r65c_pairs":["1"*64,"2"*64,"3"*64],"previous":None,
           "slot":1,"steps":12,"lr":c.LR,"reason":"LOWER_DOSE_AFTER_MEASURED_ANCHOR_REGRESSION",
           "neutral_zone":None,"positive_research_witness":None,
           "authority":False,"promotion_authority":False}
        self.v=t.seal(v)
        self.path=c.ROOT/parent/"slot-1/reservation.json"
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(t.canonical(self.v)+b"\n")
        git("add",str(self.path));git("commit","-m","reservation")
        self.merge=git("rev-parse","HEAD")
        git("push","origin","main")
        self.row={"ref":"refs/heads/janus/nimb-review/native-reservation/123-1",
                  "source_sha":self.base,"proposal_sha":self.merge,"tree_sha":git("rev-parse","HEAD^{tree}"),
                  "run":"123","attempt":"1"}
        self.review={"pr":"17","proposal":self.merge,"merge":self.merge,"main":self.merge}
        self.plan={"run":"124","attempt":"1","parent":parent,"corpus":"a"*64}
    def reseal(self,v,**changes):
        return t.seal({**{k:x for k,x in v.items() if k!="sha256"},**changes})
    def test_exact_review_lane(self):
        self.assertEqual(a.validate(self.row,self.merge),{str(self.path)})
        self.assertEqual(c.verify_git_reservation(self.row,self.merge,str(self.path)),self.v)
    def test_legacy_and_unauthorized_reservation_hold(self):
        for changes in ({"schema":"janus.native.homeostasis.r65d.reservation.v1"},
                        {"promotion_authority":True},{"authority":True},{"slot":3},{"steps":24},
                        {"attempt":"2"},{"run":"124"},{"corpus_bytes":{}}):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    c.validate_reservation(self.reseal(self.v,**changes),"123","1",str(self.path))
    def test_fresh_plan_same_dose_only(self):
        fresh=self.reseal(self.v,run="124",native_plan_sha256=t.digest(self.plan))
        c.equivalent(self.v,fresh)
        for changes in ({"run":"123"},{"steps":6},{"corpus":"f"*64},
                        {"state_sha256":"f"*64},{"r65c_pairs":["f"*64]*3},
                        {"corpus_bytes":{name:"f"*64 for name in c.CORPUS}}):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    c.equivalent(self.v,self.reseal(fresh,**changes))
    def test_no_double_claim_and_main_unchanged(self):
        claim=c.create_claim(self.v,self.plan,self.review)
        self.assertEqual(c.verify_claim(self.v,self.plan,claim)["run"],"124")
        self.assertEqual(git("rev-parse","HEAD"),self.merge)
        self.assertEqual(c.n.remote_head("refs/heads/main"),self.merge)
        with self.assertRaisesRegex(ValueError,"CLAIM_ALREADY_EXISTS"):
            c.create_claim(self.v,{**self.plan,"run":"125"},self.review)
        with self.assertRaisesRegex(ValueError,"CLAIM_BINDING"):
            c.verify_claim(self.v,{**self.plan,"run":"125"},claim)
    def test_concurrent_claims_only_one_winner(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        barrier=Barrier(2)
        original=c.n.remote_head
        ref=c.claim_ref(self.v)
        def remote(name):
            value=original(name)
            if name==ref and value is None:
                barrier.wait(timeout=15)
            return value
        def attempt(run):
            try:
                return c.create_claim(self.v,{**self.plan,"run":run},self.review)
            except (RuntimeError,ValueError):
                return None
        with patch.object(c.n,"remote_head",side_effect=remote), patch.object(a,"current_main",return_value=self.merge):
            with ThreadPoolExecutor(max_workers=2) as pool:
                results=list(pool.map(attempt,("124","125")))
        winners=[r for r in results if r is not None]
        self.assertEqual(len(winners),1)
        self.assertEqual(original(ref),winners[0]["commit"])
        self.assertEqual(original("refs/heads/main"),self.merge)

    def test_prepare_rebinds_fresh_run_without_rewriting_reservation(self):
        from tools import native_learning_homeostasis_r65d as h
        fresh=self.reseal(self.v,run=self.plan["run"],native_plan_sha256=t.digest(self.plan))
        with patch.object(h,"propose",return_value=fresh) as evaluate, patch.object(c,"reviewed",return_value=self.review):
            old,link=h.prepare(self.plan,self.v["parent"])
        evaluate.assert_called_once_with(self.plan,self.v["parent"],replay_slot=1)
        self.assertEqual(old,self.v)
        self.assertTrue(t.verified(link))
        self.assertEqual(link["run"],"124")
        self.assertEqual(link["reservation_run"],"123")
        self.assertEqual(link["reservation"],self.v["sha256"])
        self.assertEqual(json.loads(self.path.read_bytes()),self.v)
        self.assertIsNone(c.n.remote_head(c.claim_ref(self.v)))

    def test_prepare_never_reissues_consumed_slot(self):
        from tools import native_learning_homeostasis_r65d as h
        (self.path.parent/"outcome.json").write_text("{}")
        with patch.object(h,"propose",return_value=None) as evaluate, patch.object(c,"reviewed") as review:
            self.assertEqual(h.prepare(self.plan,self.v["parent"]),(None,None))
        evaluate.assert_called_once_with(self.plan,self.v["parent"])
        review.assert_not_called()

    def test_stale_main_cannot_claim(self):
        Path("unrelated").write_text("new")
        git("add","unrelated");git("commit","-m","new");git("push","origin","main")
        with self.assertRaisesRegex(ValueError,"MAIN_MOVED"):
            c.create_claim(self.v,self.plan,self.review)
        self.assertIsNone(c.n.remote_head(c.claim_ref(self.v)))
    def test_changed_parent_state_rejects_reservation(self):
        Path(c.STATE).write_text(json.dumps({"checkpoint_sha256":self.v["parent"],"changed":True}))
        git("add",c.STATE);git("commit","-m","changed state")
        with self.assertRaisesRegex(ValueError,"STATE"):
            a.validate(self.row,git("rev-parse","HEAD"))
    def test_review_is_required_before_claim(self):
        with patch.object(a,"pages",return_value=[]):
            with self.assertRaisesRegex(ValueError,"REVIEW_PR"):
                c.reviewed(self.v)
        self.assertIsNone(c.n.remote_head(c.claim_ref(self.v)))

if __name__ == "__main__":
    unittest.main()
