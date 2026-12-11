import unittest
from unittest.mock import patch
from journal import empty, append, START
from critic import seal
from living import federation, proposals, report, MAPPING, TRAINING, prepare_dormammu_handoff

class LivingTest(unittest.TestCase):
    def test_all_organs(self):
        rows=federation(lambda r:"a"*40)
        self.assertEqual(len(rows),44)
        self.assertEqual(sum(r["observation"]=="REPOSITORY_HEAD_OBSERVED" for r in rows),len(MAPPING))
        self.assertTrue(all(r["competence"]=="UNKNOWN" for r in rows))
    def test_unavailable(self):
        def unavailable(repo): raise OSError("unavailable")
        rows=federation(unavailable)
        self.assertTrue(all(r["head"] is None for r in rows))
        self.assertEqual(sum(r["observation"]=="UNAVAILABLE" for r in rows),len(MAPPING))
    def test_actual_baseline(self):
        q=proposals(empty())
        self.assertTrue(any(r["source_commit"]==TRAINING and r["metrics"]==["adaptive","anchor"] for r in q))
        self.assertTrue(all(not r["dispatch_authority"] and not r["training_authority"] for r in q))
    def test_fabricated_history(self):
        j=append(empty(),[("a"*40,[])])
        with self.assertRaises(ValueError): proposals(j)
    def test_report(self):
        r=report(empty(),lambda repo:"a"*40)
        self.assertEqual(r["debt"]["independent_exam_unknown"],8)
        self.assertEqual(r["ego_tears"],"LOCKED")
        self.assertIsNone(r["new_score"])
        self.assertIsNone(r["forecast"])
        self.assertEqual(r["paid_model_calls"],0)
        self.assertEqual(r["catch_up"],{"target":None,"complete":None})
    def test_invalid_head(self):
        rows=federation(lambda r:"main")
        self.assertTrue(all(r["head"] is None for r in rows))


class DormammuHandoffTest(unittest.TestCase):
    @staticmethod
    def successor(previous, target=START, complete=True):
        current=empty()
        current.update(schema="janus.ego.journal.v2",
                       generation=previous.get("generation",0)+1,
                       parent_seal=previous["seal"],
                       catch_up={"target":target,"complete":complete})
        current["seal"]=seal({k:v for k,v in current.items() if k!="seal"})
        return current

    def prepare(self, previous, current, **overrides):
        args={"expected_parent_seal":previous["seal"],
              "expected_current_seal":current["seal"],"expected_target":START}
        args.update(overrides)
        return prepare_dormammu_handoff(previous,current,**args)

    def test_real_original_diagnostic_handoff_has_no_authority(self):
        previous=empty()
        current=self.successor(previous)
        result=self.prepare(previous,current)
        self.assertTrue(any(row["source_commit"]==TRAINING for row in result["queue"]))
        self.assertEqual(result["status"],"HOLD_BROKER_ADMISSION_REQUIRED")
        self.assertFalse(result["remote_custody_verified"])
        self.assertFalse(result["dispatch_authority"])
        self.assertFalse(result["training_authority"])
        self.assertEqual(result["provider_calls"],0)
        self.assertEqual(result["ego_tears"],"LOCKED")
        self.assertEqual(result["seal"],seal({k:v for k,v in result.items() if k!="seal"}))

    def test_wrong_external_pins_rejected(self):
        previous=empty()
        current=self.successor(previous)
        for name in ("expected_parent_seal","expected_current_seal"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError,"pinned"):
                self.prepare(previous,current,**{name:"0"*64})
        with self.assertRaisesRegex(ValueError,"complete pinned target"):
            self.prepare(previous,current,expected_target="a"*40)

    def test_partial_history_does_not_emit_handoff(self):
        previous=empty()
        current=self.successor(previous,"a"*40,False)
        with patch("living.proposals") as generate:
            with self.assertRaisesRegex(ValueError,"complete pinned target"):
                self.prepare(previous,current,expected_target="a"*40)
            generate.assert_not_called()

    def test_resealed_wrong_parent_generation_and_history_rejected(self):
        previous=empty()
        for field,value in (("parent_seal","0"*64),("generation",2)):
            current=self.successor(previous)
            current[field]=value
            current["seal"]=seal({k:v for k,v in current.items() if k!="seal"})
            with self.subTest(field=field), self.assertRaisesRegex(ValueError,"lineage"):
                self.prepare(previous,current)
        previous=append(empty(),[("a"*40,[])])
        with self.assertRaisesRegex(ValueError,"lineage"):
            self.prepare(previous,self.successor(previous))

    def test_frozen_target_cannot_be_changed(self):
        previous=self.successor(empty(),"a"*40,False)
        current=self.successor(previous)
        with self.assertRaisesRegex(ValueError,"target changed"):
            self.prepare(previous,current)
