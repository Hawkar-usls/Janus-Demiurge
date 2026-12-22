import unittest
from unittest.mock import patch

from tools import nimb_intake_reconciliation as recovery
from tools.beacon_external_receiver import check


class Reconciliation(unittest.TestCase):
    def test_exact_duplicates_and_conflicts(self):
        a,b,c,d=("a"*64,"b"*64,"c"*64,"d"*64)
        new,holds=recovery.choose({a:b"existing",b:b"same"},{
            a:[("1",b"changed")], b:[("1",b"same")],
            c:[("1",b"one"),("2",b"two")], d:[("1",b"same"),("3",b"same")]})
        self.assertEqual(new,{d:b"same"})
        self.assertEqual(holds,[{"root":a,"reason":"EXISTING_CUSTODY_CONFLICT"},
                                {"root":c,"reason":"SOURCE_VARIANTS_CONFLICT"}])
        with self.assertRaisesRegex(RuntimeError,"ROOT"):
            recovery.choose({},{"invalid":[("1",b"raw")]})

    def test_projection_preserves_window_not_training_authority(self):
        def obj(k,day,label):
            return {"sha256":k,"identity":{"repository":"repo","run":day},
                    "tasks":[{}],"run_metadata":{"created_at":f"2026-12-{day:02d}T00:00:00Z",
                                                  "conclusion":label}}
        # Unit fixtures only, never a learning source.
        a,b,c=("a"*64,"b"*64,"c"*64)
        prior={"sha256":"old","control_probe_epoch":7,"fresh_source_next":"DIRECT"}
        with patch.object(recovery.intake,"LIMIT",2):
            q=recovery.projection({a:obj(a,19,"success"),b:obj(b,20,"failure"),
                                   c:obj(c,21,"success")},prior,[],{c:b"raw"},[],"999")
        check(q)
        self.assertEqual([r["root"] for r in q["roots"]],[b,c])
        self.assertEqual(q["previous_queue"],"old")
        self.assertEqual(q["new_roots"],[c])
        self.assertEqual(q["archived_candidate_groups"],3)
        self.assertEqual(q["candidate_tasks"],2)
        self.assertEqual(q["control_probe_epoch"],7)
        self.assertFalse(q["authority"] or q["training_admitted"] or q["independent_exam"])
        self.assertEqual(q["gradient_updates_new"],0)


if __name__=="__main__":
    unittest.main()
