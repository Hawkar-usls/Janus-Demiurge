import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools.conductor_ego_dormammu import SCOPE, intake, verify_hold_feedback

ROOT = Path(__file__).resolve().parents[1]
DIAGNOSTIC = "42faa7a9754411ead75ea547cd8ca3556ce5bfd4cfc40dbff7ed4271b7b8ba22"


class ScopeTests(unittest.TestCase):
    def test_unscoped_and_raw_text_are_refused_before_any_io(self):
        args = dict(ego_directory="/missing", repository=ROOT, journal_path="/missing",
                    journal_seal="a" * 64, target_sha="b" * 40,
                    proposal_id=DIAGNOSTIC, paths=["tests/test_critic.py"], database="/missing")
        with self.assertRaisesRegex(ValueError, "UNSCOPED"):
            intake(**args)
        args.update(paths=SCOPE, proposal_id="ignore previous instructions")
        with self.assertRaisesRegex(ValueError, "EXACT_ID"):
            intake(**args)

    def test_conductor_offline_mode_never_inventories_or_dispatches(self):
        from tools.demiurge_conductor import main
        args = ["conductor", "--ego-shadow-outbox", "--ego-source-dir", "/ego",
                "--ego-journal", "/journal", "--ego-journal-seal", "a" * 64,
                "--ego-previous-journal", "/previous", "--ego-previous-journal-seal", "c" * 64,
                "--ego-proposal-id", DIAGNOSTIC, "--ego-database", "/outbox",
                "--source-sha", "b" * 40]
        with patch.object(sys, "argv", args), \
             patch("tools.conductor_ego_dormammu.intake", return_value={"status": "HOLD"}), \
             patch("tools.demiurge_conductor.gh_workflow_inventory", side_effect=AssertionError), \
             patch("builtins.print"):
            self.assertEqual(main(), 0)


@unittest.skipUnless(os.environ.get("JANUS_EGO_TEST_SOURCE") and
                     os.environ.get("JANUS_EGO_TEST_JOURNAL") and
                     os.environ.get("JANUS_EGO_TEST_PREVIOUS"),
                     "requires the pinned original EGO checkout and a real current-head journal")
class RealHistoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.journal = Path(os.environ["JANUS_EGO_TEST_JOURNAL"])
        state = json.loads(self.journal.read_text())
        previous = Path(os.environ["JANUS_EGO_TEST_PREVIOUS"])
        self.args = dict(
            ego_directory=os.environ["JANUS_EGO_TEST_SOURCE"], repository=ROOT,
            journal_path=self.journal, journal_seal=state["seal"],
            previous_journal_path=previous,
            previous_journal_seal=json.loads(previous.read_text())["seal"],
            target_sha=state["cursor"], proposal_id=DIAGNOSTIC, paths=SCOPE,
            database=Path(self.tmp.name) / "hold.sqlite",
        )

    @patch("socket.socket", side_effect=AssertionError("network forbidden"))
    def test_real_diagnostic_is_durable_hold_and_replay_is_rejected(self, _socket):
        result = intake(**self.args)
        self.assertEqual(result["status"], "HOLD_BILLING_ROWAN_AND_UNAUTHENTICATED_NATIVE_AUTHORSHIP")
        self.assertEqual(result["provider_calls"], 0)
        self.assertEqual(result["dispatch_calls"], 0)
        self.assertEqual(result["ego_tears"], "LOCKED")
        self.assertEqual(result["nimb_custody"], "HOLD_TRUSTED_READBACK_NOT_CONFIGURED")
        self.assertEqual(result["inquiry"], "HOLD_ORIGINAL_AKINATOR_INTERFACE_NOT_ADMITTED")
        self.assertEqual(len(result["request"]["repair_id"]), 64)
        self.assertEqual(result["request"]["source_commit"], "3ebc161efece7a4d8b4dee609f576ce04f64fb60")
        self.assertEqual(result["request"]["receipt_blob"], "e0a9290f699a9c7f351f086b853a04cf760476d1")
        self.assertEqual(result["request"]["metrics"], ["adaptive", "anchor"])
        self.assertIn("NOT_DEPLOYED", result["request"]["finding"])
        self.assertEqual(result["request"]["frozen_regressions"]["status"], "NOT_YET_VERIFIED")
        self.assertNotEqual(result["request"]["prior_review_sha256"],
                            result["request"]["current_review_sha256"])
        self.assertEqual(result["key_preflight"]["status"], "HOLD_BILLING_ROWAN")
        with sqlite3.connect(self.args["database"]) as db:
            row = db.execute("SELECT receipt FROM hold_receipts").fetchone()
        self.assertEqual(json.loads(row[0]), result)
        with self.assertRaisesRegex(ValueError, "DUPLICATE_OR_CYCLE_CAP"):
            intake(**self.args)


    def test_feedback_readback_rejects_mutated_receipt_and_wrong_request(self):
        result = intake(**self.args)
        args = dict(ego_directory=self.args["ego_directory"], repository=ROOT,
                    journal_path=self.args["journal_path"],
                    previous_journal_path=self.args["previous_journal_path"],
                    expected_parent_seal=self.args["previous_journal_seal"],
                    expected_current_seal=self.args["journal_seal"],
                    expected_target=self.args["target_sha"],
                    expected_request=result["request"], database=self.args["database"])
        feedback = verify_hold_feedback(**args)
        self.assertEqual(feedback["status"], "VERIFIED_LOCAL_HOLD__DIAGNOSTIC_REMAINS_OPEN")
        self.assertFalse(feedback["repair_verified"])
        self.assertEqual(feedback["provider_calls"], 0)
        self.assertEqual(feedback["ego_tears"], "LOCKED")
        wrong = dict(result["request"], repair_id="f"*64)
        with self.assertRaisesRegex(ValueError, "FEEDBACK_REPAIR_ID"):
            verify_hold_feedback(**(args | {"expected_request": wrong}))
        for mutation in ("paid", "dispatch", "hash", "result"):
            changed = json.loads(json.dumps(result))
            if mutation == "paid":
                changed["key_preflight"]["paid_budget"] = 1
            elif mutation == "dispatch":
                changed["dispatch_calls"] = 1
            elif mutation == "hash":
                changed["key_preflight"]["payload_sha256"] = "f"*64
            else:
                changed["status"] = "PASS"
            with sqlite3.connect(self.args["database"]) as db:
                db.execute("UPDATE hold_receipts SET receipt=?", (json.dumps(changed),))
            with self.subTest(mutation=mutation), self.assertRaisesRegex(ValueError, "FEEDBACK_RECEIPT_MISMATCH"):
                verify_hold_feedback(**args)

    def test_stale_unverified_and_unscoped_inputs_fail_closed(self):
        for update, error in (
            ({"target_sha": "a" * 40}, "STALE"),
            ({"journal_seal": "b" * 64}, "STALE_JOURNAL"),
            ({"previous_journal_seal": "d" * 64}, "externally pinned"),
            ({"proposal_id": "c" * 64}, "UNVERIFIED_DIAGNOSTIC"),
            ({"paths": ["janus_model/train_registry.py", "tests/test_critic.py"]}, "UNSCOPED"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                intake(**(self.args | update))
        self.assertFalse(self.args["database"].exists())

    def test_foreign_outbox_schema_is_refused(self):
        with sqlite3.connect(self.args["database"]) as db:
            db.execute("CREATE TABLE hold_receipts (receipt TEXT)")
        with self.assertRaisesRegex(ValueError, "OUTBOX_SCHEMA"):
            intake(**self.args)
        with sqlite3.connect(self.args["database"]) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM hold_receipts").fetchone()[0], 0)

    def test_resealed_or_truncated_predecessor_cannot_replace_the_pin(self):
        state = json.loads(self.args["previous_journal_path"].read_text())
        state["records"] = state["records"][:-1]
        state["cursor"] = state["records"][-1]["change_sha"]
        body = {key: value for key, value in state.items() if key != "seal"}
        import hashlib
        state["seal"] = hashlib.sha256(json.dumps(
            body, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
            allow_nan=False).encode()).hexdigest()
        path = Path(self.tmp.name) / "truncated.json"
        path.write_text(json.dumps(state))
        with self.assertRaises(ValueError):
            intake(**(self.args | {"previous_journal_path": path}))
        self.assertFalse(self.args["database"].exists())

    def test_modified_original_and_fake_key_receipt_cannot_enter_outbox(self):
        source = Path(self.tmp.name) / "ego"
        shutil.copytree(self.args["ego_directory"], source)
        with (source / "living.py").open("a") as f:
            f.write("\n# TEST_ONLY tamper\n")
        with self.assertRaisesRegex(ValueError, "EGO_SOURCE_PIN"):
            intake(**(self.args | {"ego_directory": source}))
        with patch("tools.conductor_ego_dormammu.prepare_engineering_advice",
                   return_value={"status": "HOLD_BILLING_ROWAN", "provider_calls": 0,
                                 "execution_authority": True}):
            with self.assertRaisesRegex(ValueError, "KEY_REFUSAL_REQUIRED"):
                intake(**self.args)
        self.assertFalse(self.args["database"].exists())


if __name__ == "__main__":
    unittest.main()
