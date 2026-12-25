import json
import os
import unittest
from unittest.mock import patch

from tools import be_my_baby as b
from tools import essence_v23_continuous_pulse as p


class ContinuityTest(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads(b.MANIFEST.read_text(encoding="utf-8"))
        with patch.dict(os.environ, GITHUB_RUN_ID="42", GITHUB_SHA="a"*40), \
                patch.object(p, "fetch_inputs", return_value=([], [])), \
                patch.object(p, "api_json", side_effect=AssertionError):
            self.pulse = p.run(token="placeholder", do_dispatch=False)

    def audit(self):
        return b.audit(self.pulse, self.manifest, "42", "a"*40)

    def test_redacted_attribution(self):
        m = self.manifest
        self.assertEqual(m["line_count"], 27)
        self.assertEqual(len(m["sections"]), 6)
        self.assertEqual([x["id"] for x in m["mechanics"]], [f"M{i:02}" for i in range(1,9)])
        self.assertTrue(all(x["evidence_lines"] and x["proposed_janus_links"] for x in m["mechanics"]))
        self.assertNotIn("lyrics", m)
        self.assertEqual(m["status"], "HOLD")
        self.assertFalse(m["public_full_lyrics_allowed"] or m["native_learning_allowed"])
        trace = self.audit()
        self.assertEqual(len(trace), len(p.LANES))
        for row in trace:
            self.assertEqual(row["action"], "NO_OP")
            self.assertFalse(row["model_update_allowed"] or row["dispatch_allowed"])
            self.assertEqual(row.pop("trace_sha256"), p.sha256(row))

    def test_bad_digest_or_wrong_run_stops_simulation(self):
        self.assertEqual(b.audit(self.pulse, self.manifest, "43", "a"*40)[0]["action"],
                         "SAFE_SHUTDOWN_SIM")
        self.pulse["requested_dispatches"] = 3
        self.assertEqual(self.audit()[0]["action"], "SAFE_SHUTDOWN_SIM")

    def test_culture_tamper(self):
        self.manifest["status"] = "PASS"
        self.assertEqual(self.audit()[0]["action"], "SAFE_SHUTDOWN_SIM")
        self.assertFalse(self.audit()[0]["manifest_integrity_ok"])

    def test_shield(self):
        with patch.object(b, "simulate", return_value=("EXECUTE", {}, {}, None)):
            self.assertEqual(self.audit()[0]["action"], "SAFE_SHUTDOWN_SIM")
        self.pulse["lanes"][0]["status"] = "RUN_ARBITRARY"
        self.pulse.pop("receipt_sha256")
        self.pulse["receipt_sha256"] = p.sha256(self.pulse)
        self.assertEqual(self.audit()[0]["action"], "SAFE_SHUTDOWN_SIM")

    def test_wait_and_error_are_local(self):
        lane = p.LANES[0]
        row = {"last_created": "2026-12-25T23:50:00Z"}
        result = b.simulate(lane, "HOLD_DISPATCH_COOLDOWN", row)
        self.assertEqual(result[3], "2026-12-26T00:10:00+00:00")
        self.assertEqual(b.simulate(lane, "HOLD_SOURCE_FETCH_FAILED", {})[0], "REQUEST_HUMAN_REVIEW")
        self.assertEqual(b.simulate(lane, "HOLD_PULSE_CAPACITY", {})[0], "REQUEST_SIM_STEP")
        self.assertTrue(b.simulate(lane, "DISPATCH_REQUESTED_NOT_WORKER_PASS", {})[1]["await_worker"])

    def test_keep_negative_and_positive_replay(self):
        trial = dict(prior_ids=[1,2,3], target_id=4, last_abs_error=2, median_abs_error=23)
        row = dict(replay=[trial], last_created="2026-12-25T23:50:00Z")
        self.assertEqual(b.estimate(row)["candidate"], "LAST")
        trial["median_abs_error"] = 1
        self.assertEqual(b.simulate(p.LANES[0], "HOLD_NO_NEW_INPUT", row)[0],
                         "PROPOSE_OFFLINE_POLICY_UPDATE")
        self.assertEqual(b.simulate(p.LANES[0], "HOLD_UNTRUSTED_EVIDENCE", row)[0],
                         "REQUEST_HUMAN_REVIEW")
