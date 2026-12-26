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
                         "STOP_QUEUE_AUDIT")
        self.pulse["requested_dispatches"] = 3
        self.assertEqual(self.audit()[0]["action"], "STOP_QUEUE_AUDIT")

    def test_culture_tamper(self):
        self.manifest["status"] = "PASS"
        self.assertEqual(self.audit()[0]["action"], "STOP_QUEUE_AUDIT")
        self.assertFalse(self.audit()[0]["manifest_integrity_ok"])

    def test_shield(self):
        with patch.object(b, "describe_lane", return_value=("EXECUTE", {}, {}, None)):
            self.assertEqual(self.audit()[0]["action"], "STOP_QUEUE_AUDIT")
        self.pulse["lanes"][0]["status"] = "RUN_ARBITRARY"
        self.pulse.pop("receipt_sha256")
        self.pulse["receipt_sha256"] = p.sha256(self.pulse)
        self.assertEqual(self.audit()[0]["action"], "STOP_QUEUE_AUDIT")

    def test_wait_and_error_are_local(self):
        lane = p.LANES[0]
        row = {"last_created": "2026-12-25T23:50:00Z"}
        result = b.describe_lane(lane, "HOLD_DISPATCH_COOLDOWN", row)
        self.assertEqual(result[3], "2026-12-26T00:10:00+00:00")
        self.assertEqual(b.describe_lane(lane, "HOLD_SOURCE_FETCH_FAILED", {})[0], "REQUEST_HUMAN_REVIEW")
        self.assertEqual(b.describe_lane(lane, "HOLD_PULSE_CAPACITY", {})[0], "DEFER_CAPACITY")
        self.assertTrue(b.describe_lane(lane, "DISPATCH_REQUESTED_NOT_WORKER_PASS", {})[1]["await_worker"])

    def test_keep_negative_and_positive_replay(self):
        trial = dict(prior_ids=[1,2,3], target_id=4, last_abs_error=2, median_abs_error=23)
        row = dict(replay=[trial], last_created="2026-12-25T23:50:00Z")
        self.assertEqual(b.estimate(row)["candidate"], "LAST")
        trial["median_abs_error"] = 1
        self.assertEqual(b.describe_lane(p.LANES[0], "HOLD_NO_NEW_INPUT", row)[0],
                         "RECORD_TIMING_GAIN")
        self.assertEqual(b.describe_lane(p.LANES[0], "HOLD_UNTRUSTED_EVIDENCE", row)[0],
                         "REQUEST_HUMAN_REVIEW")

    def test_live_order_and_capacity_debt(self):
        names = [x.name for x in p.LANES]
        rows = [dict(lane=name, tier=0 if i == 0 else 2, eligible=i != 4,
                     samples=[dict(id=i+1, outcome="success", seconds=20-i)])
                for i, name in enumerate(names)]
        q = dict(rows=rows, baseline=names[:4], cutoff="2026-12-25T12:00:00Z")
        decisions = [dict(lane=name, status="DISPATCH_PLANNED" if i<2 else
                          "HOLD_PULSE_CAPACITY" if i<4 else "HOLD_WORKER_ALREADY_RUNNING")
                     for i, name in enumerate(names)]
        first = b.choose(q, None)
        order = b.apply_queue(decisions, first)
        self.assertEqual([x["lane"] for x in order[:2]], [names[0], names[3]])
        self.assertEqual(decisions[-1]["status"], "HOLD_WORKER_ALREADY_RUNNING")
        second = b.choose(q, dict(state=first["state"], cutoff="2026-12-25T11:00:00Z",
                                  sealed_at="2026-12-25T11:01:00Z"))
        self.assertEqual(second["selected"], [names[0], names[2]])
        self.assertFalse(any(x["added"] for x in second["state"].values()))
        with self.assertRaises(ValueError):
            b.apply_queue(decisions, dict(first, selected=[names[-1]]))

    def test_inherit_score_once_and_keep_failure(self):
        samples = [dict(id=i, outcome="success", seconds=t)
                   for i,t in enumerate([10,10,80],1)]
        old = b.update_lane({}, samples, None)
        after = "2026-12-25T12:00:00Z"
        samples.extend([dict(id=4, outcome="failure", seconds=1),
                        dict(id=5, outcome="success", seconds=10, created="2026-12-25T12:01:00Z")])
        new = b.update_lane(old, samples, after)
        self.assertEqual(new["method"], "MEDIAN")
        self.assertEqual(new["failures"], 1)
        self.assertEqual(len(new["history"]), 4)
        repeated = b.update_lane(new, samples, after)
        self.assertEqual(repeated["scores"], new["scores"])
        self.assertEqual(repeated["method"], new["method"])
        samples[-1]["created"] = after
        self.assertFalse(b.update_lane(old, samples, after)["scores"])

    def test_live_dispatch_matches_selection(self):
        from datetime import datetime
        from tests.test_essence_v23_continuous_pulse import change, NOW
        env = dict(GITHUB_REF="refs/heads/main", GITHUB_EVENT_NAME="push",
                   GITHUB_RUN_ID="42", GITHUB_SHA="a"*40, GITHUB_REPOSITORY=p.TARGET)
        with patch.dict(os.environ, env), patch.object(b, "restore", return_value=None), \
                patch.object(p, "fetch_inputs", return_value=([change(NOW)], [])), \
                patch.object(p, "api_json") as api, patch.object(p, "datetime") as clock:
            clock.now.return_value = NOW
            clock.fromisoformat.side_effect = datetime.fromisoformat
            self.pulse = p.run(token="placeholder", do_dispatch=True, live=True)
        chosen = self.pulse["live_queue"]["selected"]
        self.assertEqual(len(chosen), 2)
        self.assertEqual(api.call_count, 2)
        for name, call in zip(chosen, api.call_args_list):
            self.assertIn(next(x.workflow for x in p.LANES if x.name == name), call.args[0])
        self.assertEqual(len(self.audit()), len(p.LANES))

    def test_restore_verifies_main_archive(self):
        import io
        import zipfile
        import hashlib
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as z:
            z.writestr("pulse-v23.json", p.canonical(self.pulse))
        raw = data.getvalue()
        run = dict(id=42, head_branch="main", head_sha="a"*40, conclusion="success",
                   event="push", path=".github/workflows/"+b.WORKFLOW,
                   head_repository=dict(full_name=p.TARGET), updated_at=self.pulse["checked_at_utc"])
        artifact = dict(id=11, name="essence-v23-pulse-42", expired=False,
                        size_in_bytes=len(raw), digest="sha256:"+hashlib.sha256(raw).hexdigest())
        responses = [json.dumps(dict(workflow_runs=[dict(run, event="pull_request"),run])),
                     json.dumps(dict(artifacts=[artifact]))]
        with patch.object(b, "github", side_effect=responses+[raw]):
            self.assertEqual(b.restore("43")["receipt_sha256"], self.pulse["receipt_sha256"])
        with patch.object(b, "github", side_effect=responses+[raw+b"x"]), self.assertRaises(ValueError):
            b.restore("43")
