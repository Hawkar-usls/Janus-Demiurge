"""Contract tests only; not synthetic experiment data."""
import unittest
from pathlib import Path
from tools.strong_arms_pao_filter_r1 import audit, classify, budget_audit
from tools.strong_arms_visual_audit_r1 import pao_header
from tools.strong_arms_split_r1 import split

class TestPaoQuarantine(unittest.TestCase):
    def test_mixed_forecast_never_observed(self):
        header={"status":"HEADER_CANDIDATE"}
        status,flags=classify("PAO","We show a signal. The burn will start later.",header,False)
        self.assertEqual(status,"HOLD_FORECAST_OR_MIXED_OR_BODY_CLOCK")
        self.assertIn("CURRENT_REPORT_MARKER",flags)
    def test_reported_clock_not_availability(self):
        status,_=classify("PAO","We show a signal at GET 195:12:04.",{"status":"HEADER_CANDIDATE"},False)
        self.assertEqual(status,"HOLD_FORECAST_OR_MIXED_OR_BODY_CLOCK")
    def test_replay_overrides_current(self):
        self.assertEqual(classify("PAO","We show a signal.",{"status":"HEADER_CANDIDATE"},True)[0],"HOLD_REPLAY_OR_RETROSPECTIVE")
    def test_unknown_and_held(self):
        self.assertEqual(classify(None,"We show a signal.",{"status":"HEADER_CANDIDATE"},False)[0],"HOLD_UNATTRIBUTED_OR_UNTIMED")
        self.assertEqual(classify("PAO","We show a signal.",None,False)[0],"HOLD_UNATTRIBUTED_OR_UNTIMED")
    def test_page_scope_no_event_times(self):
        h="APOLLO 11 MISSION COMMENTARY, 7/16/69 CDT 8:44 GET 12:04, 1/1"
        prior=[dict(pao_header(h),page=1,line=1)]
        rows,count=audit([h+"\n  PAO    We show a signal.\n       It will change later.","  PAO    We show a signal."],prior)
        self.assertEqual(count,4)
        self.assertEqual(rows[1]["status"],"HOLD_FORECAST_OR_MIXED_OR_BODY_CLOCK")
        self.assertEqual(rows[2]["status"],"HOLD_UNATTRIBUTED_OR_UNTIMED")
        self.assertTrue(all(not r["admitted"] and r["event_get_seconds"] is None for r in rows))
        self.assertNotIn("We show",str(rows))
    def test_header_change_fails(self):
        with self.assertRaises(ValueError):
            audit(["APOLLO 11 MISSION COMMENTARY, GET T-90"],[])
    def test_budget_cases_fail_closed(self):
        r=budget_audit(60000,{"config":{"context_length":128},"checkpoint_sha256":"invalid"},Path("/nonexistent"),["EXAM_HOLD"])
        self.assertEqual(len(r["cases"]),7)
        self.assertEqual(r["declared_max_prompt_utf8_bytes_before_formatting"],127)
        self.assertEqual(r["cases"][0]["admitted_budget_bytes"],0)
        self.assertTrue(all(c["state"]=="HOLD_NOT_EXECUTED" and c["score"] is None for c in r["cases"]))
        self.assertIn("RAW_CANDIDATE_BUDGET_EXCEEDS_DECLARED_CONTEXT_BOUND",r["cases"][1]["reasons"])
    def test_zero_percent_has_no_evidence(self):
        r=split([],0,"BASELINE")
        self.assertEqual(r["visible_events"],[])
        self.assertEqual(r["visible_bytes"],0)
        self.assertFalse(r["model_invocation_allowed"])
        with self.assertRaises(ValueError): split([],0,"FORWARD")
        with self.assertRaises(ValueError): split([],1,"BASELINE")
        with self.assertRaises(ValueError): split([],0,"BASELINE",[1])
if __name__=="__main__":
    unittest.main()
