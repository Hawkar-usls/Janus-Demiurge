import unittest

from janus_model.extensions import tachyon_causal_memory as tachyon
from janus_model.extensions import temporal_address as t


def event(event_id, occurred, observed, recorded):
    return t.seal({
        "schema": tachyon.TEMPORAL_EVENT_SCHEMA,
        "event_id": event_id,
        "source_id": "source-" + event_id,
        "source_commit": "a" * 40,
        "evidence_sha256": ("b" if event_id.endswith("1") else "c") * 64,
        "occurred_at": occurred,
        "observed_at": observed,
        "recorded_at": recorded,
    })


class TachyonTemporalIntelligenceTests(unittest.TestCase):
    def test_as_of_view_excludes_later_observation_even_for_earlier_event(self):
        known = event("event-1", "2026-01-01T10:00:00Z",
                       "2026-01-01T10:01:00Z", "2026-01-01T10:02:00Z")
        late = event("event-2", "2026-01-01T10:03:00Z",
                     "2026-01-03T10:00:00Z", "2026-01-03T10:01:00Z")
        view = tachyon.build_as_of_view([known, late], "2026-01-02T00:00:00Z")
        self.assertEqual(view["event_ids"], ["event-1"])
        self.assertEqual(view["withheld_event_ids"], ["event-2"])
        self.assertFalse(view["retrocausal_inference"])
        self.assertEqual(view["authority_delta"], 0)

    def test_event_time_order_and_timezone_are_mandatory(self):
        bad = event("event-1", "2026-01-02T10:00:00Z",
                    "2026-01-01T10:00:00Z", "2026-01-03T10:00:00Z")
        with self.assertRaisesRegex(ValueError, "TACHYON_EVENT_TIME_ORDER"):
            tachyon.validate_temporal_event(bad)
        with self.assertRaisesRegex(ValueError, "TACHYON_TIMEZONE_REQUIRED"):
            tachyon.build_as_of_view([], "2026-01-01T00:00:00")

    def test_forecast_must_be_frozen_before_target_window(self):
        with self.assertRaisesRegex(ValueError, "TACHYON_PREDICTION_TIME_ORDER"):
            tachyon.freeze_prospective_prediction(
                "p1", issued_at="2026-01-02T00:00:00Z",
                data_cutoff="2026-01-03T00:00:00Z",
                target_window_start="2026-01-04T00:00:00Z",
                target_window_end="2026-01-05T00:00:00Z",
                probability=0.7, model_sha256="d" * 64)

    def test_prospective_score_rejects_target_known_before_forecast(self):
        plan = tachyon.freeze_prospective_prediction(
            "p1", issued_at="2026-01-02T00:00:00Z",
            data_cutoff="2026-01-01T00:00:00Z",
            target_window_start="2026-01-03T00:00:00Z",
            target_window_end="2026-01-04T00:00:00Z",
            probability=0.7, model_sha256="d" * 64)
        # A validly ordered event that occurred and became known before issue time.
        # It cannot be treated as a prospective target in the later target window.
        leaked = event("event-1", "2026-01-01T12:00:00Z",
                       "2026-01-01T12:01:00Z", "2026-01-01T12:02:00Z")
        with self.assertRaisesRegex(ValueError, "TACHYON_TARGET_NOT_PROSPECTIVE"):
            tachyon.score_prospective_prediction(
                plan, outcome=1, finalized_at="2026-01-05T00:00:00Z",
                target_event=leaked)

    def test_mature_prospective_prediction_scores_without_promotion_authority(self):
        plan = tachyon.freeze_prospective_prediction(
            "p2", issued_at="2026-01-02T00:00:00Z",
            data_cutoff="2026-01-01T00:00:00Z",
            target_window_start="2026-01-03T00:00:00Z",
            target_window_end="2026-01-04T00:00:00Z",
            probability=0.8, model_sha256="d" * 64)
        target = event("event-1", "2026-01-03T12:00:00Z",
                       "2026-01-04T12:00:00Z", "2026-01-04T12:01:00Z")
        result = tachyon.score_prospective_prediction(
            plan, outcome=1, finalized_at="2026-01-05T00:00:00Z",
            target_event=target)
        self.assertAlmostEqual(result["brier_score"], 0.04)
        self.assertFalse(result["promotion_authority"])
        self.assertEqual(result["authority_delta"], 0)

    def test_prediction_cannot_be_scored_before_window_closes(self):
        plan = tachyon.freeze_prospective_prediction(
            "p3", issued_at="2026-01-02T00:00:00Z",
            data_cutoff="2026-01-01T00:00:00Z",
            target_window_start="2026-01-03T00:00:00Z",
            target_window_end="2026-01-04T00:00:00Z",
            probability=0.2, model_sha256="d" * 64)
        with self.assertRaisesRegex(ValueError, "TACHYON_PREDICTION_NOT_MATURE"):
            tachyon.score_prospective_prediction(
                plan, outcome=0, finalized_at="2026-01-03T23:59:59Z")


    def test_positive_evidence_after_finalization_rejected(self):
        plan = tachyon.freeze_prospective_prediction(
            "p4", issued_at="2026-01-02T00:00:00Z", data_cutoff="2026-01-01T00:00:00Z",
            target_window_start="2026-01-03T00:00:00Z", target_window_end="2026-01-04T00:00:00Z",
            probability=.5, model_sha256="d"*64)
        late = event("event-1", "2026-01-03T00:00:00Z",
                     "2026-01-05T00:00:00Z", "2026-01-06T00:00:00Z")
        with self.assertRaisesRegex(ValueError, "TACHYON_TARGET_NOT_PROSPECTIVE"):
            tachyon.score_prospective_prediction(plan, outcome=1,
                finalized_at="2026-01-05T12:00:00Z", target_event=late)

    def test_historical_anchor_does_not_expose_withheld_events(self):
        a = event("event-1", "2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z")
        b = event("event-2", "2026-01-03T00:00:00Z", "2026-01-04T00:00:00Z", "2026-01-04T00:00:00Z")
        kw=dict(as_of="2026-01-02T00:00:00Z", replay_issued_at="2026-02-01T00:00:00Z", horizon_seconds=86400)
        full=tachyon.freeze_temporal_anchor([a,b], **kw)
        self.assertEqual(full,tachyon.freeze_temporal_anchor([a], **kw))
        self.assertEqual(full["known_event_ids"], ["event-1"])
        self.assertFalse(full["training_admission"])
        with self.assertRaisesRegex(ValueError, "TACHYON_HISTORICAL_ANCHOR_ORDER"):
            tachyon.freeze_temporal_anchor([a],as_of="2026-01-02T00:00:00Z",
                replay_issued_at="2026-01-02T00:00:00Z",horizon_seconds=86400)

class TestAnchorChoiceContracts(unittest.TestCase):
    def test_label_bias_abstains(self):
        from tools.tachyon_temporal_anchor_r2 import selection
        self.assertIsNone(selection([[1.,2.,3.],[3.,1.,2.],[2.,3.,1.]])["index"])

    def test_native_consistent_semantic_choice(self):
        from tools.tachyon_temporal_anchor_r2 import selection
        self.assertEqual(selection([[3.,1.,2.],[4.,1.,3.],[3.,1.,2.]])["index"],1)
        self.assertIsNone(selection([[1.,1.001,3.]]*3)["index"])

    def test_anchor_bridge_rejects_wrong_schema(self):
        from tools.tachyon_experience_bridge_r1 import propose_anchor
        with self.assertRaisesRegex(ValueError,"INVALID_ANCHOR_RECEIPT"):
            propose_anchor({"schema":"wrong"})

class TestSemanticCorpusPreflight(unittest.TestCase):
    def test_mirror_and_format_labels(self):
        from tools.tachyon_semantic_corpus_preflight_r3 import views
        x=views([123,456])
        self.assertEqual([v["label"] for v in x],["A","B","A","B"])
        self.assertEqual(len({v["prompt"] for v in x}),4)
        with self.assertRaisesRegex(ValueError,"PAIR"):
            views([123,123])

if __name__ == "__main__":
    unittest.main()
