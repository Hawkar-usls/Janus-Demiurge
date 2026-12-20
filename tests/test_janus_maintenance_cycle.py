import unittest

from tools.janus_maintenance_cycle import build_receipt, observe_workflow, WORKFLOWS


class MaintenanceCycleTests(unittest.TestCase):
    def test_successful_workflow_does_not_claim_native_training(self):
        rows = []
        for key, workflow in WORKFLOWS.items():
            rows.append({"key": key, "workflow": workflow,
                         "status": "LATEST_RUN_SUCCESS",
                         "latest": {"run_id": "123", "status": "completed",
                                    "conclusion": "success"}})
        receipt = build_receipt(rows, now="2026-12-20T12:00:00Z")
        item = next(x for x in receipt["cycle"]["improvement_queue"]
                    if x["kind"] == "VERIFY_REAL_NATIVE_WEIGHT_UPDATE")
        self.assertEqual(item["reason"], "WORKFLOW_SUCCESS_IS_NOT_TRAINING_PROOF")
        self.assertFalse(item["automatic_promotion"])
        self.assertFalse(receipt["authority"]["weight_write"])

    def test_failed_sentinel_creates_review_item_without_dispatch(self):
        rows = [{"key": key, "workflow": workflow,
                 "status": "LATEST_RUN_SUCCESS", "latest": {"run_id": "1"}}
                for key, workflow in WORKFLOWS.items()]
        rows[2]["status"] = "LATEST_RUN_FAILED"
        receipt = build_receipt(rows, now="2026-12-20T12:00:00Z")
        self.assertEqual(receipt["cycle"]["recovery_monitor"],
                         "SENTINEL_RECOVERY_REVIEW_REQUIRED")
        item = next(x for x in receipt["cycle"]["improvement_queue"]
                    if x["target"] == "recovery_a")
        self.assertFalse(item["automatic_repair"])
        self.assertFalse(receipt["authority"]["workflow_dispatch"])

    def test_observer_filters_pull_requests_and_uses_latest_main_run(self):
        data = [
            {"id": 999, "event": "pull_request", "head_branch": "feature",
             "status": "completed", "conclusion": "success"},
            {"id": 100, "event": "schedule", "head_branch": "main",
             "status": "completed", "conclusion": "failure",
             "created_at": "2026-12-20T11:00:00Z", "head_sha": "a" * 40},
        ]
        def fake_fetch(path, token):
            return data
        row = observe_workflow("conductor", "conductor.yml", "fake-token",
                               fetch=fake_fetch)
        self.assertEqual(row["latest"]["run_id"], "100")
        self.assertEqual(row["status"], "LATEST_RUN_FAILED")

    def test_authority_never_expands(self):
        rows = [{"key": key, "workflow": workflow,
                 "status": "UNKNOWN_NO_MAIN_RUN", "latest": None}
                for key, workflow in WORKFLOWS.items()]
        receipt = build_receipt(rows)
        self.assertFalse(receipt["authority"]["source_write"])
        self.assertFalse(receipt["authority"]["workflow_dispatch"])
        self.assertFalse(receipt["authority"]["candidate_promotion"])


if __name__ == "__main__":
    unittest.main()
