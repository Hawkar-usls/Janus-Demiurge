import json
import tempfile
import unittest
from pathlib import Path

from janus_model.extensions.temporal_address import verified
from tools import conductor_home_agape_nimb_r1 as home_binding
from tools import conductor_home_agent_attempt_r1 as attempt


class HomeAgentAttemptTests(unittest.TestCase):
    def test_prompt_is_source_grounded_and_fits_the_current_context(self):
        prompt = attempt.prompt_for({
            "failure": {"provider_failure_code": "RESIDENT_OLLAMA_HTTP_500"}
        })
        self.assertIn("RESIDENT_OLLAMA_HTTP_500", prompt)
        self.assertIn("inference unknown", prompt)
        self.assertIn("retry=NO", prompt)
        self.assertLessEqual(len(prompt.encode("ascii")) + 1, 128)

    def test_unrelated_r7_threshold_cannot_create_a_home_task_demand(self):
        policy = attempt.read_json(attempt.POLICY_PATH)
        assessment = attempt.assess_demand(1e6, policy)
        self.assertIsNone(assessment["demand"])
        self.assertEqual(
            assessment["status"], "HOLD_TASK_SPECIFIC_CALIBRATION_UNAVAILABLE"
        )
        self.assertFalse(assessment["threshold_comparison_performed"])
        self.assertEqual(
            assessment["r7_reference"]["task_id"], "R71-GENESIS-SYMBIOSIS"
        )
        self.assertTrue(verified(policy))

    def test_task_loader_binds_home_event_artifact_and_r3_receipt(self):
        source = {
            "source_kind": "ACTIONS_ARTIFACT_FAILURE",
            "event_id": "home-event-1",
            "run_id": 49146796667,
            "artifact_id": 16689846942,
            "source_commit": "a" * 40,
            "artifact_sha256": "a" * 64,
            "failure": {
                "failure_code": "CapabilityOutcomeUndetermined",
                "provider_failure_code": "RESIDENT_OLLAMA_HTTP_500",
                "capability_outcome_underlying_exception_type": "ResidentProviderError",
                "model_provider_call_may_have_been_entered": True,
                "resident_choice_external_effect_executed": False,
            },
            "artifact_members": {
                "resident-live-run.json": {"sha256": "e" * 64, "size_bytes": 100}
            },
            "source_files": {},
        }
        task = home_binding.target_task(source)
        receipt = home_binding.seal({
            "schema": "janus.home.agape.nimb.binding.r1",
            "home": source,
            "eye_r3": {"receipt_sha256": "f" * 64},
            "agape": {
                "fresh_target_task": task,
                "policy": {"sha256": home_binding.AGAPE_POLICY_SHA256},
            },
            "authority": False,
            "gradient_updates_new": 0,
            "gs_delta": 0,
        })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "binding.json"
            path.write_text(json.dumps(receipt))
            home, loaded_task = attempt.task_from_receipt(path)
        self.assertEqual(home["event_id"], source["event_id"])
        self.assertEqual(loaded_task["task_id"], task["task_id"])

    def test_prior_attempt_requires_its_conductor_run_provenance(self):
        task_id = "a" * 64
        receipt = home_binding.seal({
            "schema": "janus.home.agent_attempt.r1",
            "run": "49200000000",
            "attempt": "1",
            "task_id": task_id,
            "binding_receipt_sha256": "b" * 64,
            "parent_result_sha256": "c" * 64,
            "parent_plan_sha256": "d" * 64,
            "recipient_archive_sha256": "e" * 64,
            "recipient_tensor_sha256": "f" * 64,
            "donor_archive_sha256_expected": "1" * 64,
            "donor_tensor_sha256": "2" * 64,
            "authority": False,
            "weights_unchanged": True,
            "optimizer_updates_new": 0,
            "gradient_updates_new": 0,
        })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "49200000000-1-agent.json"
            path.write_text(json.dumps(receipt))
            self.assertEqual(attempt.prior_attempt(Path(directory), task_id), receipt)

            path.write_text(json.dumps(home_binding.seal({
                key: value for key, value in receipt.items()
                if key not in {"run", "attempt", "sha256"}
            })))
            with self.assertRaisesRegex(ValueError, "PRIOR_ATTEMPT_INVALID"):
                attempt.prior_attempt(Path(directory), task_id)

    def test_approval_retry_requires_completed_zero_job_predecessor(self):
        run_id = "49150991475"
        sha = "a" * 40
        prefix = f"repos/Hawkar-usls/Janus-Demiurge/actions/runs/{run_id}/attempts/1"
        previous = {
            "id": int(run_id), "run_attempt": 1, "head_sha": sha,
            "status": "completed", "conclusion": "action_required",
        }

        def reader(endpoint):
            return {
                prefix: previous,
                prefix + "/jobs?per_page=100": {"total_count": 0, "jobs": []},
            }.get(endpoint)

        self.assertEqual(attempt.approval_only_predecessors(run_id, "1", sha, reader), [])
        self.assertEqual(
            attempt.approval_only_predecessors(run_id, "2", sha, reader),
            [{"attempt": 1, "conclusion": "action_required", "jobs": 0}],
        )
        previous["conclusion"] = "failure"
        with self.assertRaisesRegex(ValueError, "PRIOR_ATTEMPT_MAY_HAVE_RUN"):
            attempt.approval_only_predecessors(run_id, "2", sha, reader)
        previous["conclusion"] = "action_required"
        with self.assertRaisesRegex(ValueError, "PRIOR_ATTEMPT_MAY_HAVE_RUN"):
            attempt.approval_only_predecessors(run_id, "2", sha, lambda _: None)

        def jobs_existed(endpoint):
            if endpoint == prefix:
                return previous
            return {"total_count": 1, "jobs": [{"id": 123}]}

        with self.assertRaisesRegex(ValueError, "PRIOR_ATTEMPT_MAY_HAVE_RUN"):
            attempt.approval_only_predecessors(run_id, "2", sha, jobs_existed)


if __name__ == "__main__":
    unittest.main()
