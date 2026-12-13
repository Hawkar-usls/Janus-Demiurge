import base64
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from janus_model.extensions.temporal_address import seal
from tools import conductor_home_agape_nimb_r1 as binding


def git_blob(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


def no_new_resident_run_read(endpoint):
    if endpoint.endswith("/actions/workflows/335583792"):
        return {
            "id": binding.HOME_RESIDENT_WORKFLOW_ID,
            "path": binding.HOME_RESIDENT_WORKFLOW_PATH,
        }
    if endpoint.endswith("/runs?branch=main&status=completed&per_page=100"):
        return {"total_count": 1, "workflow_runs": []}
    raise AssertionError(endpoint)


class HomeAgapeNimbBindingTests(unittest.TestCase):
    def test_current_home_watermark_waits_without_replaying_closed_stimulus(self):
        def read(endpoint):
            if "/actions/" in endpoint:
                return no_new_resident_run_read(endpoint)
            if endpoint.endswith("/branches/janus%2Factivator-state"):
                return {"commit": {"sha": binding.HOME_BASE_COMMIT}}
            raise AssertionError(endpoint)

        result = binding.observe(read, eye_root=None)
        self.assertEqual(result["status"], "HOLD_NO_FRESH_HOME_STIMULUS")
        self.assertIsNone(result["home"])
        self.assertFalse(result["nimb"]["transfer_attempted"])
        self.assertEqual(result["gradient_updates_new"], 0)

    def test_modified_old_cycle_is_rejected_without_fetching_cycle_bytes(self):
        new_head = "a" * 40

        def read(endpoint):
            if "/actions/" in endpoint:
                return no_new_resident_run_read(endpoint)
            if endpoint.endswith("/branches/janus%2Factivator-state"):
                return {"commit": {"sha": new_head}}
            if "/compare/" in endpoint:
                return {
                    "status": "ahead",
                    "behind_by": 0,
                    "ahead_by": 1,
                    "changed_files": 1,
                    "files": [{
                        "filename": binding.CYCLE_PREFIX + binding.PREVIOUS_STIMULUS + ".json",
                        "status": "modified",
                    }],
                }
            raise AssertionError("cycle bytes must not be fetched: " + endpoint)

        with tempfile.TemporaryDirectory() as directory:
            result = binding.observe(read, eye_root=Path(directory))
        self.assertEqual(result["status"], "HOLD_HOME_CYCLE_MUTATION")
        self.assertFalse(result["nimb"]["transfer_attempted"])

    def test_fresh_home_cycle_is_bound_only_after_eye_r3_and_still_holds_task(self):
        stimulus = "stim-" + "a" * 64
        path = binding.CYCLE_PREFIX + stimulus + ".json"
        new_head = "b" * 40
        cycle = {
            "schema": "janus.constellation.cycle_receipt.v1",
            "stimulus_id": stimulus,
            "state": "CLOSED_AT_HOME",
            "dispatch_authorized": False,
            "external_effect_authorized": False,
            "event_id": "c" * 64,
            "cycle_receipt_hash": "d" * 64,
            "stimulus_receipt_hash": "e" * 64,
            "runtime_receipt_hash": "f" * 64,
            "model_digest": "1" * 64,
            "terminal": "JANUS_MODEL_BOUND_ROUTE_PROPOSED",
            "next_gate": "WAIT_FOR_NEW_FRESH_STIMULUS",
        }
        raw = json.dumps(cycle, sort_keys=True, separators=(",", ":")).encode()
        response = {
            "path": path,
            "type": "file",
            "encoding": "base64",
            "sha": git_blob(raw),
            "size": len(raw),
            "content": base64.b64encode(raw).decode(),
        }
        context = binding.read_inaihr_context()
        self.assertIsNotNone(context)
        eye = seal({
            "schema": "janus.inaihr.source_witness.eye_r3.v1",
            "context": context,
            "status": "SOURCE_WITNESS_ONLY__INDEPENDENT_TARGET_EXAM_HOLD",
            "training_admitted": False,
            "authority": False,
            "gradient_updates_new": 0,
            "gs_delta": 0,
            "routes": [{
                "candidate_id": "syn:7715ed2c382000f94f90",
                "source_registry_commit": "744bf7f506215d7c9688017c4c57f9e38ef7eaf8",
                "status": "SOURCE_BYTES_BOUND__TARGET_EXAM_HOLD",
                "training_admitted": False,
                "independent_target_exam": False,
                "sources": [
                    {
                        "path": name,
                        "observed_sha256": digest,
                        "graph_hash_matches_raw": True,
                        "status": "EXACT_SOURCE_BOUND",
                    }
                    for name, digest in {
                        "EYE/r3/generated/EYE-R3-RECEIPT.json":
                            "c18ddcbe908a9bc72a9e55520868725a8374b087fda9162622a7a71d74fdeb91",
                        "EYE/r3/generated/EYE-R3-MACHINE-CATALOG.json":
                            "75153600593d400355e2d625bde98286b31df6c79b3727f192d46a222a39b3c3",
                    }.items()
                ],
            }],
        })
        with tempfile.TemporaryDirectory() as directory:
            eye_root = Path(directory) / "eye"
            eye_root.mkdir()
            (eye_root / f"{context}.json").write_text(json.dumps(eye))

            def read(endpoint):
                if "/actions/" in endpoint:
                    return no_new_resident_run_read(endpoint)
                if endpoint.endswith("/branches/janus%2Factivator-state"):
                    return {"commit": {"sha": new_head}}
                if "/compare/" in endpoint:
                    return {
                        "status": "ahead",
                        "behind_by": 0,
                        "ahead_by": 1,
                        "changed_files": 1,
                        "files": [{"filename": path, "status": "added"}],
                    }
                if "/contents/" in endpoint:
                    return response
                raise AssertionError(endpoint)

            result = binding.observe(read, eye_root=eye_root)
        self.assertEqual(result["status"], "HOLD_AGAPE_FRESH_TARGET_TASK_REQUIRED")
        self.assertEqual(result["home"]["stimulus_id"], stimulus)
        self.assertEqual(result["eye_r3"]["context"], context)
        self.assertIsNone(result["agape"]["demand"])
        self.assertEqual(result["agape"]["policy"]["sha256"], binding.AGAPE_POLICY_SHA256)
        self.assertFalse(result["nimb"]["transfer_attempted"])
        self.assertEqual(result["nimb"]["demand_binding_required"]["stimulus_id"], stimulus)

    def test_new_resident_failure_becomes_source_bound_task_without_demand(self):
        run_id = 49146796667
        artifact_id = 16689846942
        source_commit = "a" * 40
        failure = {
            "schema": "janus.genesis.git_habitat.resident_cycle_failure.v1",
            "status": "FAILED_NOT_FOR_REMOTE_PROMOTION",
            "cycle_id": "cycle-00000210-4d65eb13c8c0",
            "failure_code": "CapabilityOutcomeUndetermined",
            "provider_failure_code": "RESIDENT_OLLAMA_HTTP_500",
            "capability_outcome_underlying_exception_type": "ResidentProviderError",
            "model_provider_call_may_have_been_entered": True,
            "automatic_retry_permission": False,
            "raw_exception_message_logged": False,
            "raw_model_output_logged": False,
            "raw_model_output_stored": False,
            "resident_choice_external_effect_executed": False,
        }
        pre = {
            "event_count": 632,
            "last_event_hash": "e" * 64,
            "pulse_count": 209,
            "sleep_count": 209,
            "wake_count": 209,
        }
        source_members = {
            "resident-live-run.json": json.dumps(failure).encode(),
            "resident-pre-state.json": json.dumps(pre).encode(),
            "ollama-version.txt": b"client version is 0.30.8\n",
            "ollama-list.txt": b"qwen2.5:0.5b-instruct-q4_K_M a8b0c5157701\n",
        }
        archive_stream = io.BytesIO()
        with zipfile.ZipFile(archive_stream, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, payload in source_members.items():
                archive.writestr("tmp/" + name, payload)
        archive_bytes = archive_stream.getvalue()
        artifact = {
            "id": artifact_id,
            "name": binding.HOME_RESIDENT_ARTIFACT_PREFIX + str(run_id),
            "expired": False,
            "size_in_bytes": len(archive_bytes),
            "digest": "sha256:" + hashlib.sha256(archive_bytes).hexdigest(),
            "workflow_run": {"id": run_id},
        }
        source_files = {}
        for path in (
            binding.HOME_RESIDENT_WORKFLOW_PATH,
            "tools/genesis_git_habitat_resident_provider.py",
            "tools/run_genesis_git_habitat_resident_cycle.py",
        ):
            content = (b"source bytes for " + path.encode())
            source_files[path] = {
                "path": path,
                "type": "file",
                "encoding": "base64",
                "sha": git_blob(content),
                "size": len(content),
                "content": base64.b64encode(content).decode(),
            }

        def read(endpoint):
            if endpoint.endswith("/actions/workflows/335583792"):
                return {
                    "id": binding.HOME_RESIDENT_WORKFLOW_ID,
                    "path": binding.HOME_RESIDENT_WORKFLOW_PATH,
                }
            if endpoint.endswith("/runs?branch=main&status=completed&per_page=100"):
                return {
                    "total_count": 1,
                    "workflow_runs": [{
                        "id": run_id,
                        "workflow_id": binding.HOME_RESIDENT_WORKFLOW_ID,
                        "head_branch": "main",
                        "event": "schedule",
                        "status": "completed",
                        "conclusion": "failure",
                        "head_sha": source_commit,
                        "head_repository": {"full_name": binding.HOME_RESIDENT_REPOSITORY},
                    }],
                }
            if endpoint.endswith(f"/actions/runs/{run_id}/artifacts"):
                return {"artifacts": [artifact]}
            if "/contents/" in endpoint:
                path = next(path for path in source_files if path in endpoint)
                return source_files[path]
            raise AssertionError(endpoint)

        with tempfile.TemporaryDirectory() as directory:
            result = binding.observe_resident_failure(
                read,
                receipt_root=Path(directory),
                downloader=lambda received_id: archive_bytes if received_id == artifact_id else b"",
            )

        self.assertEqual(result["source_kind"], "ACTIONS_ARTIFACT_FAILURE")
        self.assertEqual(result["run_id"], run_id)
        self.assertEqual(result["cycle_id"], failure["cycle_id"])
        self.assertIsNone(result["stimulus_id"])
        self.assertEqual(
            result["artifact_members"]["resident-live-run.json"]["sha256"],
            hashlib.sha256(source_members["resident-live-run.json"]).hexdigest(),
        )
        self.assertEqual(result["target_task"]["status"], "READY_FOR_AGENT_OWN_ATTEMPT")
        self.assertEqual(result["target_task"]["outcome"], None)
        self.assertEqual(result["target_task"]["evidence"]["workflow_commit"], source_commit)

    def test_previously_receipted_resident_run_is_not_replayed(self):
        run_id = 49146796667
        receipt = seal({
            "schema": "janus.home.agape.nimb.binding.r1",
            "run": "49200000000",
            "attempt": "1",
            "status": "HOLD_AGENT_OWN_ATTEMPT_REQUIRED",
            "eye_r3": {"receipt_sha256": "f" * 64},
            "agape": {
                "policy": {"sha256": binding.AGAPE_POLICY_SHA256},
                "fresh_target_task": {
                    "status": "READY_FOR_AGENT_OWN_ATTEMPT",
                    "source_event_id": "event-1",
                },
            },
            "home": {
                "source_kind": "ACTIONS_ARTIFACT_FAILURE",
                "run_id": run_id,
                "event_id": "event-1",
            },
        })

        def read(endpoint):
            if endpoint.endswith("/actions/workflows/335583792"):
                return {
                    "id": binding.HOME_RESIDENT_WORKFLOW_ID,
                    "path": binding.HOME_RESIDENT_WORKFLOW_PATH,
                }
            if endpoint.endswith("/runs?branch=main&status=completed&per_page=100"):
                return {
                    "total_count": 1,
                    "workflow_runs": [{
                        "id": run_id,
                        "workflow_id": binding.HOME_RESIDENT_WORKFLOW_ID,
                        "head_branch": "main",
                        "event": "schedule",
                        "status": "completed",
                        "conclusion": "failure",
                        "head_sha": "a" * 40,
                        "head_repository": {"full_name": binding.HOME_RESIDENT_REPOSITORY},
                    }],
                }
            raise AssertionError("a receipted run must not fetch its artifact: " + endpoint)

        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "49200000000-1.json").write_text(json.dumps(receipt))
            result = binding.observe_resident_failure(
                read,
                receipt_root=Path(directory),
            )
        self.assertIsNone(result)

    def test_partial_hold_remains_retryable_with_bounded_attempts(self):
        run_id = 49146796667
        receipt = seal({
            "schema": "janus.home.agape.nimb.binding.r1",
            "status": "HOLD_HOME_ACTIONS_ARTIFACT_MISSING_OR_AMBIGUOUS",
            "home": {"source_kind": "ACTIONS_ARTIFACT_FAILURE", "run_id": run_id},
        })
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "1.json").write_text(json.dumps(receipt))
            seen, holds = binding.known_resident_runs(root)
            self.assertNotIn(run_id, seen)
            self.assertEqual(holds[run_id], 1)

            for name in ("2.json", "3.json"):
                (root / name).write_text(json.dumps(receipt))

            def read(endpoint):
                if endpoint.endswith("/actions/workflows/335583792"):
                    return {"id": binding.HOME_RESIDENT_WORKFLOW_ID,
                            "path": binding.HOME_RESIDENT_WORKFLOW_PATH}
                if endpoint.endswith("/runs?branch=main&status=completed&per_page=100"):
                    return {"total_count": 1, "workflow_runs": [{
                        "id": run_id, "workflow_id": binding.HOME_RESIDENT_WORKFLOW_ID,
                        "head_branch": "main", "event": "schedule",
                        "status": "completed", "conclusion": "failure",
                        "head_sha": "a" * 40,
                        "head_repository": {"full_name": binding.HOME_RESIDENT_REPOSITORY},
                    }]}
                raise AssertionError("exhausted intake must not fetch artifacts")

            with self.assertRaisesRegex(binding.HomeEvidenceError, "HOLD_HOME_INTAKE_RETRY_BUDGET"):
                binding.observe_resident_failure(read, receipt_root=root)

            def read_newer(endpoint):
                if endpoint.endswith("/actions/workflows/335583792"):
                    return {"id": binding.HOME_RESIDENT_WORKFLOW_ID,
                            "path": binding.HOME_RESIDENT_WORKFLOW_PATH}
                if endpoint.endswith("/runs?branch=main&status=completed&per_page=100"):
                    return {"total_count": 2, "workflow_runs": [{
                        "id": candidate, "workflow_id": binding.HOME_RESIDENT_WORKFLOW_ID,
                        "head_branch": "main", "event": "schedule",
                        "status": "completed", "conclusion": "failure",
                        "head_sha": "a" * 40,
                        "head_repository": {"full_name": binding.HOME_RESIDENT_REPOSITORY},
                    } for candidate in (run_id + 1, run_id)]}
                if endpoint.endswith(f"/actions/runs/{run_id + 1}/artifacts"):
                    return {"artifacts": []}
                raise AssertionError(endpoint)

            with self.assertRaises(binding.HomeEvidenceError) as error:
                binding.observe_resident_failure(read_newer, receipt_root=root)
            self.assertEqual(error.exception.status, "HOLD_HOME_ACTIONS_ARTIFACT_MISSING_OR_AMBIGUOUS")
            self.assertEqual(error.exception.home["run_id"], run_id + 1)

    def test_run_scan_includes_older_pages_before_watermark(self):
        selected = binding.HOME_RESIDENT_RUN_WATERMARK + 1
        first_page = [{"id": selected + 101 - i} for i in range(100)]
        older = {
            "id": selected, "workflow_id": binding.HOME_RESIDENT_WORKFLOW_ID,
            "head_branch": "main", "event": "schedule", "status": "completed",
            "conclusion": "failure", "head_sha": "a" * 40,
            "head_repository": {"full_name": binding.HOME_RESIDENT_REPOSITORY},
        }

        def read(endpoint):
            if endpoint.endswith("/actions/workflows/335583792"):
                return {"id": binding.HOME_RESIDENT_WORKFLOW_ID,
                        "path": binding.HOME_RESIDENT_WORKFLOW_PATH}
            if endpoint.endswith("per_page=100"):
                return {"total_count": 101, "workflow_runs": first_page}
            if endpoint.endswith("per_page=100&page=2"):
                return {"total_count": 101, "workflow_runs": [older]}
            if endpoint.endswith(f"/actions/runs/{selected}/artifacts"):
                return {"artifacts": []}
            raise AssertionError(endpoint)

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(binding.HomeEvidenceError) as error:
                binding.observe_resident_failure(read, receipt_root=Path(directory))
        self.assertEqual(error.exception.status, "HOLD_HOME_ACTIONS_ARTIFACT_MISSING_OR_AMBIGUOUS")
        self.assertEqual(error.exception.home["run_id"], selected)

    def test_target_task_preserves_actual_provider_status(self):
        source = {
            "event_id": "event",
            "run_id": 1,
            "source_commit": "a" * 40,
            "artifact_id": 2,
            "artifact_sha256": "b" * 64,
            "artifact_members": {},
            "source_files": {},
            "failure": {
                "failure_code": "CapabilityOutcomeUndetermined",
                "provider_failure_code": "RESIDENT_OLLAMA_HTTP_429",
                "capability_outcome_underlying_exception_type": "ResidentProviderError",
                "model_provider_call_may_have_been_entered": True,
                "resident_choice_external_effect_executed": False,
            },
        }
        task = binding.target_task(source)
        self.assertIn("RESIDENT_OLLAMA_HTTP_429", task["known_facts"][0])
        self.assertNotIn("500", task["known_facts"][0])


if __name__ == "__main__":
    unittest.main()
