"""P0 discovery regression tests: API contract fixtures only, no training."""
import unittest
from tools import conductor_live_experience_intake_r1 as intake
from tools.beacon_external_receiver import sha


REPO = intake.DIRECT_REPO
A = ".github/workflows/a.yml"
B = ".github/workflows/b.yml"
C = ".github/workflows/c.yml"
CUT = intake.event_time("2026-12-16T00:00:00Z")
DATE = "2026-12-17T00:00:00Z"


def control(workflow, head, run):
    identity = {"repository": REPO, "workflow": workflow, "head": head,
                "run": run, "attempt": 1}
    return {"identity": identity, "root": sha(identity), "sha256": sha([identity]),
            "run_metadata": {"conclusion": "success", "created_at": DATE}}


def failed_run(run=42, workflow=B, head="c"*40, **overrides):
    return dict({"id": run, "path": workflow, "head_sha": head,
                 "run_attempt": 1, "head_branch": "main", "status": "completed",
                 "conclusion": "failure", "repository": {"full_name": REPO},
                 "head_repository": {"full_name": REPO}, "created_at": DATE,
                 "updated_at": DATE}, **overrides)


def job_packet(run=42, failed="Run check"):
    return {"total_count": 1, "jobs": [{"id": 123, "run_id": run,
               "status": "completed", "conclusion": "failure", "name": "ci",
               "steps": [{"number": 1, "name": "Prepare", "status": "completed",
                          "conclusion": "success"},
                         {"number": 2, "name": failed, "status": "completed",
                          "conclusion": "failure"}]}]}


class CanonicalReverseTests(unittest.TestCase):
    def setUp(self):
        self.a = control(A, "a"*40, 1)
        self.b = control(B, "b"*40, 2)
        self.seen = {v["root"]: v for v in (self.a, self.b)}
        self.calls = []

    def run_probe(self, listing, *, wide=True, mismatch=False, **options):
        target = failed_run()
        def api(endpoint):
            self.calls.append(endpoint)
            if "?branch=main&status=failure" in endpoint:
                return {"workflow_runs": listing}
            if endpoint.endswith("/attempts/1/jobs?per_page=50"):
                repeated = self.calls.count(endpoint) > 1
                return job_packet(failed="Different" if mismatch and repeated else "Run check")
            if endpoint.endswith("/actions/runs/42"):
                return target
            raise AssertionError(endpoint)
        return intake.fresh_failure_controls(
            self.seen, {"sha256": "0"*64}, CUT, max_reads=4, history={},
            read_api=api, repository_scope=REPO, canonical_wide=wide, **options)

    def test_exact_probe_misses_other_family(self):
        out, holds, reads, probe = self.run_probe([failed_run()], wide=False)
        self.assertEqual((out, holds, reads, probe), ([], [], 1, [REPO, A]))
        self.assertIn("/workflows/a.yml/runs?", self.calls[0])

    def test_wide_probe_finds_other_family_in_same_four_reads(self):
        out, holds, reads, probe = self.run_probe([failed_run()])
        self.assertEqual((len(out), holds, reads, probe), (1, [], 4, [REPO, B]))
        self.assertEqual(len(set(self.calls)), 3)  # exact jobs reread
        self.assertIn("/actions/runs?branch=main&status=failure&per_page=100", self.calls[0])
        obj = out[0]
        intake.validate_candidate(obj, obj["root"])
        self.assertEqual(obj["archive_discovery"]["control_root"], self.b["root"])
        self.assertEqual(obj["archive_discovery"]["listing_scope"], "CANONICAL_REPOSITORY")
        self.assertEqual({row["observed_target"] for row in obj["tasks"]}, {"success", "failure"})
        self.assertFalse(obj["authority"])
        self.assertFalse(obj["independent_exam"])
        self.assertFalse(obj["training_admitted"])

    def test_scope_and_independence_still_fail_closed(self):
        candidates = [
            failed_run(workflow=C),  # no matched canonical success
            failed_run(run_attempt=2),
            failed_run(head="a"*40),  # head already present in another workflow
            failed_run(head_repository={"full_name": "other/repo"}),
            failed_run(repository={"full_name": "other/repo"}),
            failed_run(created_at="2026-12-16T00:00:00Z"),
            failed_run(head_branch="topic"),
            failed_run(conclusion="success"),
        ]
        out, holds, reads, probe = self.run_probe(candidates)
        self.assertEqual((out, holds, reads), ([], [], 1))

    def test_skip_and_known_source(self):
        out, holds, reads, probe = self.run_probe([failed_run()], skip_probes=[(REPO, B)])
        self.assertEqual((out, holds, reads), ([], [], 1))
        self.calls.clear()
        known = control(B, "c"*40, 42)
        known["run_metadata"]["conclusion"] = "failure"
        self.seen[known["root"]] = known
        out, holds, reads, probe = self.run_probe([failed_run()])
        self.assertEqual((out, holds, reads), ([], [], 1))

    def test_changed_exact_job_observation_rejected(self):
        out, holds, reads, probe = self.run_probe([failed_run()], mismatch=True)
        self.assertEqual((out, reads), ([], 4))
        self.assertIn("FAILED_STEPS_MISMATCH", holds[0]["reason"])

    def test_no_read_without_full_capture_budget(self):
        out, holds, reads, probe = intake.fresh_failure_controls(
            self.seen, {}, CUT, max_reads=3, history={}, repository_scope=REPO,
            canonical_wide=True, read_api=lambda _: self.fail("unexpected read"))
        self.assertEqual((out, holds, reads, probe), ([], [], 0, None))
