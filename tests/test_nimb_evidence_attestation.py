"""Independent attestation infrastructure fixtures; never training evidence."""
import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from tools.beacon_external_receiver import sha, seal
from tools import nimb_evidence_attestation as a


class ObservationAttestation(unittest.TestCase):
    def setUp(self):
        self.ident = {"repository": a.n.REPO, "workflow": ".github/workflows/example.yml",
                      "run": 12, "attempt": 1, "head": "a"*40}
        self.root = sha(self.ident)
        self.meta = {"id": 12, "run_attempt": 1, "path": self.ident["workflow"], "head_sha": "a"*40,
                     "head_branch": "main", "status": "completed", "conclusion": "failure",
                     "repository": {"full_name": a.n.REPO}, "head_repository": {"full_name": a.n.REPO},
                     "created_at": "2026-12-22T00:00:00Z"}
        self.jobs = {"total_count": 1, "jobs": [{"id": 23, "name": "check", "run_id": 12,
                     "status": "completed", "conclusion": "failure",
                     "steps": [{"number": 1, "name": "Prepare", "status": "completed", "conclusion": "success"},
                               {"number": 2, "name": "Verify", "status": "completed", "conclusion": "failure"}]}]}
        tasks = [{"task_id": sha([self.root, 23, i]), "input": {
                  "repository": a.n.REPO, "workflow": self.ident["workflow"], "run": 12, "attempt": 1,
                  "job": "check", "step": name, "step_number": i},
                  "observed_target": outcome, "target_kind": "EXACT_RECORDED_STEP_OUTCOME"}
                 for i, name, outcome in [(1, "Prepare", "success"), (2, "Verify", "failure")]]
        self.obj = seal({"schema": "janus.live_experience.candidate.r1", "root": self.root,
                         "identity": self.ident, "authority": False, "training_admitted": False,
                         "independent_exam": False, "novelty_verified": False, "gs_delta": 0,
                         "status": "SOURCE_REVERIFIED__TASK_CANDIDATES_PENDING_ADMISSION",
                         "run_metadata": {"conclusion": "failure", "created_at": self.meta["created_at"]},
                         "observed_jobs": [{"id": 23, "name": "check", "steps": [
                             {"number": 1, "name": "Prepare", "outcome": "success"},
                             {"number": 2, "name": "Verify", "outcome": "failure"}]}], "tasks": tasks})

    def fetch(self, endpoint):
        prefix = "repos/" + a.n.REPO + "/actions/runs/12/attempts/1"
        if endpoint == prefix:
            return self.meta
        if endpoint == prefix + "/jobs?per_page=50":
            return self.jobs
        self.fail("unexpected endpoint")

    def test_exact_source_and_task_reconstruction(self):
        receipt = a.candidate(self.obj, self.root, self.fetch)
        self.assertEqual(receipt["step_count"], 2)
        self.assertTrue(receipt["canonical_first_attempt"])

    def rebind_source(self, repo, head):
        value = copy.deepcopy(self.obj)
        value.pop("sha256")
        value["identity"] = {**value["identity"], "repository": repo, "head": head}
        root = sha(value["identity"])
        value["root"] = root
        for task in value["tasks"]:
            task["input"]["repository"] = repo
            task["task_id"] = sha([root, 23, task["input"]["step_number"]])
        self.meta.update(head_sha=head, repository={"full_name": repo},
                         head_repository={"full_name": repo})
        def external_fetch(endpoint):
            prefix = "repos/" + repo + "/actions/runs/12/attempts/1"
            if endpoint == prefix:
                return self.meta
            if endpoint == prefix + "/jobs?per_page=50":
                return self.jobs
            self.fail("unexpected endpoint")
        return seal(value), root, external_fetch

    def test_external_sha256_head_is_exact_observation_only(self):
        obj, root, fetch = self.rebind_source("Hawkar-usls/example", "b"*64)
        receipt = a.candidate(obj, root, fetch)
        self.assertEqual(receipt["step_count"], 2)
        self.assertFalse(receipt["canonical_first_attempt"])
        self.meta["head_sha"] = "c"*64
        with self.assertRaisesRegex(RuntimeError, "RUN_METADATA"):
            a.candidate(obj, root, fetch)

    def test_canonical_sha256_and_invalid_external_hash_rejected(self):
        for repo, head in ((a.n.REPO, "b"*64), ("Hawkar-usls/example", "b"*63),
                           ("Hawkar-usls/example", "z"*64)):
            obj, root, fetch = self.rebind_source(repo, head)
            with self.assertRaisesRegex(RuntimeError, "IDENTITY"):
                a.candidate(obj, root, fetch)

    def test_resealed_fabricated_label_omission_and_task_id_rejected(self):
        for mutate in (lambda o: o["tasks"][0].update(observed_target="failure"),
                       lambda o: o["tasks"].pop(),
                       lambda o: o["tasks"][0].update(task_id="f"*64),
                       lambda o: o["observed_jobs"][0]["steps"].pop()):
            value = copy.deepcopy(self.obj)
            value.pop("sha256")
            mutate(value)
            with self.assertRaisesRegex(RuntimeError, "OBSERVATION"):
                a.candidate(seal(value), self.root, self.fetch)

    def test_incomplete_jobs_and_wrong_source_rejected(self):
        self.jobs["total_count"] = 2
        with self.assertRaisesRegex(RuntimeError, "JOBS_INCOMPLETE"):
            a.candidate(self.obj, self.root, self.fetch)
        self.jobs["total_count"] = 1
        self.meta["run_attempt"] = 2
        with self.assertRaisesRegex(RuntimeError, "RUN_METADATA"):
            a.candidate(self.obj, self.root, self.fetch)

    def test_duplicate_json_key_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "DUPLICATE_JSON_KEY"):
            a.pairs([("authority", True), ("authority", False)])

    def test_attestation_bound_to_pr_and_no_training_or_review_authority(self):
        row = {"lane": "conductor", "run": "34", "attempt": "1", "source_sha": "b"*40,
               "proposal_sha": "c"*40, "tree_sha": "d"*40}
        path = a.ROOT + "candidates/" + self.root + ".json"
        latest, report = a.ROOT + "latest.json", a.ROOT + "34-1.json"
        queue = seal({"schema": "janus.live_experience.intake.r1", "run": "34", "attempt": "1",
                      "authority": False, "training_admitted": False, "independent_exam": False,
                      "gradient_updates_new": 0, "gs_delta": 0,
                      "new_roots": [self.root], "roots": [{"root": self.root,
                      "receipt_sha256": self.obj["sha256"], "tasks": 2,
                      "repository": a.n.REPO, "run": 12}]})
        data = {path: self.obj, latest: queue, report: queue}
        with patch.object(a.n, "git", return_value=SimpleNamespace(stdout=b"")):
            proof = a.attest(row, set(data), "e"*40, "1254", self.fetch, lambda h,p:data[p])
            self.assertEqual(proof["head"], row["proposal_sha"])
            self.assertEqual(proof["pr"], "1254")
            self.assertFalse(proof["human_review"])
            self.assertFalse(proof["merge_authority"])
            self.assertFalse(proof["training_authority"])
            self.assertFalse(proof["independent_exam"])
            with self.assertRaisesRegex(RuntimeError, "INTAKE_SCOPE"):
                a.attest(row, set(data)|{a.ROOT+"unexpected.json"}, "e"*40, "1254",
                         self.fetch, lambda h,p:data[p])
        with patch.object(a.n, "git", return_value=SimpleNamespace(stdout=b"existing")):
            with self.assertRaisesRegex(RuntimeError, "IMMUTABLE_PATH"):
                a.attest(row, set(data), "e"*40, "1254", self.fetch, lambda h,p:data[p])


    def test_recovery_external_timestamp_conflict_is_archive_only_not_admitted(self):
        canonical_meta = copy.deepcopy(self.meta)
        external, other, _ = self.rebind_source("Hawkar-usls/example", "b"*64)
        external_meta = copy.deepcopy(self.meta)
        external_meta["created_at"] = "2026-12-22T00:00:01Z"
        self.meta = canonical_meta
        row = {"lane":"conductor","run":"34","attempt":"1","source_sha":"b"*40,
               "proposal_sha":"c"*40,"tree_sha":"d"*40}
        latest, report = a.ROOT+"latest.json",a.ROOT+"34-1.json"
        objs = {self.root:self.obj, other:external}
        queue=seal({"schema":"janus.live_experience.intake.r1","run":"34","attempt":"1",
                    "authority":False,"training_admitted":False,"independent_exam":False,
                    "gradient_updates_new":0,"gs_delta":0,"new_roots":list(objs),
                    "roots":[{"root":k,"receipt_sha256":v["sha256"],"tasks":len(v["tasks"]),
                              "repository":v["identity"]["repository"],"run":12} for k,v in objs.items()]})
        data={a.ROOT+"candidates/"+k+".json":v for k,v in objs.items()}
        data.update({latest:queue,report:queue})
        calls=[]
        def fetch(endpoint):
            if endpoint.startswith("repos/Hawkar-usls/example/"):
                calls.append(endpoint)
                return external_meta
            return self.fetch(endpoint)
        with patch.object(a.n,"git",return_value=SimpleNamespace(stdout=b"")):
            with self.assertRaisesRegex(RuntimeError,"RUN_METADATA"):
                a.attest(row,set(data),"e"*40,"1258",fetch,lambda h,p:data[p])
            self.assertTrue(calls)
            calls.clear()
            proof=a.attest(row,set(data),"e"*40,0,fetch,lambda h,p:data[p],
                           canonical_recovery_only=True)
            self.assertEqual(calls,[])
            self.assertEqual([v["root"] for v in proof["evidence"]],[self.root])
            self.assertEqual(proof["archive_only"][0]["root"],other)
            self.assertFalse(proof["archive_only"][0]["independently_attested"])
            self.assertFalse(proof["training_authority"] or proof["merge_authority"])
            self.meta["created_at"]="2026-12-22T00:00:01Z"
            with self.assertRaisesRegex(RuntimeError,"RUN_METADATA"):
                a.attest(row,set(data),"e"*40,0,fetch,lambda h,p:data[p],
                         canonical_recovery_only=True)
