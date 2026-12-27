import copy
import unittest
from unittest.mock import patch
from tools import nimb_bounded_live_intake as m


class BoundedLiveTests(unittest.TestCase):
    def candidate(self, run, repo=m.n.REPO, attempt=1):
        ident = {"repository": repo, "workflow": ".github/workflows/real.yml",
                 "run": run, "attempt": attempt, "head": "a" * 40}
        root = m.r.intake.sha(ident)
        obj = m.r.seal({"schema": "janus.live_experience.candidate.r1",
            "root": root, "identity": ident, "run_metadata": {
                "created_at": "2026-12-22T00:00:00Z", "conclusion": "success"},
            "authority": False, "training_admitted": False, "independent_exam": False,
            "novelty_verified": False, "gs_delta": 0, "tasks": [{"task_id": "test-only"}]})
        return root, obj

    def report(self, objects, roots, run="100"):
        refs = m.queue_refs(objects)
        return m.r.seal({"schema": "janus.live_experience.intake.r1", "run": run, "attempt": "1",
            "roots": refs, "new_roots": roots, "candidate_groups": len(refs),
            "candidate_tasks": sum(x["tasks"] for x in refs), "archived_candidate_groups": len(objects),
            "authority": False, "training_admitted": False, "independent_exam": False,
            "gradient_updates_new": 0, "complete_cycles_credited": 0, "gs_delta": 0})

    def setUp(self):
        self.base = "b" * 40
        old, obj = self.candidate(1)
        self.objects = {old: obj}
        self.prior = self.report(self.objects, [old], "90")
        self.fresh, obj = self.candidate(2)
        self.external, obj2 = self.candidate(3, "Hawkar-usls/other")
        self.raw = {self.fresh: m.r.encoded(obj), self.external: m.r.encoded(obj2)}
        self.source = self.report({**self.objects, self.fresh: obj, self.external: obj2},
                                  [self.fresh, self.external])

    def bundle(self, source=None, raw=None):
        return m.bundle(self.base, "100", self.prior, self.objects,
                        m.r.encoded(self.source if source is None else source),
                        self.raw if raw is None else raw)

    def test_canonical_append_and_external_exact_archive(self):
        files, manifest = self.bundle()
        self.assertEqual(manifest["new_canonical_roots"], [self.fresh])
        self.assertEqual(files[m.CANDIDATE + self.fresh + ".json"], self.raw[self.fresh])
        self.assertNotIn(m.CANDIDATE + self.external + ".json", files)
        self.assertEqual(files[m.ARCHIVE + "100-1/candidates/" + self.external + ".json"],
                         self.raw[self.external])
        self.assertFalse(manifest["archive_only"][0]["independently_attested"])
        q = m.parse(files[m.ROOT + "latest.json"])
        self.assertEqual(q["candidate_groups"], 2)
        self.assertFalse(q["training_admitted"])

    def test_stale_existing_root_rejected(self):
        k = next(iter(self.objects))
        raw = {**self.raw, k: m.r.encoded(self.objects[k])}
        source = m.r.check(self.source)
        source["new_roots"] = [*source["new_roots"], k]
        with self.assertRaisesRegex(RuntimeError, "APPEND_ONLY"):
            self.bundle(m.r.seal(source), raw)

    def test_changed_report_queue_rejected(self):
        source = m.r.check(self.source)
        source["roots"] = source["roots"][:-1]
        with self.assertRaisesRegex(RuntimeError, "COLLECTOR_QUEUE_BIND"):
            self.bundle(m.r.seal(source))

    def test_future_or_retry_not_admitted(self):
        root, obj = self.candidate(101)
        report = self.report({**self.objects, root: obj}, [root])
        with self.assertRaisesRegex(RuntimeError, "OBSERVATION_SCOPE"):
            self.bundle(report, {root: m.r.encoded(obj)})
        root, obj = self.candidate(4, attempt=2)
        report = self.report({**self.objects, root: obj}, [root])
        self.assertEqual(self.bundle(report, {root: m.r.encoded(obj)}), ({}, None))

    def test_only_progressing_exact_data_merge_wakes(self):
        files, manifest = self.bundle()
        # External-only custody never triggers the targeted continuation.
        self.assertTrue(manifest["archive_only"])
        source = self.report({**self.objects, self.fresh: m.parse(self.raw[self.fresh])},
                             [self.fresh])
        files, manifest = self.bundle(source, {self.fresh:self.raw[self.fresh]})
        prior = m.parse(files[m.ROOT + "latest.json"])
        proof = {"scope":"EXACT_R8_SOURCE_ROUTING_ONLY", "authority":False,
                 "training_admitted":False, "independent_exam":False,
                 "before":{"failure":{"at_least_missing":4},"success":{"at_least_missing":0},
                           "matched_workflows":2},
                 "after":{"failure":{"at_least_missing":3},"success":{"at_least_missing":0},
                          "matched_workflows":2}}
        self.assertEqual(m.wake_mode(self.base, set(files), prior, manifest, proof), "data")
        self.assertEqual(m.wake_mode("c"*40, set(files), prior, manifest, proof), "hold")
        self.assertEqual(m.wake_mode(self.base, set(files)|{"other.py"}, prior, manifest, proof), "hold")
        self.assertEqual(m.wake_mode(self.base, set(files)|{m.WORKFLOW}, prior, manifest, proof), "hold")
        for missing in (0, 4, 5, True):
            q = copy.deepcopy(proof)
            q["after"]["failure"]["at_least_missing"] = missing
            self.assertEqual(m.wake_mode(self.base, set(files), prior, manifest, q), "hold")
        q = copy.deepcopy(proof)
        q["after"]["success"]["at_least_missing"] = 1
        self.assertFalse(m.progress_needed(q))
        q = copy.deepcopy(proof)
        q["training_admitted"] = True
        self.assertFalse(m.progress_needed(q))
        self.assertEqual(m.wake_mode(self.base, {m.WORKFLOW}, prior, manifest, proof), "code")

    def test_no_stage_on_untrusted_ref(self):
        with patch.dict(m.os.environ, {"GITHUB_REF": "refs/heads/other"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "WORKFLOW_SCOPE"):
                m.scope(("push",), m.WORKFLOW)


if __name__ == "__main__":
    unittest.main()
