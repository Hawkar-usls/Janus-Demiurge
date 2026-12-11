"""Independent Git remote tests for immutable queue rollover and restoration."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import subprocess
import tempfile
import unittest

from daddy_keymaster.git_cas_queue import (
    BRANCH, STATE_PATH, GitCAS, empty, enqueue, claim,
    checkpoint, complete,
)
from daddy_keymaster.queue_rotation import (
    HEAD_PATH, ARCHIVE_DIR, MARKER_DIR, _plan, _read_at,
    _archive_context, rotate_once, rotate_if_ready, status,
)

A = hashlib.sha256(b"commit-a").hexdigest()
B = hashlib.sha256(b"commit-b").hexdigest()
NOW = "2026-10-31T12:00:00Z"
LATER = "2026-10-31T12:06:00Z"


def git(*args):
    return subprocess.run(["git", *map(str,args)], check=True,
                          text=True, capture_output=True, timeout=30).stdout.strip()


def try_rotate(repo, source):
    try:
        return rotate_once(GitCAS(repo, branch=BRANCH), source)["status"]
    except Exception as exc:
        # Expose error classification instead of suppressing an unknown failure.
        return "ERROR:" + type(exc).__name__ + ":" + str(exc)[:100]


class RotationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        bare = self.folder / "bare.git"
        seed = self.folder / "seed"
        git("init", "--bare", bare)
        git("init", seed)
        git("-C", seed, "config", "user.name", "JANUS")
        git("-C", seed, "config", "user.email", "janus@localhost")
        p = seed / STATE_PATH
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(empty(), sort_keys=True)+"\n")
        (seed / ".gitignore").write_text(
            "state/archive_segments/\nstate/processed_sources/\nstate/relay_archive_head.json\n"
        )
        git("-C", seed, "add", ".gitignore", STATE_PATH)
        git("-C", seed, "commit", "-m", "initial queue")
        git("-C", seed, "remote", "add", "origin", bare)
        git("-C", seed, "push", "origin", "HEAD:refs/heads/"+BRANCH)
        self.a = self.clone(bare, "a")
        self.b = self.clone(bare, "b")

    def clone(self, bare, name):
        path = self.folder / name
        git("clone", "--branch", BRANCH, bare, path)
        return GitCAS(path, branch=BRANCH)

    def update(self, store, f):
        head, state = store.read()
        new = f(state)
        store.compare_and_swap(head, state, new)
        return new

    def enqueue_one(self):
        self.update(self.a, lambda s: enqueue(s, "test-a", "contract_test", A))

    def complete_one(self):
        self.enqueue_one()
        token = None
        head, state = self.a.read()
        state, token = claim(state, "worker-a", ["contract_test"], 1, now=NOW)
        self.a.compare_and_swap(head, self.a.read()[1], state)
        self.update(self.b, lambda s: checkpoint(s, token, A, now=NOW))
        self.update(self.a, lambda s: complete(s, token, B, now=NOW))

    def test_atomic_archive_and_new_queue_with_marker(self):
        self.complete_one()
        old_head, previous = self.b.read()
        self.assertEqual(previous["epoch"], 4)
        result = rotate_once(self.a, B)
        self.assertEqual(result["status"], "ARCHIVED_ATOMIC_AND_RESET")
        self.assertEqual(result["segment"], 1)
        head, current = self.b.read()
        self.assertEqual(current, empty())
        self.assertNotEqual(head, old_head)
        serial, digest, _ = _archive_context(self.b, head)
        self.assertEqual(serial, 1)
        archive = _read_at(self.b.repo, head, ARCHIVE_DIR+"/00000001.json")
        self.assertEqual(archive["queue"], previous)
        self.assertEqual(archive["receipt_sha256"], digest)
        self.assertEqual(status(self.b, A)["current_already_archived"], True)
        self.assertEqual(status(self.b, B)["current_already_archived"], False)
        self.assertEqual(rotate_once(self.b, B)["status"], "EMPTY")
        self.update(self.b, lambda s: enqueue(s, "test-b", "contract_test", B))
        self.assertEqual(self.a.read()[1]["epoch"], 1)

    def test_unresolved_lease_never_rotates(self):
        self.enqueue_one()
        head, state = self.a.read()
        new, token = claim(state, "worker-a", ["contract_test"], 1, now=NOW)
        self.a.compare_and_swap(head, state, new)
        before = self.a.read()[0]
        self.assertEqual(rotate_once(self.b, B)["status"], "UNRESOLVED_LEASE")
        self.assertEqual(self.a.read()[0], before)

    def test_stale_parallel_archive_only_one_commit(self):
        self.complete_one()
        with ProcessPoolExecutor(max_workers=2) as pool:
            f = [pool.submit(try_rotate, store.repo, B)
                 for store in (self.a, self.b)]
            statuses = [v.result(timeout=45) for v in f]
        self.assertEqual(statuses.count("ARCHIVED_ATOMIC_AND_RESET"), 1, statuses)
        # Other contender either observed EMPTY or failed CAS.
        self.assertEqual(_archive_context(self.a, self.a.read()[0])[0], 1)
        self.assertEqual(self.a.read()[1], empty())

    def test_second_segment_links_to_prior_digest(self):
        self.complete_one()
        first = rotate_if_ready(self.a, B)
        self.assertEqual(first["segment"], 1)
        self.update(self.a, lambda s: enqueue(s, "test-b", "contract_test", B))
        h, s = self.a.read()
        next_state, tok = claim(s, "worker-b", ["contract_test"], 1, now=NOW)
        self.a.compare_and_swap(h, s, next_state)
        self.update(self.a, lambda s: checkpoint(s, tok, B, now=NOW))
        self.update(self.a, lambda s: complete(s, tok, A, now=NOW))
        result = rotate_if_ready(self.b, hashlib.sha256(b"commit-c").hexdigest())
        self.assertEqual(result["segment"], 2)
        head, state = self.a.read()
        serial, digest, _ = _archive_context(self.a, head)
        self.assertEqual(serial, 2)
        seg2 = _read_at(self.a.repo, head, f"{ARCHIVE_DIR}/00000002.json")
        self.assertEqual(seg2["previous_segment_digest_sha256"], first["archive_sha256"])
        self.assertEqual(seg2["receipt_sha256"], digest)
        self.assertEqual(state, empty())

    def test_real_bounded_prepare_rotates_and_never_reruns_archived_sha(self):
        from daddy_keymaster.bounded_ci import prepare, take
        from daddy_keymaster.git_cas_queue import checkpoint, complete
        source_a = {"GITHUB_SHA": "a"*40, "GITHUB_RUN_ID": "41111111111"}
        source_b = {"GITHUB_SHA": "b"*40, "GITHUB_RUN_ID": "42222222222"}
        first = prepare(self.a, source_a, now=NOW)
        self.assertEqual(first["queued"], 2)
        for arch in ("X64", "ARM64"):
            token = take(self.a, source_a, arch, now=NOW)
            self.assertIsNotNone(token)
            self.update(self.a, lambda s, token=token:
                        checkpoint(s, token, A, now=NOW))
            self.update(self.a, lambda s, token=token:
                        complete(s, token, B, now=NOW))
        before = self.a.read()[1]
        self.assertEqual(before["epoch"], 8)
        new = prepare(self.b, source_b, now=NOW)
        self.assertEqual(new["queued"], 2)
        self.assertEqual(self.a.read()[1]["epoch"], 2)
        self.assertEqual(_archive_context(self.a, self.a.read()[0])[0], 1)
        archived_source = hashlib.sha256(source_a["GITHUB_SHA"].encode()).hexdigest()
        self.assertTrue(status(self.a, archived_source)["current_already_archived"])
        reverted = prepare(self.a, source_a, now=NOW)
        self.assertEqual(reverted["status"], "VERSION_ALREADY_ARCHIVED")
        self.assertEqual(reverted["queued"], 0)
        self.assertIsNone(take(self.a, source_a, "X64", now=NOW))
        self.assertIsNone(take(self.b, source_a, "ARM64", now=NOW))
        # Stale historical job must never archive/skip source B's queue.
        self.assertEqual(_archive_context(self.a, self.a.read()[0])[0], 1)

    def test_fresh_worker_can_recover_full_archive_chain_without_memory(self):
        # All workers are independently cloned, as on ephemeral GitHub VMs.
        # Source A's terminal-only checkpoint must be archived before a new
        # source B wave; a fresh clone must not depend on worker A memory.
        from daddy_keymaster.bounded_ci import prepare, take
        env_a = {"GITHUB_SHA": "a" * 40, "GITHUB_RUN_ID": "41111111111"}
        env_b = {"GITHUB_SHA": "b" * 40, "GITHUB_RUN_ID": "42222222222"}
        env_c = {"GITHUB_SHA": "c" * 40, "GITHUB_RUN_ID": "43333333333"}
        source_a = hashlib.sha256(env_a["GITHUB_SHA"].encode()).hexdigest()
        source_b = hashlib.sha256(env_b["GITHUB_SHA"].encode()).hexdigest()

        self.assertEqual(prepare(self.a, env_a, now=NOW)["queued"], 2)
        for arch in ("X64", "ARM64"):
            token = take(self.a, env_a, arch, now=NOW)
            self.assertIsNotNone(token)
            self.update(self.a, lambda state, t=token: checkpoint(state, t, A, now=NOW))
            self.update(self.b, lambda state, t=token: complete(state, t, B, now=NOW))

        # The old worker process and clone may disappear here. B's first
        # clean instance sees the exact same Git-CAS branch and its archive.
        fresh_b = self.clone(self.folder / "bare.git", "fresh-b")
        result = prepare(fresh_b, env_b, now=NOW)
        self.assertEqual(result["queued"], 2)
        self.assertEqual(_archive_context(fresh_b, fresh_b.read()[0])[0], 1)
        self.assertTrue(status(fresh_b, source_a)["current_already_archived"])
        before_old_replay = fresh_b.read()[0]
        self.assertEqual(prepare(fresh_b, env_a, now=NOW)["status"],
                         "VERSION_ALREADY_ARCHIVED")
        self.assertEqual(fresh_b.read()[0], before_old_replay)
        self.assertIsNone(take(fresh_b, env_a, "X64", now=NOW))
        self.assertEqual(len(fresh_b.read()[1]["tasks"]), 2)
        self.assertTrue(all(row["state"] == "QUEUED"
                            for row in fresh_b.read()[1]["tasks"].values()))

        # Fresh worker C (no hidden session state) sees B's durable queue,
        # finishes both allowed tasks, and advances to a second archive.
        fresh_c = self.clone(self.folder / "bare.git", "fresh-c")
        for arch in ("X64", "ARM64"):
            token = take(fresh_c, env_b, arch, now=NOW)
            self.assertIsNotNone(token)
            self.update(fresh_c, lambda state, t=token: checkpoint(state, t, B, now=NOW))
            self.update(fresh_c, lambda state, t=token: complete(state, t, A, now=NOW))

        fresh_d = self.clone(self.folder / "bare.git", "fresh-d")
        self.assertEqual(prepare(fresh_d, env_c, now=NOW)["queued"], 2)
        head, queue = fresh_d.read()
        self.assertEqual(_archive_context(fresh_d, head)[0], 2)
        first = _read_at(fresh_d.repo, head, f"{ARCHIVE_DIR}/00000001.json")
        second = _read_at(fresh_d.repo, head, f"{ARCHIVE_DIR}/00000002.json")
        self.assertEqual(second["previous_segment_digest_sha256"], first["receipt_sha256"])
        self.assertTrue(status(fresh_d, source_b)["current_already_archived"])
        self.assertTrue(status(fresh_d, source_a)["current_already_archived"])
        self.assertEqual(len(queue["tasks"]), 2)
        self.assertTrue(all(t["state"] == "QUEUED" for t in queue["tasks"].values()))

    def test_bounded_prepare_refuses_to_archive_live_old_lease(self):
        from daddy_keymaster.bounded_ci import prepare, take
        env = {"GITHUB_SHA":"a"*40,"GITHUB_RUN_ID":"41111111111"}
        prepare(self.a, env, now=NOW)
        token = take(self.a, env, "X64", now=NOW)
        self.assertIsNotNone(token)
        with self.assertRaisesRegex(ValueError, "DADDY_ARCHIVE_UNCERTAIN_LEASE_HOLD"):
            prepare(self.b, {**env,"GITHUB_SHA":"b"*40}, now=NOW)
        self.assertEqual(self.a.read()[1]["tasks"][token["task_id"]]["state"], "LEASED")

    def test_expired_old_lease_is_quarantined_before_archive_gate(self):
        from daddy_keymaster.bounded_ci import prepare, take
        env = {"GITHUB_SHA": "a"*40, "GITHUB_RUN_ID": "41111111111"}
        newer = {**env, "GITHUB_SHA": "b"*40}
        prepare(self.a, env, now=NOW)
        token = take(self.a, env, "X64", now=NOW)
        self.assertIsNotNone(token)
        before_head, before = self.a.read()
        with self.assertRaisesRegex(ValueError, "DADDY_ARCHIVE_UNCERTAIN_LEASE_HOLD"):
            prepare(self.b, newer, now=LATER)
        head, held = self.a.read()
        self.assertNotEqual(before_head, head)
        self.assertEqual(held["epoch"], before["epoch"] + 1)
        self.assertEqual(held["tasks"][token["task_id"]]["state"], "HOLD")
        self.assertIsNone(held["tasks"][token["task_id"]]["result_sha256"])
        self.assertEqual(set(held["tasks"]), set(before["tasks"]))
        self.assertEqual(_archive_context(self.a, head)[0], 0)
        with self.assertRaisesRegex(ValueError, "DADDY_ARCHIVE_UNCERTAIN_LEASE_HOLD"):
            prepare(self.b, newer, now=LATER)
        self.assertEqual(self.a.read()[0], head)

    def test_real_lost_ci_retirement_preserves_uncertainty(self):
        from daddy_keymaster.git_cas_queue import retire_known_lost_ci, verify, LOST_CI_TASK, _append, LOST_CI_DISPOSITION
        from daddy_keymaster.owner_node.verify_snapshot import verify_queue
        # Exact historical Git state fb204eda2f7ab49d631fa572d7cb002fc8c8e6ab.
        prior = json.loads("{\"epoch\":7,\"events\":[{\"detail\":{\"cpu\":1,\"kind\":\"contract_test\",\"max_seconds\":300,\"priority\":2,\"source_sha256\":\"46ac9db28000bb6fbcfc6b67c430b96a34600f0b08e2bd6b6b5d9c70cb8ccbdd\"},\"event_sha256\":\"a78d75e7aad83082f6a657e98ebb54b250e3c234c6f650b8b3380d52c5af5a06\",\"kind\":\"ENQUEUE\",\"previous_sha256\":\"0000000000000000000000000000000000000000000000000000000000000000\",\"seq\":1,\"task_id\":\"ci-contract-add40c8a39bde3459f38e1598c4651e2da0fc301\"},{\"detail\":{\"cpu\":1,\"kind\":\"pure_module_eval\",\"max_seconds\":300,\"priority\":1,\"source_sha256\":\"46ac9db28000bb6fbcfc6b67c430b96a34600f0b08e2bd6b6b5d9c70cb8ccbdd\"},\"event_sha256\":\"f12f48428f1c6a97d77939cb7afbcac153e02cdd6c27a2091cfa724eea92fdda\",\"kind\":\"ENQUEUE\",\"previous_sha256\":\"a78d75e7aad83082f6a657e98ebb54b250e3c234c6f650b8b3380d52c5af5a06\",\"seq\":2,\"task_id\":\"ci-eval-add40c8a39bde3459f38e1598c4651e2da0fc301\"},{\"detail\":{\"generation\":1,\"holder\":\"gha-43591356101-arm64\",\"lease_until\":\"2026-11-14T11:49:10Z\"},\"event_sha256\":\"bf92fcddcdb37c36718addff653d2b23bb4def2cdf1a3aa7d9f76d79b0f963c6\",\"kind\":\"CLAIM\",\"previous_sha256\":\"f12f48428f1c6a97d77939cb7afbcac153e02cdd6c27a2091cfa724eea92fdda\",\"seq\":3,\"task_id\":\"ci-eval-add40c8a39bde3459f38e1598c4651e2da0fc301\"},{\"detail\":{\"generation\":1,\"holder\":\"gha-43591356101-x64\",\"lease_until\":\"2026-11-14T11:49:12Z\"},\"event_sha256\":\"eac935dcb3a692c05dcf2153f66ca57c69d23ac2078e95e4cb785bf91e6eb4ad\",\"kind\":\"CLAIM\",\"previous_sha256\":\"bf92fcddcdb37c36718addff653d2b23bb4def2cdf1a3aa7d9f76d79b0f963c6\",\"seq\":4,\"task_id\":\"ci-contract-add40c8a39bde3459f38e1598c4651e2da0fc301\"},{\"detail\":{\"content_sha256\":\"7dc6eec321f19931328d8a650da28706d05e758f476463636515a150a5e940c8\",\"generation\":1,\"holder\":\"gha-43591356101-x64\"},\"event_sha256\":\"8e346277d57a8f1a675b8a296ccb654ba8667635dbe0168b90c01db27fddcd63\",\"kind\":\"CHECKPOINT\",\"previous_sha256\":\"eac935dcb3a692c05dcf2153f66ca57c69d23ac2078e95e4cb785bf91e6eb4ad\",\"seq\":5,\"task_id\":\"ci-contract-add40c8a39bde3459f38e1598c4651e2da0fc301\"},{\"detail\":{\"checkpoint_sha256\":\"7dc6eec321f19931328d8a650da28706d05e758f476463636515a150a5e940c8\",\"generation\":1,\"holder\":\"gha-43591356101-x64\",\"result_sha256\":\"7dc6eec321f19931328d8a650da28706d05e758f476463636515a150a5e940c8\"},\"event_sha256\":\"6725c913c7e63ac0a31a181ca3ca8ec8cbe764521c0dd47c205c556b23ef0a4c\",\"kind\":\"COMPLETE\",\"previous_sha256\":\"8e346277d57a8f1a675b8a296ccb654ba8667635dbe0168b90c01db27fddcd63\",\"seq\":6,\"task_id\":\"ci-contract-add40c8a39bde3459f38e1598c4651e2da0fc301\"},{\"detail\":{\"generation\":1,\"reason\":\"EXPIRED_OUTCOME_UNCERTAIN\"},\"event_sha256\":\"78df3290d2589744f76df1027da85dfefb691c329f66909946299c81ebb70133\",\"kind\":\"HOLD\",\"previous_sha256\":\"6725c913c7e63ac0a31a181ca3ca8ec8cbe764521c0dd47c205c556b23ef0a4c\",\"seq\":7,\"task_id\":\"ci-eval-add40c8a39bde3459f38e1598c4651e2da0fc301\"}],\"schema\":\"janus.daddy_keymaster.git_cas_queue.v1\",\"tasks\":{\"ci-contract-add40c8a39bde3459f38e1598c4651e2da0fc301\":{\"checkpoint_sha256\":\"7dc6eec321f19931328d8a650da28706d05e758f476463636515a150a5e940c8\",\"cpu\":1,\"generation\":1,\"holder\":\"gha-43591356101-x64\",\"kind\":\"contract_test\",\"lease_until\":\"2026-11-14T11:49:12Z\",\"max_seconds\":300,\"priority\":2,\"result_sha256\":\"7dc6eec321f19931328d8a650da28706d05e758f476463636515a150a5e940c8\",\"source_sha256\":\"46ac9db28000bb6fbcfc6b67c430b96a34600f0b08e2bd6b6b5d9c70cb8ccbdd\",\"state\":\"COMPLETE\"},\"ci-eval-add40c8a39bde3459f38e1598c4651e2da0fc301\":{\"checkpoint_sha256\":null,\"cpu\":1,\"generation\":1,\"holder\":\"gha-43591356101-arm64\",\"kind\":\"pure_module_eval\",\"lease_until\":\"2026-11-14T11:49:10Z\",\"max_seconds\":300,\"priority\":1,\"result_sha256\":null,\"source_sha256\":\"46ac9db28000bb6fbcfc6b67c430b96a34600f0b08e2bd6b6b5d9c70cb8ccbdd\",\"state\":\"HOLD\"}},\"tip_sha256\":\"78df3290d2589744f76df1027da85dfefb691c329f66909946299c81ebb70133\"}")
        verify(prior)
        self.assertEqual(_plan(prior, B), "UNRESOLVED_LEASE")
        after, tid = retire_known_lost_ci(prior)
        self.assertEqual(tid, LOST_CI_TASK)
        self.assertEqual(after["events"][:-1], prior["events"])
        self.assertEqual(after["tasks"][tid]["state"], "RETIRED_UNVERIFIED")
        self.assertIsNone(after["tasks"][tid]["result_sha256"])
        self.assertEqual(verify_queue(after)["complete"], 1)
        self.assertEqual(_plan(after, B), "READY")
        self.assertEqual(retire_known_lost_ci(after), (after, None))
        with self.assertRaises(ValueError):
            _append(prior, "RETIRE_UNVERIFIED_CI", tid, {**LOST_CI_DISPOSITION, "generation": 2})
        self.assertEqual(retire_known_lost_ci(empty()), (empty(), None))

    def test_archive_requires_terminal_state(self):
        self.enqueue_one()
        self.assertEqual(rotate_once(self.a, B)["status"], "NONTERMINAL_TASK")
        self.assertEqual(rotate_once(self.a, A)["status"], "CURRENT_SOURCE_IN_ACTIVE")


if __name__ == "__main__":
    unittest.main()
