"""Contract checks and actual tracked-source checks; not a learning exam."""
import hashlib
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from restored.anti_stub import inspect_source
from tools.conductor_anti_stub_loader import MonkeyPatcher

ROOT = Path(__file__).resolve().parents[1]

class AntiStubMonkeyPatcherTests(unittest.TestCase):
    def test_actual_module_integrator(self):
        path = "janus_genesis/module_integrator.py"
        raw = (ROOT / path).read_bytes()
        report = MonkeyPatcher(SimpleNamespace()).inspect_anti_stub(path=path, source_bytes=raw)
        self.assertEqual(report["source_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertFalse(report["patch_authority"])
        self.assertFalse(report["execution_authority"])
        self.assertIn(("BaseModule.load_state", "EMPTY_BODY"),
                      {(r["symbol"], r["kind"]) for r in report["findings"]})
        body = {k:v for k,v in report.items() if k != "sha256"}
        self.assertEqual(report["sha256"], hashlib.sha256(json.dumps(body, sort_keys=True,
            separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest())

    def test_actual_reviewed_patcher_fails_closed(self):
        path = "restored/monkey_patcher_r2_reviewed.py"
        report = inspect_source(path=path, source_bytes=(ROOT / path).read_bytes())
        row = next(r for r in report["findings"] if r["symbol"] == "BasePatch.apply")
        self.assertEqual(row["kind"], "CONSTANT_RETURN")
        self.assertNotEqual(row["kind"], "CONSTANT_SUCCESS_SUSPECT")

    def test_false_success_control(self):
        raw = b"def patch():\n    return True\n"
        report = inspect_source(path="control.py", source_bytes=raw)
        self.assertEqual(report["findings"][0]["kind"], "CONSTANT_SUCCESS_SUSPECT")
        self.assertFalse(report["patch_authority"])

    def test_traversal_rejected(self):
        with self.assertRaises(ValueError):
            inspect_source(path="../escape.py", source_bytes=b"pass")

    def test_no_import_or_execution(self):
        raw = b"raise RuntimeError('must not execute')\ndef x():\n    pass\n"
        report = inspect_source(path="control.py", source_bytes=raw)
        self.assertEqual(report["findings"][0]["symbol"], "x")
        self.assertEqual(report["scope"], "UNRESOLVED_REACHABILITY")

    def test_actual_source_queue_and_replay(self):
        from tools.conductor_anti_stub_queue import advance
        from tools.beacon_external_receiver import seal, check
        path = "janus_genesis/module_integrator.py"
        raw = (ROOT / path).read_bytes()
        diagnostic = inspect_source(path=path, source_bytes=raw)
        def receipt(run):
            return seal({"schema":"janus.conductor.anti_stub.r1.v1",
                         "run_id":run,"source_commit":"contract-test",
                         "production_authority":False,"reports":[diagnostic]})
        first = advance(receipt("contract-1"))
        check(first)
        self.assertEqual(len(first["selected"]),2)
        self.assertEqual(first["provider_calls"],0)
        self.assertEqual(first["verified_repairs"],0)
        for x in first["selected"]:
            self.assertFalse(any(x["indus"]["authority"].values()))
            self.assertFalse(x["key_request"]["execution_authority"])
            self.assertTrue(x["key_plan"]["catalog_member"])
            self.assertEqual(x["brief"]["historical_lookup_status"],"AUDIT_MATCH_ONLY")
        self.assertEqual(advance(receipt("contract-1"), first),first)
        second = advance(receipt("contract-2"),first)
        self.assertEqual(second["parent_sha256"],first["sha256"])
        self.assertEqual(second["provider_calls"],0)
        self.assertEqual(second["verified_repairs"],0)
        self.assertTrue(set(x["id"] for x in first["queue"]) <= set(x["id"] for x in second["queue"]))

    def test_federation_retries_failed_read_of_real_tracked_source(self):
        import base64
        from unittest.mock import patch
        from tools.conductor_anti_stub_federation import scan, git_blob
        repo = "Hawkar-usls/Janus_Genesis"
        path = "janus_genesis/module_integrator.py"
        raw = (ROOT / path).read_bytes()
        blob = git_blob(raw)
        commit = "a" * 40
        member = {"members": {"GENESIS": {"repo": repo}}}
        # Transport controls over actual source bytes; no claim of remote
        # runtime behavior or newly acquired skill.
        def transport(endpoint):
            if endpoint.endswith("/commits/main"):
                return {"sha": commit}
            if "/git/trees/" in endpoint:
                return {"tree": [{"path": path, "type": "blob", "mode": "100644",
                                 "size": len(raw), "sha": blob}], "truncated": False}
            if "/contents/" in endpoint and available[0]:
                return {"encoding": "base64", "path": path, "sha": blob,
                        "content": base64.b64encode(raw).decode()}
            return None
        available = [False]
        patcher = MonkeyPatcher(SimpleNamespace())
        with patch("tools.conductor_anti_stub_federation.read_manifest",
                   return_value=(member, commit, "b" * 64)):
            first, reports = scan(patcher, read=transport)
            self.assertEqual(reports, [])
            self.assertEqual(first["organs"]["GENESIS"]["cursor"], "")
            self.assertEqual(first["organs"]["GENESIS"]["attempted_path"], path)
            available[0] = True
            second, reports = scan(patcher, {"federation": first}, read=transport)
        self.assertEqual(second["organs"]["GENESIS"]["cursor"], path)
        self.assertEqual(len(reports), 1)
        self.assertEqual(reports[0]["source_git_blob"], blob)
        self.assertFalse(second["complete"])

if __name__ == "__main__":
    unittest.main()
