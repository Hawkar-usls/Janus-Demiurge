import tempfile
import unittest
from pathlib import Path
from tools.conductor_mechanism_discovery_r1 import discover,preflight
class DiscoveryTests(unittest.TestCase):
    def test_inventory_no_execution(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"tools";p.mkdir()
            (p/"sample.py").write_text("def ping():\n    return 1\n")
            inventory=discover(d)
            self.assertEqual(inventory["files"][0]["functions"],["ping"])
            self.assertFalse(inventory["execution_authorized"])
            item=inventory["files"][0]
            sig={"schema":"janus.demi_head.mechanism_signal.r1","issuer":"DEMI-HEAD","mechanism_id":"ping","source_sha256":item["sha256"],"signal_id":"s1"}
            result=preflight(sig,inventory,{"ping":{"path":item["path"],"function":"ping","sha256":item["sha256"]}})
            self.assertEqual(result["status"],"HOLD_EXTERNAL_AUTHENTICATION_AND_AUTHORIZED_RUNNER")
            self.assertFalse(result["execution_performed"])
            sig["source_sha256"]="0"*64
            self.assertEqual(preflight(sig,inventory,{"ping":{"path":item["path"],"function":"ping","sha256":item["sha256"]}})["status"],"PIN_MISMATCH")
    def test_no_arbitrary_mechanism(self):
        self.assertEqual(preflight({"schema":"janus.demi_head.mechanism_signal.r1","issuer":"DEMI-HEAD","mechanism_id":"evil","source_sha256":"0"*64,"signal_id":"s"}, {"files":[]}, {})["status"],"NOT_ALLOWLISTED")
if __name__=="__main__":
    unittest.main()
