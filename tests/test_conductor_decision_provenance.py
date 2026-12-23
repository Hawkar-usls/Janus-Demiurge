import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from tools.conductor_decision_provenance import signal_read, decision_committed

class ProvenanceTests(unittest.TestCase):
    def test_read_and_decision_are_separately_recorded(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"events.jsonl"
            with patch.dict(os.environ,{"JANUS_DECISION_PROVENANCE_JSONL":str(path)}):
                raw=b'{"status":"HOLD"}'
                signal_read(cycle_id="cycle",decision_step=1,source_commit="a"*40,signal_path="state.json",raw=raw)
                decision_committed(cycle_id="cycle",decision_step=1,source_commit="a"*40,decision={"chosen":"HOLD"})
            events=[json.loads(x) for x in path.read_text().splitlines()]
            self.assertEqual([x["event"] for x in events],["SIGNAL_READ","DECISION_COMMITTED"])
            self.assertEqual(events[0]["signal_sha256"],hashlib.sha256(raw).hexdigest())
            self.assertTrue(all(x["exam_eligible"] is False for x in events))
            self.assertTrue(all(x["training_admitted"] is False for x in events))
            self.assertTrue(all(x["observed_at_utc"] for x in events))
    def test_missing_raw_fails_closed(self):
        with self.assertRaises(ValueError):
            signal_read(cycle_id="cycle",decision_step=1,source_commit="a"*40,signal_path="state.json",raw=None)

if __name__=="__main__":
    unittest.main()
