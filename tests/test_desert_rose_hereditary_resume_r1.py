import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from tools.desert_rose_hereditary_events_r1 import extend
from tools.desert_rose_hereditary_resume_r1 import resume

E={"event_id":"actions/runs/51458053365","kind":"training","repository":"Hawkar-usls/Janus-Demiurge","source":"actions/runs/51458053365","source_sha256":"b"*64,"status":"HOLD","generation":67,"parent_generation":66}
class TestResume(unittest.TestCase):
    def test_cross_run_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            event=d/"events.json"
            event.write_text(json.dumps([E]))
            with self.assertRaisesRegex(ValueError,"PREDECESSOR_REQUIRED"):
                resume(None,None,event,"a"*40)
            first=resume(None,None,event,"a"*40,genesis=True)
            snapshot=d/"snapshot.json"
            snapshot.write_text(json.dumps(first))
            sha=hashlib.sha256(snapshot.read_bytes()).hexdigest()
            event.write_text(json.dumps([dict(E,event_id="actions/runs/51555178095",status="UNKNOWN")]))
            second=resume(snapshot,sha,event,"c"*40)
            self.assertEqual(len(second["events"]),2)
            self.assertEqual(second["previous_chain_sha256"],first["chain_sha256"])
            with self.assertRaisesRegex(ValueError,"SNAPSHOT_BYTES_SHA256_MISMATCH"):
                resume(snapshot,"0"*64,event,"c"*40)
            snapshot.write_text(snapshot.read_text().replace('"HOLD"','"PASS"'))
            with self.assertRaisesRegex(ValueError,"SNAPSHOT_BYTES_SHA256_MISMATCH"):
                resume(snapshot,sha,event,"c"*40)
if __name__=="__main__": unittest.main()
