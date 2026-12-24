import unittest
from tools.desert_rose_hereditary_events_r1 import extend

E={"event_id":"actions/runs/51458053365","kind":"training","repository":"Hawkar-usls/Janus-Demiurge","source":"actions/runs/51458053365","source_sha256":"b"*64,"status":"HOLD","generation":67,"parent_generation":66}
class TestHereditaryEvents(unittest.TestCase):
    def test_append_and_verify(self):
        a=extend(None,[E],"a"*40)
        b=extend(a,[dict(E,event_id="actions/runs/51555178095",kind="observation",status="UNKNOWN")],"c"*40)
        self.assertEqual(len(b["events"]),2)
        self.assertEqual(b["previous_chain_sha256"],a["chain_sha256"])
        self.assertFalse(b["training_admission"])
        self.assertEqual(b["gradient_updates"],0)
    def test_duplicate_blocked(self):
        a=extend(None,[E],"a"*40)
        with self.assertRaisesRegex(ValueError,"DUPLICATE_EVENT"):extend(a,[E],"c"*40)
    def test_tampering_blocked(self):
        a=extend(None,[E],"a"*40)
        a["events"][0]["status"]="PASS"
        with self.assertRaisesRegex(ValueError,"PREVIOUS_CHAIN_TAMPERED"):extend(a,[],"c"*40)
    def test_payload_blocked(self):
        with self.assertRaisesRegex(ValueError,"EVENT_SCHEMA"):extend(None,[dict(E,exam_answers="secret")],"a"*40)
if __name__=="__main__":unittest.main()
