import copy
import unittest
from tools.semantic_agent_adapters_r1 import issue, receive, shadow_bridge, digest
class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.pin = digest(b"independent-source")
        self.env,self.sent = issue("TACHYON","CORTEX","Прогноз: HOLD","run:123",self.pin)
        self.kw = dict(expected_receiver="CORTEX",expected_sender="TACHYON",expected_source_id="run:123",expected_source_sha256=self.pin)
    def test_roundtrip(self):
        value,receipt=receive(self.env,**self.kw)
        self.assertEqual(value,"Прогноз: HOLD")
        self.assertEqual(self.sent["envelope_sha256"],receipt["envelope_sha256"])
        self.assertEqual(receipt["instruction_authority"],"NONE")
        self.assertTrue(shadow_bridge()["all_hops_pass"])
    def test_tamper(self):
        for field,value in [("wire_sha256","0"*64),("payload_sha256","0"*64),("sender","CORTEX"),("instruction_authority","EXECUTE"),("source_sha256","0"*64),("payload_markers","x")]:
            with self.subTest(field=field):
                e=copy.deepcopy(self.env);e[field]=value
                with self.assertRaises(ValueError): receive(e,**self.kw)
    def test_wrong_provenance(self):
        with self.assertRaises(ValueError): receive(self.env,**{**self.kw,"expected_source_sha256":"1"*64})
    def test_untrusted_route(self):
        with self.assertRaises(ValueError): issue("UNKNOWN","CORTEX","x","run:123",self.pin)
if __name__ == "__main__":
    unittest.main()
