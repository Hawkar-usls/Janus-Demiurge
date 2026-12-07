import unittest
from janus_model.organism_virtual_context_review import plan,validate_evidence
class Review(unittest.TestCase):
    def fixture(self):
        cov={"policy":{"paid_budget":0,"cross_repo_write_default":"DENY"},"legacy_modules":[],"gear_score_slots":[],"additional_review_candidates":[],"federation_members":{"gateway":{},"somatosensory_skin":{}},"counts":{"legacy_modules":0,"gear_score_slots":0,"additional_review_candidates":0,"federated_members":2}}
        canonical={"members":{"gateway":{"role":"ROUTING","class":"CORE","repo":"Hawkar-usls/Janus"},"somatosensory_skin":{"role":"SENSOR","class":"PRIVATE_GATED","repo":None}}}
        return cov,canonical
    def test_private_hold(self):
        c,m=self.fixture();rows,n=plan(c,m,{"gateway":"Hawkar-usls/Janus"},{"somatosensory_skin":"PRIVATE_ENV","extra":"PRIVATE_OTHER"})
        self.assertEqual(n,2);self.assertEqual(len(rows),3)
        self.assertTrue(all(not x["live_execution"] for x in rows))
        self.assertTrue(all(x["disposition"]=="HOLD_MISSING_INTERFACE" for x in rows if x["id"]!="gateway"))
    def test_gateway_drift(self):
        c,m=self.fixture()
        with self.assertRaises(ValueError):plan(c,m,{}, {})
    def test_paid_hold(self):
        c,m=self.fixture();c["policy"]["paid_budget"]=1
        with self.assertRaises(ValueError):plan(c,m,{"gateway":"Hawkar-usls/Janus"}, {})
    def test_evidence_empty(self):
        with self.assertRaises(ValueError):validate_evidence({"id":"JANUS_ORGANISM_VIRTUAL_CONTEXT_EVIDENCE_20261207","production_admitted":False,"evidence":[]})
