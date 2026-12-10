import unittest,hashlib
from tools.key_universal_gateway import envelope,execute,CARDS,Hold
ENV={"GITHUB_REPOSITORY":"Hawkar-usls/Janus-Demiurge","GITHUB_REF":"refs/heads/main","GITHUB_RUN_ATTEMPT":"1","GITHUB_RUN_ID":"123","GITHUB_EVENT_NAME":"workflow_dispatch"}
class Tests(unittest.TestCase):
    def test_public_cards(self):
        self.assertEqual(envelope("uncertainty")["paid_budget"],0)
        for x in ("private prompt","unknown","https://bad.invalid"):
            with self.assertRaises(Hold):envelope(x)
    def test_no_untrusted_scope(self):
        for x in ({**ENV,"GITHUB_REF":"refs/heads/feature"},{**ENV,"GITHUB_EVENT_NAME":"push"},{**ENV,"GITHUB_RUN_ATTEMPT":"2"}):
            with self.assertRaises(Hold):execute("uncertainty",env=x,token="test",transport=lambda *a,**k:self.fail("egress"),reserve=lambda *a:self.fail("reservation"))
    def test_failed_reservation(self):
        for val in ("",None):
            with self.assertRaises(Hold):execute("uncertainty",env=ENV,token="test",transport=lambda *a,**k:self.fail("egress"),reserve=lambda *a:val)
    def test_order_and_unknown(self):
        calls=[]
        def reserve(kind,name,doc,token):calls.append((kind,name));return "a"*40
        def transport(q,execute):
            calls.append(("provider",q));return {"status":"PROVIDER_UNAVAILABLE__NO_RESPONSE","paid_fallback":False,"private_context_exported":False,"auto_training_allowed":False,"attempts":1,"polls":0}
        r=__import__("tools.key_universal_gateway",fromlist=["execute"]).execute("uncertainty",env=ENV,token="test",transport=transport,reserve=reserve,day="2026-12-10")
        self.assertEqual([x[0] for x in calls],["reservations","provider","metabolism"]);self.assertFalse(r["network_model_response_observed"])
    def test_daily_cross_card_replay(self):
        seen=set();count=[]
        def reserve(kind,name,doc,token):
            if kind=="reservations" and name in seen:raise Hold("DUPLICATE")
            seen.add(name);return "a"*40
        def transport(*a,**kw):count.append(1);raise OSError()
        execute("uncertainty",env=ENV,token="test",transport=transport,reserve=reserve,day="2026-12-10")
        with self.assertRaises(Hold):execute("lineage",env=ENV,token="test",transport=transport,reserve=reserve,day="2026-12-10")
        self.assertEqual(len(count),1)
    def test_fixture_not_real(self):
        def transport(*a,**kw):return {"status":"MOCKED_HORDE_RESPONSE__NOT_REAL","source":"INJECTED_FIXTURE_NOT_REAL_AI","paid_fallback":False,"private_context_exported":False,"auto_training_allowed":False,"attempts":1,"polls":1,"response":"test","response_sha256":hashlib.sha256(b"test").hexdigest()}
        r=execute("uncertainty",env=ENV,token="test",transport=transport,reserve=lambda *a:"a"*40)
        self.assertFalse(r["network_model_response_observed"]);self.assertNotIn("candidate_text",r)
