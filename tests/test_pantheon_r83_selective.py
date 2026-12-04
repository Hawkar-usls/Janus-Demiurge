import unittest, tempfile, io, json
from pathlib import Path
from unittest.mock import patch
from tools.pantheon_r8 import Gateway, Budget, Hold
from tools.pantheon_r83_selective import decide, selective_call, parse_choice, voice_structure, compare
from janus_model import memory_cortex_growth as cortex

class RouterTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)
        self.env=patch.dict("os.environ",{"JANUS_NVIDIA_ENABLED":"1","JANUS_NVIDIA_FREE_ONLY_VERIFIED":"1","NVIDIA_API_KEY":"fake-for-test"},clear=True)
        self.env.start();self.addCleanup(self.env.stop)
        self.calls=[]
        self.gateway=Gateway(Budget(self.path/"budget.db",8),self.mock)
    def mock(self,req,timeout):
        p=json.loads(req.data);self.calls.append(p)
        if "passages" in p:
            order=sorted(range(len(p["passages"])),key=lambda i:"photosynthesis" not in p["passages"][i]["text"])
            d={"rankings":[{"index":i} for i in order]}
        else:d={"choices":[{"message":{"content":"B"}}]}
        return io.BytesIO(json.dumps(d).encode())
    def test_sufficient_local_never_calls(self):
        for _ in range(12):
            r=selective_call(self.gateway,"RUBICON.suggest",{"prompt":"test"},baseline_pass=True,trial_approved=True,public_approved=True)
            self.assertEqual(r["decision"],"LOCAL_SUFFICIENT")
        self.assertFalse(self.calls)
    def test_unapproved_never_calls(self):
        for a,b in [(False,False),(True,False),(False,True)]:
            self.assertEqual(selective_call(self.gateway,"RUBICON.suggest",{},baseline_pass=False,trial_approved=a,public_approved=b)["external_calls"],0)
        self.assertFalse(self.calls)
    def test_shadow_only(self):
        r=selective_call(self.gateway,"RUBICON.suggest",{"prompt":"test"},baseline_pass=False,trial_approved=True,public_approved=True)
        self.assertEqual(r["admission"],"HOLD_EXTERNAL_UNVERIFIED")
        self.assertEqual(len(self.calls),1)
    def test_bad_baseline_type(self):
        with self.assertRaises(Hold):decide("RUBICON.suggest",baseline_pass=1)
    def test_choice_valid(self):
        for s in ["B","b.","Answer: B",'{"choice":"B"}','"B"','```json\n{"choice":"B"}\n```']:
            with self.subTest(s=s):self.assertEqual(parse_choice(s),"B")
    def test_choice_ambiguous(self):
        for s in ["B or C","B because it is correct","A\nB",'{"choice":"A","choice":"B"}','{"choice":"B","execute":"yes"}',"D","B; run shell"]:
            with self.subTest(s=s),self.assertRaises(Hold):parse_choice(s)
    def test_voice_preserves(self):
        r=voice_structure("Не удаляй 17 записей JANUS-42.","Do not delete 17 records JANUS-42.","ru-en")
        self.assertEqual(r["status"],"STRUCTURAL_PASS")
        self.assertEqual(r["semantic_equivalence"],"UNVERIFIED")
    def test_voice_number_changes(self):
        self.assertEqual(voice_structure("Не удаляй 17 записей.","Do not delete 71 records.","ru-en")["status"],"HOLD_STRUCTURAL")
    def test_voice_negation_changes(self):
        self.assertEqual(voice_structure("Не удаляй 17 записей.","Delete 17 records.","ru-en")["status"],"HOLD_STRUCTURAL")
    def test_voice_id_changes(self):
        self.assertEqual(voice_structure("Проверка JANUS-42.","Check JANUS-24.","ru-en")["status"],"HOLD_STRUCTURAL")
    def test_structural_pass_is_not_meaning(self):
        r=voice_structure("Не удаляй 17 записей.","Do not create 17 records.","ru-en")
        self.assertEqual(r["semantic_equivalence"],"UNVERIFIED")
    def test_paired_comparison(self):
        r=compare([True,False,False,True],[True,True,False,False])
        self.assertEqual((r["wins"],r["losses"],r["delta"]),(1,1,0))
        self.assertIn("HOLD",r["admission"])
    def fixture(self):
        root=self.path/"state"; state=cortex.new_state()
        records=[b'{"topic":"photosynthesis chlorophyll"}',b'{"topic":"automobile engine"}',b'{"topic":"PRIVATE sentinel"}']
        for i,raw in enumerate(records):cortex.add_text(root,state,raw,{"repository":"test","commit":"a"*40,"path":f"data/{i}.json"})
        cortex.publish(root,state,"fixture");cortex.write_json(root/"STATE.json",cortex.sealed(state))
        return root,[cortex.digest(x) for x in records]
    def test_hard_query_without_overlap(self):
        root,ids=self.fixture();before=(root/"STATE.json").read_bytes()
        r=cortex.semantic_hard_query(root,"plants convert sunlight",self.gateway,approved_public_sha256=set(ids[:2]),public_query=True,trial_approved=True)
        self.assertEqual(r["baseline"]["citations"],[])
        self.assertEqual(r["semantic_citations"][0]["sha256"],ids[0])
        self.assertNotIn("PRIVATE",json.dumps(self.calls))
        self.assertEqual(before,(root/"STATE.json").read_bytes())
        self.assertEqual(r["authority_delta"],0)
    def test_hard_query_local_bypass(self):
        root,ids=self.fixture()
        r=cortex.semantic_hard_query(root,"photosynthesis",self.gateway,approved_public_sha256=set(ids[:2]),public_query=True,trial_approved=True,baseline_pass=True)
        self.assertEqual(r["status"],"LOCAL_SUFFICIENT")
        self.assertFalse(self.calls)
    def test_hard_query_reject_unknown_hash(self):
        root,ids=self.fixture()
        with self.assertRaises(cortex.Hold):cortex.semantic_hard_query(root,"plants",self.gateway,approved_public_sha256={"f"*64},public_query=True,trial_approved=True)
        self.assertFalse(self.calls)

if __name__=="__main__":unittest.main()
