import unittest,tempfile,json,io
from pathlib import Path
from unittest.mock import patch
from tools.golem_r161_memory_bridge import memory_cortex,OneReservation
from tools.pantheon_r8 import Hold
from janus_model import memory_cortex_growth as cortex
class Ledger:
    def __init__(self,events):self.events=events
    def reserve(self):self.events.append("reserve");return "a"*40
class Exam(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.root=Path(tmp.name)
        self.events=[];self.ledger=Ledger(self.events)
        self.state=cortex.new_state()
        self.records=[b'{"topic":"photosynthesis chlorophyll"}',b'{"topic":"car engines"}',b'{"topic":"PRIVATE sentinel"}']
        for i,raw in enumerate(self.records):
            cortex.add_text(self.root,self.state,raw,{"repository":"test","commit":"a"*40,"path":f"data/{i}.json"})
        cortex.publish(self.root,self.state,"fixture")
        cortex.write_json(self.root/"STATE.json",cortex.sealed(self.state))
        self.ids=[cortex.digest(x) for x in self.records]
    def transport(self,req,timeout):
        self.events.append("transport")
        self.assertNotIn("PRIVATE",req.data.decode())
        p=json.loads(req.data)
        order=sorted(range(len(p["passages"])),key=lambda i:"photosynthesis" not in p["passages"][i]["text"])
        return io.BytesIO(json.dumps({"rankings":[{"index":i} for i in order]}).encode())
    def call(self,**kwargs):
        args=dict(approved_public_sha256=set(self.ids[:2]),baseline_pass=False,public_approved=True,trial_approved=True,ledger=self.ledger,transport=self.transport)
        args.update(kwargs)
        return memory_cortex(self.root,"plants convert sunlight",**args)
    def test_disabled(self):
        with patch.dict("os.environ",{},clear=True):
            with self.assertRaises(Hold):self.call()
        self.assertEqual(self.events,[])
    def test_local(self):
        with patch.dict("os.environ",{},clear=True):r=self.call(baseline_pass=True)
        self.assertEqual(r["status"],"LOCAL_SUFFICIENT");self.assertEqual(self.events,[])
    def test_private(self):
        with patch.dict("os.environ",{},clear=True):r=self.call(public_approved=False)
        self.assertEqual(r["external_calls"],[]);self.assertEqual(self.events,[])
    def test_real_cortex_mock_transport(self):
        before=(self.root/"STATE.json").read_bytes()
        with patch.dict("os.environ",{"JANUS_GOLEM_R161_NVIDIA_TRIAL":"1","JANUS_NVIDIA_ENABLED":"1","JANUS_NVIDIA_FREE_ONLY_VERIFIED":"1","NVIDIA_API_KEY":"fake-for-test"},clear=True):
            r=self.call()
        self.assertEqual(self.events,["reserve","transport"])
        self.assertEqual(r["semantic_citations"][0]["sha256"],self.ids[0])
        self.assertEqual(r["external_calls"][0]["reservation_commit"],"a"*40)
        self.assertEqual(before,(self.root/"STATE.json").read_bytes())
        self.assertFalse(r["write_authority"])
    def test_no_retry(self):
        b=OneReservation(self.ledger);b.reserve()
        with self.assertRaises(Hold):b.reserve()
        self.assertEqual(self.events,["reserve"])
