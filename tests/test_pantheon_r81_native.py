import base64,io,json,tempfile,unittest,urllib.error
from pathlib import Path
from unittest.mock import patch
from janus_model import memory_cortex_growth as g
from tools.pantheon_r8 import Gateway,Hold
from tools.pantheon_rowan_global import GlobalBudget

class CasServer:
    def __init__(self,limit=2):
        self.state={"schema":"pantheon.rowan.global.v1","used":0,"limit":limit}
        self.version="a"*40
        self.n=0
        self.calls=[]
    def __call__(self,req,timeout):
        self.calls.append(req.get_method())
        if req.get_method()=="GET":
            d={"sha":self.version,"encoding":"base64","content":base64.b64encode(json.dumps(self.state).encode()).decode()}
        else:
            p=json.loads(req.data)
            if p["sha"]!=self.version:raise urllib.error.HTTPError(req.full_url,409,"conflict",{},None)
            self.state=json.loads(base64.b64decode(p["content"]))
            self.n+=1
            self.version=f"{self.n:040x}"
            d={"commit":{"sha":self.version}}
        return io.BytesIO(json.dumps(d).encode())

class NativeTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)/"state"
        state=g.new_state()
        self.public=b'{"topic":"apple fruit green"}'
        self.private=b'{"topic":"apple PRIVATE sentinel"}'
        for i,raw in enumerate([self.public,self.private]):
            g.add_text(self.root,state,raw,{"repository":g.REGISTRY,"commit":"a"*40,"path":f"data/{i}.json"})
        g.publish(self.root,state,"fixture")
        g.write_json(self.root/"STATE.json",g.sealed(state))
        self.env=patch.dict("os.environ",{"JANUS_NVIDIA_ENABLED":"1","JANUS_NVIDIA_FREE_ONLY_VERIFIED":"1","NVIDIA_API_KEY":"synthetic-credential","JANUS_ROWAN_GITHUB_TOKEN":"synthetic-github-token"},clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.cas=CasServer()
        self.requests=[]
        self.gateway=Gateway(GlobalBudget(self.cas),self.model)
    def model(self,req,timeout):
        self.requests.append(req.data)
        p=json.loads(req.data)
        if req.full_url.endswith("/embeddings"):
            d={"data":[{"embedding":[0.1]*2048} for _ in p["input"]]}
        else:
            d={"rankings":[{"index":i} for i in range(len(p["passages"]))]}
        return io.BytesIO(json.dumps(d).encode())
    def test_real_cortex_query_shadow(self):
        before=(self.root/"STATE.json").read_bytes()
        r=g.semantic_query(self.root,"apple",self.gateway,approved_public_sha256={g.digest(self.public)},public_query=True)
        self.assertEqual(r["status"],"SEMANTIC_SHADOW_CANDIDATE")
        self.assertEqual(len(r["baseline"]["citations"]),2)
        self.assertEqual([c["sha256"] for c in r["semantic_citations"]],[g.digest(self.public)])
        self.assertEqual(len(r["external_calls"]),2)
        self.assertTrue(all(x["reservation_commit"] for x in r["external_calls"]))
        self.assertEqual(self.cas.state["used"],2)
        self.assertEqual(r["authority_delta"],0)
        self.assertEqual(before,(self.root/"STATE.json").read_bytes())
        self.assertNotIn(b"PRIVATE",b"".join(self.requests))
    def test_egress_denied(self):
        with self.assertRaises(g.Hold):
            g.semantic_query(self.root,"apple",self.gateway,approved_public_sha256=set())
        self.assertFalse(self.requests)
    def test_no_approved_hash(self):
        r=g.semantic_query(self.root,"apple",self.gateway,approved_public_sha256=set(),public_query=True)
        self.assertEqual(r["status"],"SEMANTIC_NO_APPROVED_CANDIDATES")
        self.assertEqual(self.cas.state["used"],0)
    def test_shared_limit(self):
        GlobalBudget(self.cas).reserve()
        GlobalBudget(self.cas).reserve()
        with self.assertRaises(Hold):GlobalBudget(self.cas).reserve()
        self.assertEqual(self.cas.state["used"],2)
    def test_cas_conflict_blocks_egress(self):
        def conflict(req,timeout):
            if req.get_method()=="PUT":raise urllib.error.HTTPError(req.full_url,409,"conflict",{},None)
            return self.cas(req,timeout)
        gateway=Gateway(GlobalBudget(conflict),self.model)
        with self.assertRaises(Hold):gateway.call("RUBICON.suggest",{"prompt":"test"},public_synthetic=True)
        self.assertFalse(self.requests)
    def test_missing_ledger_token_blocks_egress(self):
        with patch.dict("os.environ",{"JANUS_ROWAN_GITHUB_TOKEN":""}):
            with self.assertRaises(Hold):self.gateway.call("RUBICON.suggest",{"prompt":"test"},public_synthetic=True)
        self.assertFalse(self.requests)

if __name__=="__main__":unittest.main()
