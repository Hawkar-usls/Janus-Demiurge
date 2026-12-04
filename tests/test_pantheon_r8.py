import io,json,tempfile,unittest
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from tools.pantheon_r8 import Gateway,Budget,Hold,ROUTES

class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/"budget.sqlite"
        self.env=patch.dict("os.environ",{"JANUS_NVIDIA_ENABLED":"1","JANUS_NVIDIA_FREE_ONLY_VERIFIED":"1","NVIDIA_API_KEY":"synthetic-credential"},clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.calls=[]
        self.budget=Budget(self.path,16)
        self.gateway=Gateway(self.budget,self.mock)
    def mock(self,req,timeout):
        self.calls.append(req)
        p=json.loads(req.data)
        if req.full_url.endswith("/predictions"): d={"predictions":[{"prediction":"yes"}]}
        elif req.full_url.endswith("/embeddings"):
            dim=4096 if "8b" in p["model"] else 2048
            d={"data":[{"embedding":[0.1]*dim} for _ in p["input"]]}
        elif req.full_url.endswith("/reranking"): d={"rankings":[{"index":i} for i in range(len(p["passages"]))]}
        else: d={"choices":[{"message":{"content":"Salut" if "riva" in p["model"] else "3"}}]}
        return io.BytesIO(json.dumps(d).encode())
    def call(self,r,d): return self.gateway.call(r,d,public_synthetic=True)
    def test_all_routes(self):
        for r in ROUTES:
            if r.startswith("TACHYON"): d={k:{} for k in ("task","schema","context","predict","output")}
            elif ".embed" in r: d={"texts":["public example"]}
            elif ".rerank" in r: d={"query":"apple","passages":["apple","bike"]}
            elif r.startswith("RUBICON"): d={"prompt":"len([1,2,3])"}
            else: d={"text":"Hello","direction":"en-fr"}
            with self.subTest(route=r):
                out=self.call(r,d)
                self.assertEqual(out["admission"],"HOLD_EXTERNAL_UNVERIFIED")
                self.assertEqual(out["model"],ROUTES[r][0])
                self.assertEqual(self.calls[-1].full_url,ROUTES[r][1])
                self.assertEqual(len(out["response_sha256"]),64)
        self.assertEqual(len(self.calls),8)
    def test_disabled(self):
        with patch.dict("os.environ",{"JANUS_NVIDIA_ENABLED":"0"}):
            with self.assertRaises(Hold): self.call("RUBICON.suggest",{"prompt":"test"})
        self.assertFalse(self.calls)
    def test_billing(self):
        with patch.dict("os.environ",{"JANUS_NVIDIA_FREE_ONLY_VERIFIED":"0"}):
            with self.assertRaises(Hold): self.call("RUBICON.suggest",{"prompt":"test"})
        self.assertFalse(self.calls)
    def test_private(self):
        with self.assertRaises(Hold): self.gateway.call("RUBICON.suggest",{"prompt":"private"})
        self.assertFalse(self.calls)
    def test_unknown_route(self):
        with self.assertRaises(Hold): self.call("https://unknown.example",{})
        self.assertFalse(self.calls)
    def test_credential_egress(self):
        with self.assertRaises(Hold): self.call("RUBICON.suggest",{"prompt":"synthetic-credential"})
        self.assertFalse(self.calls)
    def test_no_unsupported_translation(self):
        with self.assertRaises(Hold): self.call("VOICE.translate",{"text":"Hello","direction":"en-ru"})
        self.assertFalse(self.calls)
    def test_persistent_budget(self):
        b=Budget(Path(self.tmp.name)/"small.sqlite",1)
        b.reserve()
        with self.assertRaises(Hold): Budget(b.path,16).reserve()
    def test_concurrent_budget(self):
        b=Budget(Path(self.tmp.name)/"concurrent.sqlite",3)
        def reserve(_):
            try: b.reserve();return True
            except Hold:return False
        with ThreadPoolExecutor(max_workers=8) as pool:
            self.assertEqual(sum(pool.map(reserve,range(12))),3)
    def test_failed_transport_consumes_budget(self):
        b=Budget(Path(self.tmp.name)/"failure.sqlite",1)
        def broken(*args,**kwargs): raise OSError("private detail")
        g=Gateway(b,broken)
        with self.assertRaisesRegex(Hold,"transport or response schema"):
            g.call("RUBICON.suggest",{"prompt":"test"},public_synthetic=True)
        with self.assertRaisesRegex(Hold,"budget exhausted"):
            g.call("RUBICON.suggest",{"prompt":"test"},public_synthetic=True)
    def test_invalid_vector(self):
        g=Gateway(self.budget,lambda *a,**k:io.BytesIO(b'{"data":[{"embedding":[1]}]}'))
        with self.assertRaises(Hold): g.call("MEMORY_CORTEX.embed",{"texts":["test"]},public_synthetic=True)

if __name__=="__main__":unittest.main()
