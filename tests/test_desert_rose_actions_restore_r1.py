import io
import json
import zipfile
import unittest
from tools.desert_rose_actions_restore_r1 import recover

def bundle(chain):
    b=io.BytesIO()
    with zipfile.ZipFile(b,"w") as z:
        z.writestr("chain.json",json.dumps(chain))
        z.writestr("desert_rose_poll.json","{}")
        z.writestr("github_response.raw.json","{}")
    return b.getvalue()
class RestoreTests(unittest.TestCase):
    def test_second_page_and_multifile_bundle(self):
        chain={"writer_actions_run_id":100,"run_id":123,"sequence":1}
        artifact={"id":88,"name":"desert-rose-chain-r1-100","expired":False,
            "created_at":"2026-12-24T12:00:00Z","workflow_run":{"id":100}}
        calls=[]
        def opener(req,timeout):
            calls.append(req.full_url)
            if "page=1" in req.full_url:
                data={"artifacts":[{"name":"unrelated","expired":False}]*100}
                body=json.dumps(data).encode()
            elif "page=2" in req.full_url:
                body=json.dumps({"artifacts":[artifact]}).encode()
            else:body=bundle(chain)
            class Response:
                def __enter__(self):return self
                def __exit__(self,*args):return False
                def read(self,n):return body
            return Response()
        result=recover("test",200,opener)
        self.assertEqual(result[0],chain)
        self.assertEqual(result[2],88)
        self.assertEqual(len(calls),3)
if __name__=="__main__":unittest.main()
