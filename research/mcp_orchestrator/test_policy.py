import asyncio,copy,sys,unittest
from pathlib import Path
import research_policy as p
def sample(t):
    return p.seal({"schema":"janus.mcp.worker.r1","batch_id":p.BATCH,"task":t,"run_id":123,"attempt":1,"worker_commit":"a"*40,
       "archive_commit":p.ARCHIVE,"source_commit":p.SOURCE,"exam_sha256":p.EXAM,"base_sha256":p.BASE,"n":128,"correct":p.TASKS[t],
       "raw_match":True,"flags_match":True,"utf8":128,"eos":128,"output_sha256":"b"*64,"duration_ms":1,"status":"REPRODUCED","production_authority":False})
class Policy(unittest.TestCase):
    def test_plan(self):
        r=p.plan_batch();self.assertEqual(len(r["tasks"]),3);self.assertFalse(r["execution_authority"]);self.assertEqual(r["paid_budget_usd"],0)
    def test_unknown_batch(self):
        with self.assertRaises(ValueError):p.plan_batch("arbitrary shell")
    def test_overparallel(self):
        for v in (0,3,True,"2"):
            with self.assertRaises(ValueError):p.plan_batch(p.BATCH,v)
    def test_resources_hold(self):
        r=p.resource_catalog();self.assertEqual(r["registered"],19);self.assertTrue(all(not a["dispatch"] for a in r["resources"]))
    def validate(self,rows):return p.validate_receipts(rows,123,1,"a"*40)
    def test_complete(self):
        r=self.validate([sample(t) for t in p.TASKS]);self.assertEqual(r["status"],"CONTENT_PASS");self.assertFalse(r["production_authority"])
    def test_missing(self):self.assertEqual(self.validate([sample("base")])["status"],"HOLD")
    def test_duplicate(self):self.assertEqual(self.validate([sample("base")]*3)["status"],"HOLD")
    def test_tampered(self):
        r=sample("base");r["correct"]=99;self.assertEqual(self.validate([r])["status"],"HOLD")
    def test_forged_authority(self):
        r=sample("base");r.pop("receipt_sha256");r["production_authority"]=True;self.assertEqual(self.validate([p.seal(r)])["status"],"HOLD")
    def test_wrong_source(self):
        r=sample("base");r.pop("receipt_sha256");r["archive_commit"]="f"*40;self.assertEqual(self.validate([p.seal(r)])["status"],"HOLD")
    def test_wrong_run(self):self.assertEqual(p.validate_receipts([sample("base")],124,1,"a"*40)["status"],"HOLD")
    def test_extra_field(self):
        r=sample("base");r["secret"]="not-a-real-secret";self.assertEqual(self.validate([r])["status"],"HOLD")
    def test_bool_counts(self):
        r=sample("base");r.pop("receipt_sha256");r["correct"]=False;self.assertEqual(self.validate([p.seal(r)])["status"],"HOLD")
    def test_sdk_stdio(self):
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        async def run():
            async with stdio_client(StdioServerParameters(command=sys.executable,args=[str(Path(__file__).with_name("server.py"))])) as (read,write):
                async with ClientSession(read,write) as s:
                    await s.initialize()
                    tools=await s.list_tools()
                    self.assertEqual({x.name for x in tools.tools},{"get_research_policy","get_resource_catalog","plan_research_batch","validate_batch_receipts"})
                    result=await s.call_tool("plan_research_batch",{"batch_id":p.BATCH,"parallelism":2})
                    self.assertFalse(result.isError);self.assertIn("PLAN_ONLY",str(result))
                    bad=await s.call_tool("plan_research_batch",{"batch_id":"unsafe","parallelism":2})
                    self.assertTrue(bad.isError)
        asyncio.run(run())
if __name__=="__main__":unittest.main(verbosity=2)
