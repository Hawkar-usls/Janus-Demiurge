import json
import unittest
from tools.rubicon_teacher_intake_r13d1 import intake, FENCE
P={"r":"ROWAN BBC1 quantile 15 mutation?","o":"COUSTEAU ARGO cohort size 2022?"}
Q={"r":"What is the ROWAN BBC1 mutation at quantile 15?","o":"What was the COUSTEAU ARGO cohort size in 2022?"}
def enc(v):return json.dumps(v).encode()
def event(content,typ="assistant.message",**extra):
    return enc({"type":typ,"data":{"content":content,**extra}})
class Intake(unittest.TestCase):
    def reason(self,b,reason,**kwargs):
        r=intake(b,P,**kwargs)
        self.assertEqual(r["reason"],reason)
        self.assertIsNone(r["questions"])
        self.assertFalse(r["training_admitted"])
    def test_direct(self):
        r=intake(enc(Q),P)
        self.assertEqual(r["questions"],Q)
        self.assertFalse(r["training_admitted"])
        self.assertIsNone(r["ipc"])
    def test_whitespace(self):self.assertEqual(intake(b" \n"+enc(Q)+b"\n ",P)["format"],"STRICT")
    def test_fenced(self):self.assertEqual(intake((FENCE+"json\n"+json.dumps(Q)+"\n"+FENCE).encode(),P)["format"],"FENCED")
    def test_event(self):self.assertEqual(intake(event(json.dumps(Q)),P)["questions"],Q)
    def test_matching_disk(self):self.assertEqual(intake(event(json.dumps(Q)),P,disk=event(json.dumps(Q)))["questions"],Q)
    def test_conflict(self):self.reason(event(json.dumps(Q)), "AMBIGUOUS_ASSISTANT_MESSAGE",disk=event("different"))
    def test_duplicate(self):self.reason(b'{"r":"a","r":"b","o":"c"}',"DUPLICATE_KEY")
    def test_id(self):self.reason(enc({"r":Q["r"]}),"QUESTION_IDS")
    def test_number(self):self.reason(enc({**Q,"r":Q["r"].replace("15","16")}),"NUMBER_DRIFT")
    def test_name(self):self.reason(enc({**Q,"r":Q["r"].replace("ROWAN","OTHER")}),"IDENTIFIER_DRIFT")
    def test_unchanged(self):self.reason(enc(P),"UNCHANGED")
    def test_format(self):self.reason(enc({**Q,"r":"not a question"}),"QUESTION_FORMAT")
    def test_tool(self):self.reason(event(json.dumps(Q),toolRequests=[{}]),"TOOL_ACTIVITY")
    def test_exit(self):self.reason(enc(Q),"EXIT_CODE",exit_code=1)
    def test_utf8(self):self.reason(b"\xff","UTF8")
    def test_extra_prose(self):self.reason(b"Here is JSON:\n"+enc(Q),"JSON_SYNTAX")
    def test_no_message(self):self.reason(event("",typ="session.shutdown"),"NO_ASSISTANT_MESSAGE")
    def test_stream_bound(self):self.reason(b"x"*2000001,"STREAM_BOUND")
if __name__=="__main__":unittest.main()
