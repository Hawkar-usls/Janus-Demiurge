import hashlib
import unittest
from tools.strong_arms_split_r1 import split
from tools.strong_arms_acquire_r1 import parse_line, layout_line

H=hashlib.sha256(b"source").hexdigest()
EVENTS=[{"get_seconds":i,"text":"event-%02d"%i,"source_sha256":H} for i in range(100)]
class TestStrongArms(unittest.TestCase):
    def test_forward(self):
        r=split(EVENTS,1,"FORWARD")
        self.assertEqual(r["visible_indices"],[0])
        self.assertEqual(r["maat"],"HOLD")
    def test_backward(self):
        self.assertEqual(split(EVENTS,1,"BACKWARD")["visible_indices"],[99])
    def test_adaptive_requires_explicit_choices(self):
        with self.assertRaises(ValueError): split(EVENTS,1,"ADAPTIVE")
    def test_adaptive_selection(self):
        chosen=list(range(99,-1,-1))
        self.assertEqual(split(EVENTS,1,"ADAPTIVE",chosen)["visible_indices"],[99])
    def test_invalid_provenance(self):
        with self.assertRaises(ValueError): split([{"get_seconds":0,"text":"x","source_sha256":""}],100,"FORWARD")
    def test_duplicate(self):
        with self.assertRaises(ValueError): split(EVENTS+[EVENTS[0]],100,"FORWARD")
    def test_no_skip_over_prefix(self):
        events=[{"get_seconds":i,"text":"x"*n,"source_sha256":H} for i,n in enumerate([60,70,10,860])]
        self.assertEqual(split(events,10,"FORWARD")["visible_indices"],[0])
        self.assertEqual(split(events,20,"FORWARD")["visible_indices"],[0,1,2])
    def test_timestamp_contract(self):
        self.assertEqual(parse_line("03 04 05 06 CDR test")[0],3*86400+4*3600+5*60+6)
        self.assertEqual(parse_line("100:05:06 CDR test")[0],100*3600+5*60+6)
        self.assertIsNone(parse_line("O0 00 29 43 CMP test"))
        self.assertIsNone(parse_line("03 24 05 06 CMP test"))
    def test_layout_time_and_explicit_ocr_flag(self):
        a=layout_line("00 00 29 43 CMP test")
        b=layout_line("O0 O0 29 43 CMP test")
        self.assertEqual(a["get_seconds"],1783)
        self.assertEqual(a["get_seconds"],b["get_seconds"])
        self.assertFalse(a["ocr_correction"])
        self.assertTrue(b["ocr_correction"])
        self.assertEqual(layout_line("03:04:05:06 CDR test")["get_seconds"],3*86400+4*3600+5*60+6)
        self.assertIsNone(layout_line("03 24 05 06 CMP test"))
        self.assertEqual(layout_line("100:05:06")["text"],"")
from tools.strong_arms_visual_audit_r1 import pao_header, parse_row, match, classify, exact_members
import io
import zipfile

class TestVisualAuditContracts(unittest.TestCase):
    # Parser contracts only, not synthetic empirical records.
    def test_pao_countdown(self):
        p=pao_header("APOLLO 11 MISSION COMMENTARY, 7/16/69 CDT 7:21, GET T-1:11:55, 3/1")
        self.assertEqual(p["reported_get_seconds"],-4315)
        self.assertFalse(p["admitted"])
    def test_pao_two_field_clock(self):
        for raw,t,fmt in [("8:44 GET 12:04",724,"M:S"),("8:55 GET 00:23",1380,"H:M")]:
            p=pao_header("APOLLO 11 MISSION COMMENTARY, 7/16/69 CDT "+raw+", 1/1")
            self.assertEqual((p["reported_get_seconds"],p["format"]),(t,fmt))
    def test_pao_held(self):
        for raw in ("GET T-90", "GET 57:4[:00", "GET 12:04"):
            self.assertTrue(pao_header("APOLLO 11 MISSION COMMENTARY, 7/16/69 "+raw)["status"].startswith("HOLD"))
        self.assertIsNone(pao_header("11:44:53 CDT; touchdown"))
    def test_strict_row_and_match(self):
        self.assertIsNone(parse_row("00 17 03 38 08 20. Sextant star"))
        self.assertIsNone(parse_row("O1 11 08 44 CC Roger"))
        self.assertEqual(match({"text":"CC Roger. We'll do. Over."},"01 11 08 44 CC Roger. We'll do. Over.")["seconds"],126524)
        self.assertIsNone(match({"text":"CDR Okay."},"01 11 08 44 CDR Okay.\n01 11 08 48 CDR Okay."))
    def test_no_hidden_sort(self):
        a={"status":"RASTER_OCR_CONCORDANCE_PROPOSAL","corrected_seconds":20}
        b={"status":"RASTER_OCR_CONCORDANCE_PROPOSAL","corrected_seconds":10}
        self.assertEqual(classify(a,b),"BACKWARD_PRESERVED_PENDING_SOURCE_ORDER_REVIEW")
    def test_exam_archive_allowlist(self):
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,"w") as z:
            z.writestr("source.pdf","not empirical data")
            z.writestr("sealed_answer.json","not empirical data")
        with zipfile.ZipFile(buf) as z:
            with self.assertRaises(ValueError): exact_members(z,["source.pdf"])
if __name__=="__main__": unittest.main()

