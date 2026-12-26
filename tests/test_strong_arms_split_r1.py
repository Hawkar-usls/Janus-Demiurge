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
if __name__=="__main__": unittest.main()
