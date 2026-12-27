import unittest
from tools.semantic_steganography_r1 import encode, decode, receipt

class CodecTests(unittest.TestCase):
    def test_roundtrip(self):
        for value in ("", "TACHYON: HOLD", "Привет ❤️", '{"status":"HOLD"}'):
            self.assertEqual(decode(encode(value)), value)
    def test_known_vector(self):
        self.assertEqual(encode("A"), "\u200b\u200c\u200b\u200b\u200b\u200b\u200b\u200c")
    def test_reject_corruption(self):
        for value in ("a", "\u200b", "\u200b"*7, "\u200b"*7+"X"):
            with self.assertRaises(ValueError): decode(value)
    def test_guard(self):
        with self.assertRaises(ValueError): encode("x"*4097)
        self.assertEqual(receipt("TACHYON: HOLD")["instruction_authority"], "NONE")
        self.assertTrue(receipt("TACHYON: HOLD")["roundtrip_pass"])

if __name__ == "__main__":
    unittest.main()
