import unittest
from tools.key_smartkeyring import SmartKeyring,ModelNavigator,identify,Hold
class Tests(unittest.TestCase):
    def test_types(self):
        for x,p in [("AIzaTEST","gemini"),("gsk_TEST","groq"),("sk-or-v1-TEST","openrouter"),("sk-ant-TEST","anthropic"),("sk-TEST","AMBIGUOUS"),("a"*40,"UNKNOWN")]:self.assertEqual(identify(x),p)
    def test_wrong_type(self):
        with self.assertRaises(Hold):SmartKeyring([("K","gemini","gsk_TEST")])
    def test_rotation(self):
        r=SmartKeyring([("A","gemini","AIzaTEST1"),("B","gemini","AIzaTEST2")]);a=r.get_best_key("gemini");b=r.get_best_key("gemini")
        self.assertNotEqual(a.alias,b.alias);r.bury(a.alias);self.assertEqual(r.get_best_key("gemini").alias,b.alias)
        self.assertNotIn("AIza",repr(r.inventory()));self.assertNotIn("AIza",repr(a))
    def test_no_unknown_authority(self):
        self.assertTrue(all(not x["execution_authority"] for x in ModelNavigator().plan("reasoning")))
