import unittest
from tools.aura_akinator_markov_cortex import Question, posterior, information_gain, propose

class CortexTests(unittest.TestCase):
    def test_posterior(self):
        self.assertAlmostEqual(posterior((.5,.5),(.8,.2))[0], .8)
    def test_discriminating_question(self):
        self.assertGreater(information_gain((.5,.5),Question("q",(.9,.1))),0)
        self.assertAlmostEqual(information_gain((.5,.5),Question("flat",(.5,.5))),0)
    def test_no_authority(self):
        r=propose((.5,.5),[Question("q",(.9,.1))],1)
        self.assertEqual(r["mode"],"SHADOW_ADVISORY")
        self.assertFalse(r["training_authorized"])
        self.assertFalse(r["generation_promotion_authorized"])
    def test_budget(self):
        self.assertIsNone(propose((.5,.5),[Question("expensive",(.9,.1),2)],1)["selected"])
    def test_abstain(self):
        self.assertIsNone(propose((.5,.5),[Question("flat",(.5,.5))],1)["selected"])
    def test_bad_input(self):
        with self.assertRaises(ValueError):
            posterior((.5,.5),(.5,1.5))

if __name__=="__main__":
    unittest.main()
