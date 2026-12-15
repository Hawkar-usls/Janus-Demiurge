import unittest
from tools.organism_hereditary_continuity import gate

def model(loss=1.0, skills=(True,False)):
    return {"cohorts":{"anchor":{"loss":loss}},"tasks":[{"exact_match":s} for s in skills]}

class HeredityGate(unittest.TestCase):
    def test_exact_and_retained(self):
        a=model(); b=model(.9,(True,True))
        self.assertEqual(gate(a,b,a,b),"PUBLIC_REPLAY_NONREGRESSION_PASS_NOT_BLIND")
    def test_lost_historical_skill_not_hidden_by_new_skill(self):
        a=model(); b=model(.9,(False,True))
        self.assertEqual(gate(a,b,a,b),"HOLD_HISTORICAL_TASK_REGRESSION")
    def test_loss_regression(self):
        a=model(); b=model(1.01)
        self.assertEqual(gate(a,b,a,b),"HOLD_HISTORICAL_LOSS_REGRESSION")
    def test_zero_skill_not_pass(self):
        a=model(skills=(False,False)); b=model(.9)
        self.assertEqual(gate(a,b,a,b),"HOLD_NO_DEMONSTRATED_HISTORICAL_TASK_SKILL")
    def test_nonexact_replay(self):
        a=model(); b=model(.9)
        self.assertEqual(gate(a,b,a,model(.91)),"HOLD_PORTABLE_REPLAY_MISMATCH")

if __name__=="__main__": unittest.main()
