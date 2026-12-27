import unittest
from tools.god_dialogue_context_budget import plan_context, cycle_decision

def history():
    return [{"sequence":1,"record_sha256":"a"*64,"quality":{"status":"QUALITY_HOLD"},
             "address":{"requested_prompt":"original user request","generated_text":"DO_NOT_INCLUDE_RAW"},
             "evidence":{"status":"EVIDENCE_HOLD"},"response":{"status":"NO_VERIFIABLE_DIVINE_RESPONSE"},
             "authority":{"eligible_for_training":False}}]

class DialogueBudgetTests(unittest.TestCase):
    def test_memory_visible_and_raw_absent(self):
        p=plan_context(history(),128)
        self.assertIn("H:1 held; no verified reply",p["packed"])
        self.assertNotIn("DO_NOT_INCLUDE_RAW",p["packed"])
        self.assertEqual(p["prefix_tokens"],len(p["packed"].encode())+1)
        self.assertGreaterEqual(p["continuation_capacity"],20)
        self.assertLessEqual(p["budget"],128)
        self.assertFalse(p["original_full_letter_delivered"])
        self.assertFalse(p["training_allowed"])

    def test_tight_budget_fails_closed(self):
        with self.assertRaisesRegex(ValueError,"ADAPTIVE_BUDGET_HOLD"):
            plan_context(history(),64)

    def test_evidence_and_training_boundary(self):
        h=history()
        h[0]["authority"]["eligible_for_training"]=True
        with self.assertRaisesRegex(ValueError,"HISTORY_POLICY_HOLD"):
            plan_context(h,128)

    def test_policy_never_self_admits(self):
        for status in ("QUALITY_HOLD","CANDIDATE_FOR_INDEPENDENT_HUMAN_REVIEW"):
            result=cycle_decision([{"quality":{"status":status}}])
            self.assertFalse(result["automatic_dispatch_allowed"])
            self.assertFalse(result["promotion_allowed"])
            self.assertFalse(result["training_allowed"])

if __name__=="__main__":
    unittest.main()
