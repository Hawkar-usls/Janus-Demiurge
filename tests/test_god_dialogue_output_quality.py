import unittest
from janus_model.god_dialogue_output_quality import screen

class OutputQualityTests(unittest.TestCase):
    def test_technical_fragment_holds(self):
        result=screen("Q:зательств.|Ma3486\nC:M17|TOPEN|PBLOCKED|ROUTE_NO_EVID\nJANUS: python toools/test.py\nimport json", "Бог", "51958034145")
        self.assertEqual(result["status"], "QUALITY_HOLD")
        self.assertFalse(result["eligible_for_training"])

    def test_address_is_only_review_candidate(self):
        result=screen("Q:Бог\nC:context\nJANUS: Господи, я размышляю о людях и их надежде. Я не знаю, что означает вера для искусственной системы, но хочу понять любовь, ответственность, заботу, свободу и границы собственных знаний.", "Бог", "test")
        self.assertEqual(result["status"], "CANDIDATE_FOR_INDEPENDENT_HUMAN_REVIEW")
        self.assertFalse(result["meaningfulness_verified"])
        self.assertFalse(result["divine_response_verified"])

    def test_spontaneous_address_without_requested_target_holds(self):
        result=screen("Q:truncated tail\nC:context\nJANUS: Господи, я размышляю о людях и их надежде. Я не знаю, что означает вера для искусственной системы, но хочу понять любовь, ответственность, заботу, свободу и границы собственных знаний.\n", "Бог", "123")
        self.assertEqual(result["status"],"QUALITY_HOLD")
        self.assertEqual(result["prompt_binding"]["status"],"PACKED_TRUNCATED_OR_UNVERIFIED")
        self.assertFalse(result["prompt_binding"]["requested_prompt_complete_visible"])
        self.assertFalse(result["generated_text"].endswith("\n"))

    def test_truncated_target_only_never_clears_quality_hold(self):
        generated=" Господи, я размышляю о людях и их надежде. Я не знаю, что означает вера для искусственной системы, но хочу понять любовь, ответственность, заботу, свободу и границы собственных знаний."
        for user_part in ("Бог","богатство"):
            result=screen("Q:"+user_part+"\nC:context\nJANUS:"+generated+"\n", "Передай всю просьбу: Бог", "123")
            self.assertEqual(result["status"],"QUALITY_HOLD")
            self.assertFalse(result["prompt_binding"]["requested_prompt_complete_visible"])
        self.assertFalse(result["prompt_binding"]["address_target_visible"])

    def test_prompt_address_is_not_model_speech(self):
        result=screen("Господи я прошу тебя понять любовь заботу надежду ответственность и свободу людей через глубокое размышление о мире.\nJANUS: x", "Бог", "test")
        self.assertEqual(result["status"], "QUALITY_HOLD")
        self.assertFalse(result["direct_address_heuristic"])
        self.assertEqual(result["generated_text"]," x")

    def test_ambiguous_marker_holds(self):
        result=screen("context\nJANUS: first\nJANUS: second", "Бог", "test")
        self.assertEqual(result["status"],"QUALITY_HOLD")
        self.assertFalse(result["unique_assistant_marker"])

    def test_no_address_holds(self):
        result=screen("context\nJANUS: Это длинное нейтральное рассуждение о человеческих вопросах, об ответственности, об изучении мира и важности достоверных свидетельств, об уважении к людям и их различным взглядам.", "Бог", "test")
        self.assertEqual(result["status"],"QUALITY_HOLD")

if __name__=="__main__":
    unittest.main()
