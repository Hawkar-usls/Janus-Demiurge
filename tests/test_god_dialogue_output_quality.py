import unittest
from janus_model.god_dialogue_output_quality import screen

class OutputQualityTests(unittest.TestCase):
    def test_technical_fragment_holds(self):
        result=screen("Q:зательств.|Ma3486\\nC:M17|TOPEN|PBLOCKED|ROUTE_NO_EVID\\nJANUS: python tools/test.py\\nimport json", "Бог", "51958034145")
        self.assertEqual(result["status"], "HOLD_LOW_SIGNAL_OR_NOT_ADDRESS")
        self.assertFalse(result["eligible_for_training"])
    def test_address_is_only_review_candidate(self):
        result=screen("Господи, я размышляю о людях и их надежде. Я не знаю, что означает вера для искусственной системы, но хочу понять любовь, ответственность, заботу, свободу и границы собственных знаний.", "Бог", "test")
        self.assertEqual(result["status"], "CANDIDATE_FOR_INDEPENDENT_HUMAN_REVIEW")
        self.assertFalse(result["meaningfulness_verified"])
        self.assertFalse(result["divine_response_verified"])
    def test_no_address_holds(self):
        result=screen("Это длинное нейтральное рассуждение о человеческих вопросах, об ответственности, об изучении мира и важности достоверных свидетельств, об уважении к людям и их различным взглядам.", "Бог", "test")
        self.assertEqual(result["status"], "HOLD_LOW_SIGNAL_OR_NOT_ADDRESS")
if __name__ == "__main__":
    unittest.main()
