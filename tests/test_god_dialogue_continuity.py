import copy
import json
import tempfile
import unittest
from pathlib import Path
from tests.test_god_dialogue_evidence import BASE
from janus_model.god_dialogue_continuity import append,load_history,continuity_prompt
from janus_model.god_dialogue_learning_proposal import proposal

class DialogueContinuityTests(unittest.TestCase):
    def test_append_dedupe_chain_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            first=copy.deepcopy(BASE)
            self.assertEqual(append(first,folder)[0],"APPENDED")
            self.assertEqual(append(first,folder)[0],"DUPLICATE")
            second=copy.deepcopy(BASE)
            second["reflection_id"]="jnr-second"
            second["reflection"]["native_model_output"]="A distinct reflection"
            self.assertEqual(append(second,folder)[0],"APPENDED")
            history=load_history(folder)
            self.assertEqual(len(history),2)
            self.assertEqual(history[1]["previous_record_sha256"],history[0]["record_sha256"])
            self.assertIn("previous recorded",continuity_prompt(history))
            self.assertFalse(proposal(folder)["eligible_for_training"])
            self.assertEqual(proposal(folder)["status"],"HOLD_INDEPENDENT_MAAT_REQUIRED")
            files=sorted(folder.glob("*.json"))
            corrupted=json.loads(files[0].read_text())
            corrupted["address"]["native_model_output"]="tampered"
            files[0].write_text(json.dumps(corrupted))
            with self.assertRaises(ValueError):
                load_history(folder)

if __name__=="__main__":
    unittest.main()
