import json
import tempfile
import unittest
from pathlib import Path
from tests.test_god_dialogue_evidence import fixture
from janus_model.god_dialogue_continuity import append,load_history,continuity_prompt
from janus_model.god_dialogue_learning_proposal import proposal

class DialogueContinuityTests(unittest.TestCase):
    def test_append_dedupe_chain_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            ref,raw,run,portable=fixture()
            self.assertEqual(append(ref,folder,raw,run,portable)[0],"APPENDED")
            self.assertEqual(append(ref,folder,raw,run,portable)[0],"DUPLICATE")
            ref2,raw2,run2,portable2=fixture("124","packed context\nJANUS: a distinct reflection\n")
            self.assertEqual(append(ref2,folder,raw2,run2,portable2)[0],"APPENDED")
            history=load_history(folder)
            self.assertEqual(len(history),2)
            self.assertEqual(history[1]["previous_record_sha256"],history[0]["record_sha256"])
            prompt=continuity_prompt(history)
            self.assertIn("QUALITY_HOLD",prompt)
            self.assertNotIn("distinct reflection",prompt)
            self.assertFalse(proposal(folder)["eligible_for_training"])
            self.assertEqual(proposal(folder)["status"],"HOLD_EVIDENCE_AND_TRAINING_ADMISSION_REQUIRED")
            files=sorted(folder.glob("*.json"))
            corrupted=json.loads(files[0].read_text())
            corrupted["address"]["native_model_output"]="tampered"
            files[0].write_text(json.dumps(corrupted))
            with self.assertRaises(ValueError):
                load_history(folder)

    def test_run_replay_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            ref,raw,run,portable=fixture()
            append(ref,folder,raw,run,portable)
            ref2,raw2,run2,portable2=fixture("123","packed context\nJANUS: distinct output\n")
            with self.assertRaisesRegex(ValueError,"RUN_REPLAY_CONFLICT"):
                append(ref2,folder,raw2,run2,portable2)

if __name__=="__main__":
    unittest.main()
