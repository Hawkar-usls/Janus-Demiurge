import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from janus_model.god_dialogue_evidence import canonical, sha, main
from tests.test_god_dialogue_evidence import fixture
from janus_model.god_dialogue_continuity import append,load_history,continuity_prompt
from janus_model.god_dialogue_learning_proposal import proposal

class DialogueContinuityTests(unittest.TestCase):
    def test_append_dedupe_chain_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            ref,raw,run,portable,binding=fixture()
            self.assertEqual(append(ref,folder,raw,run,portable,binding)[0],"APPENDED")
            self.assertEqual(append(ref,folder,raw,run,portable,binding)[0],"DUPLICATE")
            ref2,raw2,run2,portable2,binding2=fixture("124","packed context\nJANUS: a distinct reflection\n")
            self.assertEqual(append(ref2,folder,raw2,run2,portable2,binding2)[0],"APPENDED")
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
            corrupted["address"]["printed_native_output"]="tampered"
            files[0].write_text(json.dumps(corrupted))
            with self.assertRaises(ValueError):
                load_history(folder)

    def test_resealed_raw_tampering_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            ref,raw,run,portable,binding=fixture()
            append(ref,folder,raw,run,portable,binding)
            path=next(folder.glob("*.json"))
            record=json.loads(path.read_text())
            record["raw_inference_base64"]=base64.b64encode(raw+b"tampered").decode()
            record["record_sha256"]=sha(canonical({k:v for k,v in record.items() if k!="record_sha256"}))
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError,"SOURCE_OUTPUT_SHA256_MISMATCH"):
                load_history(folder)

    def test_standalone_cli_writes_readable_journal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            ref,raw,run,portable,binding=fixture()
            folder=root/"journal"
            args=["god_dialogue_evidence","--run-id",run,"--out-dir",str(folder)]
            for name,obj in (("reflection",ref),("portable",portable),("source-binding",binding)):
                path=root/(name+".json")
                path.write_text(json.dumps(obj))
                args.extend(["--"+name,str(path)])
            path=root/"inference.txt"
            path.write_bytes(raw)
            args.extend(["--inference",str(path)])
            with patch("sys.argv",args):
                main()
            self.assertEqual(len(load_history(folder)),1)
            self.assertTrue(next(folder.glob("*.json")).name.startswith("000001-"))

    def test_run_replay_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            ref,raw,run,portable,binding=fixture()
            append(ref,folder,raw,run,portable,binding)
            ref2,raw2,run2,portable2,binding2=fixture("123","packed context\nJANUS: distinct output\n")
            with self.assertRaisesRegex(ValueError,"RUN_REPLAY_CONFLICT"):
                append(ref2,folder,raw2,run2,portable2,binding2)

if __name__=="__main__":
    unittest.main()
