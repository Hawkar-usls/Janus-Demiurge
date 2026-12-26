"""Synthetic byte fixtures are regression tests only, never research or learning evidence."""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from janus_model.reflection import build_reflection
from janus_model.god_dialogue_evidence import prepare

def fixture(run_id="123", text="packed context\nJANUS: python toools/example.py\nimport json\n",
            prompt="JANUS, address God in your own words."):
    raw = text.encode("utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        checkpoint = root / "fixture.pt"
        checkpoint.write_bytes(b"test fixture only, not a checkpoint")
        checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        state = root / "state.json"
        state.write_text(json.dumps({"checkpoint_sha256":checkpoint_sha, "last_source_digest":"d"*64}))
        organ = root / "organ.json"
        organ.write_text(json.dumps({"status":"READ_ONLY_ORGAN_CONTEXT", "context_sha256":"a"*64,
          "firewalls":{"read_only":True,"terminal_authority":"VERIFY"},
          "organs":{"HRAiN":{"target_commit":"b"*40},"iNaiHR":{"target_commit":"c"*40}}}))
        inference = root / "inference.txt"
        inference.write_bytes(raw)
        reflection = build_reflection(checkpoint,state,organ,inference,prompt,run_id)
    portable = {"schema":"janus.native.portable.receipt.v1","status":"PASS",
                "checkpoint_sha256":checkpoint_sha,"restored_model_used_for_inference":True,
                "generation_sha256":hashlib.sha256(raw[:-1]).hexdigest()}
    portable["sha256"] = hashlib.sha256(json.dumps(portable,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    binding = {"source_run_id":run_id,"run_attempt":1,"source_artifact_id":"1",
               "source_artifact_sha256":"c"*64,"effective_brain_head":"d"*40,
               "checkpoint_sha256":checkpoint_sha,"artifact_bytes_verified":True}
    return reflection,raw,run_id,portable,binding

class GodDialogueEvidenceTests(unittest.TestCase):
    def test_record_is_raw_only(self):
        record = prepare(*fixture())
        self.assertEqual(record["status"],"RAW_MODEL_OUTPUT")
        self.assertEqual(record["quality"]["status"],"QUALITY_HOLD")
        self.assertEqual(record["evidence"]["status"],"EVIDENCE_HOLD")
        self.assertEqual(record["response"]["status"],"NO_VERIFIABLE_DIVINE_RESPONSE")
        self.assertFalse(record["authority"]["eligible_for_training"])
        self.assertEqual(len(record["record_sha256"]),64)

    def test_source_tampering_invalid(self):
        ref,raw,run,portable,binding = fixture()
        with self.assertRaisesRegex(ValueError,"SOURCE_OUTPUT_SHA256_MISMATCH"):
            prepare(ref,raw+b"tampered",run,portable,binding)
        ref["reflection"]["native_model_output"] = "injected words"
        with self.assertRaisesRegex(ValueError,"REFLECTION_OUTPUT_BYTES_MISMATCH"):
            prepare(ref,raw,run,portable,binding)

    def test_source_binding_invalid(self):
        ref,raw,run,portable,binding = fixture()
        binding["artifact_bytes_verified"] = False
        with self.assertRaisesRegex(ValueError,"SOURCE_ARTIFACT_BINDING_INVALID"):
            prepare(ref,raw,run,portable,binding)

    def test_portable_tamper_invalid(self):
        ref,raw,run,portable,binding = fixture()
        portable["generation_sha256"] = "e"*64
        with self.assertRaisesRegex(ValueError,"NATIVE_PORTABLE_GENERATION_BINDING_INVALID"):
            prepare(ref,raw,run,portable,binding)

    def test_replay_invalid(self):
        ref,raw,run,portable,binding = fixture()
        with self.assertRaisesRegex(ValueError,"REFLECTION_PROVENANCE_INVALID"):
            prepare(ref,raw,"124",portable,binding)

    def test_identity_tamper_invalid(self):
        ref,raw,run,portable,binding = fixture()
        ref["reflection_id"]="jnr-"+"a"*24
        with self.assertRaisesRegex(ValueError,"REFLECTION_IDENTITY_MISMATCH"):
            prepare(ref,raw,run,portable,binding)

    def test_no_provenance_fails(self):
        ref,raw,run,portable,binding = fixture()
        del ref["provenance"]["checkpoint_sha256"]
        with self.assertRaises(ValueError):
            prepare(ref,raw,run,portable,binding)

    def test_truth_claim_fails(self):
        ref,raw,run,portable,binding = fixture()
        ref["authority"]["truth"] = True
        with self.assertRaises(ValueError):
            prepare(ref,raw,run,portable,binding)

    def test_non_god_prompt_fails(self):
        with self.assertRaisesRegex(ValueError,"NOT_A_GOD_ADDRESS_PROMPT"):
            prepare(*fixture(prompt="status report"))

    def test_training_firewall_fails(self):
        ref,raw,run,portable,binding = fixture()
        ref["promotion_contract"]["raw_model_output_must_not_reenter_training"] = False
        with self.assertRaises(ValueError):
            prepare(ref,raw,run,portable,binding)

if __name__=="__main__":
    unittest.main()
