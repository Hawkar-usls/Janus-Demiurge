"""Synthetic unit fixtures only, never Ocean research evidence."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from tools.janus_ocean_existing_receipt_confluence_r1 import collect, ocean_native_observation, native_ocean_readback
from experiments.ocean_transformer.ocean_r3_registry_bridge import consume_ocean_confluence_witness, chronology_allowed


class OceanConfluenceTests(unittest.TestCase):
    def test_preserves_source_hash_and_no_authority(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "source.json"
            raw = b'{"schema":"test","status":"HOLD","candidate_sha256":"abc"}'
            p.write_bytes(raw)
            result = collect([("native_anchor", str(p))])
            self.assertEqual(result["sources"][0]["bytes_sha256"],
                             hashlib.sha256(raw).hexdigest())
            self.assertEqual(result["sources"][0]["reported_status"], "HOLD")
            self.assertFalse(result["training_authorized"])
            self.assertFalse(result["promotion_authority"])
            self.assertFalse(result["independent_exam"])

    def test_independent_hold_statuses_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "independent.json"
            p.write_text(json.dumps({"schema": "independent", "survive_status": "HOLD",
                                     "maat_status": "HOLD", "candidate_sha256": "test"}))
            result = collect([("native_anchor", str(p))])
            witness = result["sources"][0]
            self.assertEqual(witness["reported_status"], "HOLD")
            self.assertEqual(witness["survive_status"], "HOLD")
            self.assertEqual(witness["maat_status"], "HOLD")

    def test_native_ocean_wrong_source_refused_before_model_load(self):
        with self.assertRaisesRegex(ValueError, "NATIVE_OCEAN_SOURCE_PIN_HOLD"):
            ocean_native_observation(b'{"schema":"not-the-pinned-source"}')

    def test_native_ocean_pointer_without_verified_citation_refused(self):
        from janus_model.memory_cortex_growth import sealed
        pointer = sealed({"schema": "janus.memory_cortex.growth.v1",
                          "query_mode": "EXACT_CONTENT_SHA256", "status": "NO_MATCH",
                          "training_authorized": False, "promotion_authority": False,
                          "citations": []})
        with self.assertRaisesRegex(ValueError, "NATIVE_OCEAN_CORTEX_POINTER_HOLD"):
            native_ocean_readback(Path("/nonexistent"), pointer)

    def test_unknown_role_rejected(self):
        with self.assertRaisesRegex(ValueError, "UNKNOWN_ROLE"):
            collect([("unknown", "/missing")])

    def test_non_object_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.json"
            p.write_text("[]")
            with self.assertRaisesRegex(ValueError, "RECEIPT_OBJECT"):
                collect([("survive", str(p))])

    def test_adaptive_shadow_receipt_observation_only(self):
        # Contract fixture, not an empirical model result.
        cases = [{"mode":m,"budget_percent":p,"status":"HOLD_NOT_EXECUTED","model_invocations":0,"score":None}
                 for m,p in [("BASELINE",0)]+[(m,p) for p in (1,2) for m in ("FORWARD","BACKWARD","ADAPTIVE")]]
        obj = {"schema":"janus.strong_arms.adaptive_context_preflight.v1",
               "status":"SHADOW_VERIFIED_EXPERIMENT_HOLD","checkpoint_sha256":"a"*64,
               "checkpoint_config_verified":True,"shadow_secondary_truncation":False,
               "exam_commitment_metadata_only":True,"source_admitted":False,"training":False,
               "model_invocations_for_exam":0,"learning_gain":None,"survive":"NOT_RUN","maat":"HOLD",
               "isolation":{"admission_allowed":False,"status":"HOLD_STATIC_BOUNDARY_ONLY",
                            "private_exam_archive_read_by_this_program":False},"cases":cases}
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"receipt.json"
            p.write_text(json.dumps(obj))
            witness=collect([("native_context_shadow",str(p))])
            returned=consume_ocean_confluence_witness(witness,obj)
            self.assertEqual(returned["checkpoint_sha256"],"a"*64)
            self.assertIsNone(returned["candidate_sha256"])
            self.assertFalse(returned["training_authorized"])
            self.assertFalse(returned["promotion_authority"])
            self.assertEqual(returned["status"],"OBSERVED_HOLD")
            tampered=dict(obj,checkpoint_sha256="b"*64)
            with self.assertRaisesRegex(ValueError,"IDENTITY_MISMATCH"):
                consume_ocean_confluence_witness(witness,tampered)
            p.write_text(json.dumps(dict(obj,training=True)))
            with self.assertRaisesRegex(ValueError,"AUTHORITY_OR_IDENTITY_HOLD"):
                collect([("native_context_shadow",str(p))])
            self.assertFalse(chronology_allowed("data/autonomy_loop/strong_arms/context.json"))
            self.assertTrue(chronology_allowed("data/ordinary.json"))


class OneElderLessonRequestTests(unittest.TestCase):
    def test_exact_one_real_request(self):
        from tools.janus_ocean_existing_receipt_confluence_r1 import validate_elder_lesson_request
        req = json.loads(Path("protocol/OCEAN_YOUNG_FACE_ONE_ELDER_LESSON_R1.json").read_bytes())
        validate_elder_lesson_request(req)
        for changes in ({"training_authorized":True},{"lesson_count":2},{"run_attempt":2},
                        {"promotion_authority":True},{"requested_role":"exam"},
                        {"workflow":".github/workflows/janus-young-face-r1.yml"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_elder_lesson_request({**req,**changes})


if __name__ == "__main__":
    unittest.main()
