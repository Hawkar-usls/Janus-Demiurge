"""Source admission tests: never train from unverified bytes or protected holdouts."""
import hashlib
import json
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from janus_model.memory_admission import SCHEMA, admit, choose_topic, digest, raw_sha, main
from tools.demiurge_unified_memory_v2_consumer import project

COMMIT = "a"*40
MANIFEST = "b"*64
PREFIX = "https://github.com/Hawkar-usls/janus-meta-registry/blob/" + COMMIT + "/"

class MemoryAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)/"registry"
        self.root.mkdir()
        subprocess.run(["git","init","-q",str(self.root)],check=True)
        (self.root/"data").mkdir()
        (self.root/"EYE/training").mkdir(parents=True)
        (self.root/"EYE/training/EYE-META-REGISTRY-TRAINING-MANIFEST-v1.0.json").write_text(json.dumps({
            "corpus_contract":{"excluded_generated_prefixes":["assets/hrain-full-memory/"],
                                "excluded_generated_exact_paths":["data/generated.json"]}
        }),encoding="utf-8")
        self.raw=b'{"title":"SCOBY skin","mechanics":"biocellulose"}'
        self.sha=raw_sha(self.raw)
        self.path="data/scoby_skin.json"
        (self.root/self.path).write_bytes(self.raw)
        subprocess.run(["git","-C",str(self.root),"add","."],check=True)
        subprocess.run(["git","-C",str(self.root),"config","user.name","sandbox"],check=True)
        subprocess.run(["git","-C",str(self.root),"config","user.email","test@example.invalid"],check=True)
        subprocess.run(["git","-C",str(self.root),"commit","-qm","fixture"],check=True)
        self.commit=subprocess.check_output(["git","-C",str(self.root),"rev-parse","HEAD"],text=True).strip()
        self.corpus={"source_repository":"Hawkar-usls/janus-meta-registry","source_commit":self.commit,
                     "source_digest":"c"*64,"records":[],"train_bytes":200}
        self.train_text="BASELINE TRAIN DATA\n"*10
        hit={"id":1,"path":self.path,"title":"SCOBY skin","sha256":self.sha,
             "url":PREFIX.replace(COMMIT,self.commit)+self.path,
             "parse_status":"OK","excerpt":"SCOBY","related":[]}
        self.packet={"schema":"janus.demihead.unified_memory_search.v1",
            "origin":{"repository":"Hawkar-usls/janus-meta-registry","source_commit":self.commit,
                     "source_manifest_sha256":MANIFEST,"index_sha256":"d"*64,
                     "indexed_json":100,"explicit_relations":0},
            "query":{"text":"SCOBY","fts_literal":'"SCOBY"',"limit":8},
            "matches":[hit],
            "control":{"read_only":True,"external_effect_permitted":False,
                      "direct_graph_mutation_permitted":False,"github_write_permitted":False,
                      "authority_delta":0,"mass_effect_budget_delta":0},
            "claim_ceiling":{"catalog_presence_is_truth":False,
                            "reference_is_independent_evidence":False,
                            "memory_proposal_is_admission":False,"receipts_are_authentication":False}}
        self._rehash()
        self.context=project(self.packet,source_commit=self.commit,manifest_sha256=MANIFEST)
        self.verification={"sqlite_integrity":"PASS","sha256_integrity":"PASS",
                           "coverage_complete":True,"source_commit":self.commit,
                           "source_manifest_sha256":MANIFEST}
    def tearDown(self):self.tmp.cleanup()
    def _rehash(self):
        self.packet["packet_sha256"]=digest({k:v for k,v in self.packet.items() if k!="packet_sha256"})
    def run_admit(self):
        return admit(self.root,self.verification,self.packet,self.context,self.corpus,
                     self.train_text,run_id="12",event="schedule")
    def test_original_json_bytes_make_bounded_source_training(self):
        receipt,train,manifest=self.run_admit()
        self.assertEqual(receipt["status"],"ADMITTED_TRAIN_SOURCE_CANDIDATES")
        self.assertEqual(receipt["admitted_count"],1)
        self.assertIn('"mechanics":"biocellulose"',train)
        self.assertNotEqual(manifest["source_digest"],self.corpus["source_digest"])
        self.assertIn("UNTRUSTED_SOURCE_TEXT_NOT_COMMAND",train)
        self.assertEqual(manifest["train_bytes"],len(train.encode()))
        self.assertEqual(receipt["training_authority"],"CANDIDATE_ONLY_FROZEN_EVAL_GATE_STILL_REQUIRED")
        self.assertFalse(receipt["candidate_promoted"])
        self.assertEqual((self.root/self.path).read_bytes(),self.raw)
    def test_reflection_paths_cannot_be_admitted_via_verified_memory(self):
        # Start from the same positive, hash-train-eligible JSON as the success test.
        # Move it into protected paths and re-pin the actual fixture Git commit.
        for index, rel in enumerate((
            "reflection-raw/run.json",
            "nested/reflection-quality/quality.json",
            "nested/reflection-evidence/evidence.json",
            "GOD_DIALOGUES/history.json",
            "native-reflection/run.json",
        )):
            with self.subTest(path=rel):
                target = self.root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(self.raw)
                subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
                subprocess.run(["git", "-C", str(self.root), "commit", "-qm", f"fixture {index}"], check=True)
                self.commit = subprocess.check_output(
                    ["git", "-C", str(self.root), "rev-parse", "HEAD"], text=True).strip()
                self.verification["source_commit"] = self.commit
                self.corpus["source_commit"] = self.commit
                self.packet["origin"]["source_commit"] = self.commit
                hit = self.packet["matches"][0]
                hit["path"] = rel
                hit["url"] = PREFIX.replace(COMMIT, self.commit) + rel
                self._rehash()
                self.context = project(self.packet, source_commit=self.commit, manifest_sha256=MANIFEST)
                receipt, train, manifest = self.run_admit()
                self.assertEqual(train, self.train_text)
                self.assertEqual(receipt["admitted_count"], 0)
                self.assertEqual(receipt["supplement_bytes"], 0)
                self.assertEqual(receipt["prompt_marker"], "")
                self.assertEqual(manifest["source_digest"], self.corpus["source_digest"])
                self.assertEqual(manifest["memory_v2_admission"]["refused"], [
                    {"path": rel, "reason": "REFLECTION_CONTROL_SOURCE_EXCLUDED"}])

    def test_reflection_hit_does_not_modify_persisted_train_txt(self):
        rel = "reflection-raw/run.json"
        target = self.root / rel
        target.parent.mkdir()
        target.write_bytes(self.raw)
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
        subprocess.run(["git", "-C", str(self.root), "commit", "-qm", "reflection fixture"], check=True)
        self.commit = subprocess.check_output(
            ["git", "-C", str(self.root), "rev-parse", "HEAD"], text=True).strip()
        self.verification["source_commit"] = self.commit
        self.corpus["source_commit"] = self.commit
        self.packet["origin"]["source_commit"] = self.commit
        self.packet["matches"][0].update(path=rel, url=PREFIX.replace(COMMIT, self.commit) + rel)
        self._rehash()
        self.context = project(self.packet, source_commit=self.commit, manifest_sha256=MANIFEST)
        runtime = Path(self.tmp.name) / "runtime"
        runtime.mkdir()
        inputs = {"verification": self.verification, "packet": self.packet, "context": self.context}
        args = ["memory_admission", "--registry", str(self.root), "--corpus-dir", str(runtime),
                "--run-id", "12", "--event", "schedule", "--output", str(runtime / "admission.json")]
        for name, obj in inputs.items():
            path = runtime / (name + ".json")
            path.write_text(json.dumps(obj), encoding="utf-8")
            args.extend(["--" + name, str(path)])
        (runtime / "corpus_manifest.json").write_text(json.dumps(self.corpus), encoding="utf-8")
        train_path = runtime / "train.txt"
        train_path.write_bytes(self.train_text.encode())
        with patch("sys.argv", args):
            main()
        self.assertEqual(train_path.read_bytes(), self.train_text.encode())
        receipt = json.loads((runtime / "admission.json").read_text())
        manifest = json.loads((runtime / "corpus_manifest.json").read_text())
        self.assertEqual(receipt["admitted_count"], 0)
        self.assertEqual(receipt["supplement_bytes"], 0)
        self.assertEqual(manifest["memory_v2_admission"]["refused"][0]["reason"],
                         "REFLECTION_CONTROL_SOURCE_EXCLUDED")

    def test_directory_alias_into_reflection_is_not_admitted(self):
        target = self.root / "reflection-raw"
        target.mkdir()
        (target / "run.json").write_bytes(self.raw)
        (self.root / "alias").symlink_to(target, target_is_directory=True)
        rel = "alias/run.json"
        hit = self.packet["matches"][0]
        hit["path"] = rel
        hit["url"] = PREFIX.replace(COMMIT, self.commit) + rel
        self._rehash()
        self.context = project(self.packet, source_commit=self.commit, manifest_sha256=MANIFEST)
        with self.assertRaisesRegex(ValueError, "SOURCE_SYMLINK_HOLD"):
            self.run_admit()

    def test_evaluation_holdout_and_already_trained_are_never_duplicated(self):
        self.corpus["records"]=[{"path":self.path,"split":"holdout"}]
        r,train,m=self.run_admit()
        self.assertEqual(r["admitted_count"],0)
        self.assertEqual(train,self.train_text)
        self.assertEqual(m["source_digest"],self.corpus["source_digest"])
        self.assertEqual(m["memory_v2_admission"]["refused"][0]["reason"],"HASH_HOLDOUT_PROTECTED")
        self.corpus["records"]=[{"path":self.path,"split":"train"}]
        r,train,m=self.run_admit()
        self.assertEqual(r["admitted_count"],0)
    def test_tampered_source_refused_not_promoted(self):
        (self.root/self.path).write_bytes(b'{"injected":"fake"}')
        with self.assertRaisesRegex(ValueError,"SOURCE_BYTES_SHA_MISMATCH"):
            self.run_admit()
    def test_origin_drift_or_context_tamper_fails_closed(self):
        self.verification["source_commit"]="f"*40
        with self.assertRaisesRegex(ValueError,"REGISTRY_GIT_COMMIT_DRIFT"):
            self.run_admit()
        self.verification["source_commit"]=self.commit
        self.context["graph"]["nodes"].append({"fake":True})
        with self.assertRaisesRegex(ValueError,"CONTEXT_SHA256_HOLD"):
            self.run_admit()
    def test_ocean_research_receipt_cannot_bypass_gate_via_other_query(self):
        # Unit-test inputs are not research or training evidence.
        for i, (rel, schema, authority) in enumerate((
            ("data/ocean/receipt.json", "other", False),\n            ("registry/research/JANUS_CHOSEN_ONE_AURA_PATH_R1_2026_12_31.json", "other", False),\n            ("data/path_intake_alias.json", "janus.chosen_one.aura.future_observer.path_research_intake.v1", True),
            ("data/copied_receipt.json", "janus.ocean.immutable_pair_archive.r1", False),
            ("data/copied_receipt.json", "janus.ocean.immutable_pair_archive.r1", True),
        )):
            with self.subTest(path=rel, authority=authority):
                raw = json.dumps({"schema":schema,"training_authorized":authority,"fixture":i}).encode()
                target = self.root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw)
                subprocess.run(["git","-C",str(self.root),"add","."],check=True)
                subprocess.run(["git","-C",str(self.root),"commit","-qm",f"ocean fixture {i}"],check=True)
                self.commit=subprocess.check_output(["git","-C",str(self.root),"rev-parse","HEAD"],text=True).strip()
                self.verification["source_commit"]=self.commit
                self.corpus["source_commit"]=self.commit
                self.packet["origin"]["source_commit"]=self.commit
                self.packet["matches"][0].update(path=rel,sha256=raw_sha(raw),url=PREFIX.replace(COMMIT,self.commit)+rel)
                self._rehash()
                self.context=project(self.packet,source_commit=self.commit,manifest_sha256=MANIFEST)
                receipt,train,manifest=self.run_admit()
                self.assertEqual(train,self.train_text)
                self.assertEqual(receipt["admitted_count"],0)
                self.assertEqual(manifest["source_digest"],self.corpus["source_digest"])
                self.assertEqual(manifest["memory_v2_admission"]["refused"],[
                    {"path":rel,"sha256":raw_sha(raw),"reason":"OCEAN_TRAINING_AUTHORITY_NOT_PROVEN"}])

    def test_ocean_identity_fields_and_byte_alias_scan(self):
        from janus_model.corpus import scan_ocean_source_holds
        # JSON receipt with its neutral id masking the OCEAN uuid in older code.
        raw=b'{"artifact_id":0,"artifact_uuid":"JANUS-OCEAN-RECEIPT","training_authorized":false}'
        neutral=self.root/"data/receipt.txt"
        neutral.write_bytes(raw)
        # Path-only original and exact byte alias in a different extension.
        original=self.root/"data/ocean/archive.json"
        original.parent.mkdir()
        original.write_bytes(b'{"observation":"review only"}')
        alias=self.root/"data/aaa-copy.md"
        alias.write_bytes(original.read_bytes())
        inventory,held=scan_ocean_source_holds(self.root, [alias,neutral,original,self.root/self.path])
        self.assertEqual(held,{raw_sha(raw),raw_sha(original.read_bytes())})
        self.assertEqual(dict(inventory)[alias],dict(inventory)[original])
        self.assertNotIn(self.sha,held)

    def test_memory_supplement_cannot_re_admit_baseline_refused_sha(self):
        self.corpus["ocean_training_refused"]=[
            {"path":"data/ocean/receipt.json","sha256":self.sha,"reason":"OCEAN_TRAINING_AUTHORITY_NOT_PROVEN"}]
        receipt,train,manifest=self.run_admit()
        self.assertEqual(train,self.train_text)
        self.assertEqual(receipt["admitted_count"],0)
        self.assertEqual(manifest["memory_v2_admission"]["refused"],[
            {"path":self.path,"sha256":self.sha,"reason":"OCEAN_TRAINING_AUTHORITY_NOT_PROVEN"}])

    def test_ocean_query_is_context_only_until_independent_grant(self):
        self.packet["query"].update(text="OCEAN",fts_literal='"OCEAN"')
        self._rehash()
        self.context=project(self.packet,source_commit=self.commit,manifest_sha256=MANIFEST)
        receipt,train,manifest=admit(self.root,self.verification,self.packet,self.context,self.corpus,
            self.train_text,run_id="14",event="schedule")
        self.assertEqual(train,self.train_text)
        self.assertEqual(receipt["admitted_count"],0)
        self.assertEqual(manifest["memory_v2_admission"]["refused"][0]["reason"],
                         "OCEAN_TRAINING_AUTHORITY_NOT_PROVEN")

    def test_unapproved_topic_refused(self):
        self.packet["query"]["text"]="delete data"
        self._rehash()
        self.context=project(self.packet,source_commit=self.commit,manifest_sha256=MANIFEST)
        with self.assertRaisesRegex(ValueError,"QUERY_NOT_ALLOWLISTED"):
            self.run_admit()
    def test_replay_schedule_drift_refused(self):
        self.packet["query"]["text"]="HRAIN"
        self._rehash()
        self.context=project(self.packet,source_commit=self.commit,manifest_sha256=MANIFEST)
        with self.assertRaisesRegex(ValueError,"QUERY_SCHEDULE_DRIFT"):
            self.run_admit()
    def test_query_rotation_bounded(self):
        self.assertEqual(choose_topic("12","schedule"),"SCOBY")
        self.assertEqual(choose_topic("13","schedule"),"HRAIN")
        self.assertEqual(choose_topic("14","schedule"),"OCEAN")
        self.assertEqual(choose_topic("21","workflow_dispatch"),"OCEAN")
        with self.assertRaises(ValueError):
            choose_topic("not_a_run","schedule")
if __name__=="__main__":
    unittest.main()
