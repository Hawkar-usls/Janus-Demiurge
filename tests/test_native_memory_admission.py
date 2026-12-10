"""Source admission tests: never train from unverified bytes or protected holdouts."""
import copy
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from janus_model import memory_admission
from janus_model.corpus import build_corpus
from janus_model.eval_contract import DEFAULT_ANCHOR, contract_identity
from janus_model.memory_admission import SCHEMA, admit, choose_topic, digest, raw_sha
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
    def test_evaluation_holdout_and_already_trained_are_never_duplicated(self):
        self.corpus["records"]=[{"path":self.path,"split":"holdout","sha256":self.sha}]
        r,train,m=self.run_admit()
        self.assertEqual(r["admitted_count"],0)
        self.assertEqual(train,self.train_text)
        self.assertEqual(m["source_digest"],self.corpus["source_digest"])
        self.assertEqual(m["memory_v2_admission"]["refused"][0]["reason"],"HASH_HOLDOUT_PROTECTED")
        self.corpus["records"]=[{"path":self.path,"split":"train","sha256":self.sha}]
        r,train,m=self.run_admit()
        self.assertEqual(r["admitted_count"],0)
    def test_conflicting_or_duplicate_split_records_fail_closed(self):
        for records in (
            [{"path":self.path,"split":"holdout","sha256":self.sha},{"path":self.path,"split":"train","sha256":self.sha}],
            [{"path":self.path,"split":"train","sha256":self.sha},{"path":self.path,"split":"holdout","sha256":self.sha}],
            [{"path":self.path,"split":"train","sha256":self.sha},{"path":self.path,"split":"train","sha256":self.sha}],
        ):
            with self.subTest(records=records):
                self.corpus["records"]=records
                with self.assertRaisesRegex(ValueError,"CORPUS_SPLIT_LEDGER_DUPLICATE"):
                    self.run_admit()
    def test_previously_admitted_source_cannot_be_replayed(self):
        receipt,train,manifest=self.run_admit()
        self.assertEqual(receipt["admitted_count"],1)
        self.train_text=train
        self.corpus=manifest
        with self.assertRaisesRegex(ValueError,"MEMORY_ADMISSION_REPLAY"):
            self.run_admit()
    def test_duplicate_source_hits_cannot_create_duplicate_examples(self):
        for alias in (False,True):
            with self.subTest(alias=alias):
                duplicate=copy.deepcopy(self.packet["matches"][0])
                duplicate["id"]=2
                if alias:
                    duplicate["path"]="data/scoby_alias.json"
                    duplicate["url"]=PREFIX.replace(COMMIT,self.commit)+duplicate["path"]
                self.packet["matches"].append(duplicate)
                self._rehash()
                self.context=project(self.packet,source_commit=self.commit,manifest_sha256=MANIFEST)
                with self.assertRaisesRegex(ValueError,"MEMORY_DUPLICATE_SOURCE"):
                    self.run_admit()
                self.packet["matches"].pop()
    def test_tampered_source_refused_not_promoted(self):
        (self.root/self.path).write_bytes(b'{"injected":"fake"}')
        with self.assertRaisesRegex(ValueError,"SOURCE_BYTES_SHA_MISMATCH"):
            self.run_admit()
    def test_self_consistent_dirty_or_untracked_source_is_refused(self):
        for untracked in (False,True):
            with self.subTest(untracked=untracked):
                path="data/untracked.json" if untracked else self.path
                raw=b'{"title":"SCOBY changed"}'
                (self.root/path).write_bytes(raw)
                self.packet["matches"][0].update(path=path,sha256=raw_sha(raw),
                    url=PREFIX.replace(COMMIT,self.commit)+path)
                self._rehash()
                self.context=project(self.packet,source_commit=self.commit,manifest_sha256=MANIFEST)
                with self.assertRaisesRegex(ValueError,"SOURCE_NOT_COMMITTED" if untracked else "SOURCE_GIT_BLOB_MISMATCH"):
                    self.run_admit()
    def test_identical_corpus_content_under_another_path_is_not_admitted(self):
        for split in ("train","holdout"):
            with self.subTest(split=split):
                self.corpus["records"]=[{"path":"data/other.json","split":split,"sha256":self.sha}]
                receipt,train,manifest=self.run_admit()
                self.assertEqual(receipt["admitted_count"],0)
                self.assertEqual(train,self.train_text)
                self.assertEqual(manifest["memory_v2_admission"]["refused"][0]["reason"],
                    "HASH_HOLDOUT_PROTECTED" if split=="holdout" else "ALREADY_IN_TRAINING_CORPUS")
    def test_interrupted_publication_recovers_in_new_process(self):
        for boundary in range(1,6):
            with self.subTest(boundary=boundary):
                root=Path(self.tmp.name)/f"run{boundary}"
                corpus=root/"corpus"
                corpus.mkdir(parents=True)
                train=corpus/"train.txt"
                manifest=corpus/"corpus_manifest.json"
                receipt=root/"receipt.json"
                train.write_text(self.train_text)
                (corpus/"holdout.txt").write_text("held-out baseline")
                baseline=copy.deepcopy(self.corpus)
                baseline["evaluation_contract_sha256"]="e"*64
                memory_admission.seal_corpus_inputs(baseline,train.read_bytes(),(corpus/"holdout.txt").read_bytes())
                manifest.write_text(json.dumps(baseline))
                for name,data in (("verify",self.verification),("packet",self.packet),("context",self.context)):
                    (root/f"{name}.json").write_text(json.dumps(data))
                args=["--registry",str(self.root),"--verification",str(root/"verify.json"),
                      "--packet",str(root/"packet.json"),"--context",str(root/"context.json"),
                      "--corpus-dir",str(corpus),"--run-id","12","--event","schedule",
                      "--output",str(receipt)]
                atomic=memory_admission._atomic
                unlink=Path.unlink
                count=0
                def interrupted_atomic(path,data):
                    nonlocal count
                    atomic(path,data)
                    count+=1
                    if count==boundary:
                        raise OSError("injected crash")
                def interrupted_unlink(path,*args,**kwargs):
                    result=unlink(path,*args,**kwargs)
                    if boundary==5 and path.name==memory_admission.JOURNAL:
                        raise OSError("injected crash")
                    return result
                with mock.patch.object(sys,"argv",["admit"]+args), \
                     mock.patch.object(memory_admission,"_atomic",side_effect=interrupted_atomic), \
                     mock.patch.object(Path,"unlink",interrupted_unlink), \
                     self.assertRaisesRegex(OSError,"injected crash"):
                    memory_admission.main()
                if boundary<5:
                    with self.assertRaisesRegex(ValueError,"MEMORY_PUBLICATION_INCOMPLETE"):
                        memory_admission.validate_training_publication(train,manifest,json.loads(manifest.read_text()))
                if boundary==1:
                    train.write_text("unrelated bytes")
                    rejected=subprocess.run([sys.executable,"-m","janus_model.memory_admission",*args],
                                            text=True,capture_output=True)
                    self.assertNotEqual(rejected.returncode,0)
                    self.assertIn("MEMORY_PUBLICATION_INCONSISTENT",rejected.stderr)
                    train.write_text(self.train_text)
                    other=args.copy()
                    other[other.index("--run-id")+1]="13"
                    rejected=subprocess.run([sys.executable,"-m","janus_model.memory_admission",*other],
                                            text=True,capture_output=True)
                    self.assertNotEqual(rejected.returncode,0)
                    self.assertIn("MEMORY_JOURNAL_REQUEST_MISMATCH",rejected.stderr)
                    (corpus/"holdout.txt").write_text("wrong holdout")
                    rejected=subprocess.run([sys.executable,"-m","janus_model.memory_admission",*args],
                                            text=True,capture_output=True)
                    self.assertNotEqual(rejected.returncode,0)
                    self.assertIn("CORPUS_INPUT_DIGEST_MISMATCH",rejected.stderr)
                    (corpus/"holdout.txt").write_text("held-out baseline")
                restored=Path(self.tmp.name)/f"restored{boundary}"
                shutil.copytree(root,restored)
                registry_copy=Path(self.tmp.name)/f"registry{boundary}"
                shutil.copytree(self.root,registry_copy)
                args=[str(registry_copy) if value==str(self.root)
                      else value.replace(str(root),str(restored)) for value in args]
                root=restored
                corpus=root/"corpus"
                train=corpus/"train.txt"
                manifest=corpus/"corpus_manifest.json"
                receipt=root/"receipt.json"
                result=subprocess.run([sys.executable,"-m","janus_model.memory_admission",*args],
                                      text=True,capture_output=True)
                self.assertEqual(result.returncode,0,result.stderr)
                committed=json.loads(manifest.read_text())
                memory_admission.validate_training_publication(train,manifest,committed)
                memory_admission.validate_corpus_inputs(train,corpus/"holdout.txt",manifest,committed)
                self.assertEqual(train.read_text().count("<JANUS_ADMITTED_PUBLIC_JSON "),1)
                self.assertEqual(committed["memory_publication"]["train_sha256"],raw_sha(train.read_bytes()))
                self.assertEqual(committed["memory_publication"]["receipt_sha256"],raw_sha(receipt.read_bytes()))
                self.assertFalse((corpus/memory_admission.JOURNAL).exists())
                altered=copy.deepcopy(committed)
                altered["source_digest"]="f"*64
                with self.assertRaisesRegex(ValueError,"MEMORY_PUBLICATION_INCONSISTENT"):
                    memory_admission.validate_training_publication(train,manifest,altered)
                original_receipt=receipt.read_bytes()
                receipt.unlink()
                with self.assertRaisesRegex(ValueError,"MEMORY_PUBLICATION_INCONSISTENT"):
                    memory_admission.validate_training_publication(train,manifest,committed)
                receipt.write_bytes(original_receipt)
                (corpus/"holdout.txt").write_text("changed")
                with self.assertRaisesRegex(ValueError,"CORPUS_INPUT_DIGEST_MISMATCH"):
                    memory_admission.validate_corpus_inputs(train,corpus/"holdout.txt",manifest,committed)
                with self.assertRaisesRegex(ValueError,"CORPUS_INPUT_PATH_MISMATCH"):
                    memory_admission.validate_corpus_inputs(train,train,manifest,committed)
                train.write_text(train.read_text()+"tampered")
                with self.assertRaisesRegex(ValueError,"MEMORY_PUBLICATION_INCONSISTENT"):
                    memory_admission.validate_training_publication(train,manifest,committed)
    def test_training_and_publication_locks_are_exclusive(self):
        with memory_admission.corpus_lock(self.root,shared=True):
            with self.assertRaises(BlockingIOError):
                with memory_admission.corpus_lock(self.root,shared=False):
                    pass
        with memory_admission.corpus_lock(self.root,shared=False):
            with self.assertRaises(BlockingIOError):
                with memory_admission.corpus_lock(self.root,shared=True):
                    pass
    def test_corpus_builder_refuses_incomplete_or_published_generation(self):
        output=Path(self.tmp.name)/"output"
        output.mkdir()
        manifest=output/"corpus_manifest.json"
        journal=output/memory_admission.JOURNAL
        journal.write_text("{}")
        with self.assertRaisesRegex(ValueError,"MEMORY_PUBLICATION_INCOMPLETE"):
            build_corpus(self.root,output)
        journal.unlink()
        for field in ("memory_v2_admission","memory_publication"):
            manifest.write_text(json.dumps({field:{}}))
            with self.assertRaisesRegex(ValueError,"MEMORY_CORPUS_REBUILD_REFUSED"):
                build_corpus(self.root,output)
        with memory_admission.corpus_lock(output,shared=True):
            with self.assertRaises(BlockingIOError):
                build_corpus(self.root,output)
    def test_interrupted_initial_build_blocks_training(self):
        for boundary in range(4):
            output=Path(self.tmp.name)/f"partial{boundary}"
            output.mkdir()
            (output/"train.txt").write_text("old train")
            (output/"holdout.txt").write_text("old holdout")
            (output/"corpus_manifest.json").write_text("{}")
            def interrupted(registry,dest,*args):
                for name in ("train.txt","holdout.txt","corpus_manifest.json")[:boundary]:
                    (dest/name).write_text("new")
                raise RuntimeError("crash")
            with mock.patch("janus_model.corpus._build_corpus",side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError,"crash"):
                    build_corpus(self.root,output)
            with self.assertRaisesRegex(ValueError,"CORPUS_PUBLICATION_INCOMPLETE"):
                memory_admission.validate_corpus_inputs(output/"train.txt",output/"holdout.txt",
                                                     output/"corpus_manifest.json",{})
            with self.assertRaisesRegex(ValueError,"CORPUS_PUBLICATION_INCOMPLETE"):
                build_corpus(self.root,output)
    def test_training_inputs_require_distinct_paths_and_contract(self):
        output=Path(self.tmp.name)/"inputs"
        output.mkdir()
        train=output/"train.txt"; holdout=output/"holdout.txt"; anchor=output/"anchor.txt"
        train.write_text("train"); holdout.write_text("holdout"); anchor.write_text("anchor")
        manifest_path=output/"corpus_manifest.json"
        manifest={"evaluation_contract_sha256":contract_identity(anchor)["contract_sha256"]}
        memory_admission.seal_corpus_inputs(manifest,train.read_bytes(),holdout.read_bytes())
        memory_admission.validate_training_inputs(train,holdout,anchor,manifest_path,manifest)
        for values in ((train,train,anchor),(train,holdout,train),(train,holdout,holdout)):
            with self.assertRaisesRegex(ValueError,"TRAIN_EVALUATION_PATH_ALIAS"):
                memory_admission.validate_training_inputs(*values,manifest_path,manifest)
        hardlink=output/"other.txt"
        hardlink.hardlink_to(train)
        with self.assertRaisesRegex(ValueError,"TRAIN_EVALUATION_PATH_ALIAS"):
            memory_admission.validate_training_inputs(train,holdout,hardlink,manifest_path,manifest)
        anchor.write_text("wrong anchor")
        with self.assertRaisesRegex(ValueError,"EVALUATION_CONTRACT_MISMATCH"):
            memory_admission.validate_training_inputs(train,holdout,anchor,manifest_path,manifest)
        anchor.write_text("anchor")
        modified=copy.deepcopy(manifest)
        modified["evaluation_contract_sha256"]="f"*64
        with self.assertRaisesRegex(ValueError,"CORPUS_INPUT_DIGEST_MISMATCH"):
            memory_admission.validate_training_inputs(train,holdout,anchor,manifest_path,modified)
    def test_completed_baseline_build_binds_both_streams(self):
        output=Path(self.tmp.name)/"complete"
        files=[]
        for holdout,size in ((False,60000),(True,12000)):
            for n in range(1000):
                raw=(str(n)+"x"*size).encode()
                if (int(raw_sha(raw)[:8],16)%10==0)==holdout:
                    break
            path=self.root/"data"/f"source{holdout}.txt"
            path.write_bytes(raw)
            files.append(path)
        keymaster={"contribution_sha256":"a"*64,"training_pack_sha256":"b"*64,"contributors":[]}
        with mock.patch("janus_model.corpus.iter_source_files",return_value=iter(files)), \
             mock.patch("janus_model.corpus._load_keymaster",return_value=("keymaster",keymaster)), \
             mock.patch("janus_model.corpus._load_frontier_memory",return_value=("frontier",{"training_pack_sha256":"c"*64})):
            manifest=build_corpus(self.root,output,keymaster_training_path=Path("key"),
                                  keymaster_manifest_path=Path("manifest"),
                                  frontier_training_path=Path("frontier"),frontier_manifest_path=Path("manifest"))
        memory_admission.validate_training_inputs(output/"train.txt",output/"holdout.txt",
            DEFAULT_ANCHOR,
            output/"corpus_manifest.json",manifest)
        registry_train=output/"registry_train.txt"
        memory_admission.validate_registry_train(registry_train,output/"corpus_manifest.json",manifest)
        registry_train.write_bytes(b"X"*registry_train.stat().st_size)
        with self.assertRaisesRegex(ValueError,"ATTRIBUTION_REGISTRY_TRAIN_MISMATCH"):
            memory_admission.validate_registry_train(registry_train,output/"corpus_manifest.json",manifest)
        self.assertFalse((output/memory_admission.BUILD_PENDING).exists())
    def test_dirty_eye_manifest_is_rejected(self):
        path=self.root/"EYE/training/EYE-META-REGISTRY-TRAINING-MANIFEST-v1.0.json"
        path.write_text('{"corpus_contract":{"excluded_generated_prefixes":[],"excluded_generated_exact_paths":[]}}')
        with self.assertRaisesRegex(ValueError,"SOURCE_GIT_BLOB_MISMATCH"):
            self.run_admit()
        from janus_model.corpus import load_eye_exclusions
        with self.assertRaisesRegex(ValueError,"SOURCE_GIT_BLOB_MISMATCH"):
            load_eye_exclusions(self.root)
    def test_missing_and_symlinked_eye_are_rejected(self):
        path=self.root/"EYE/training/EYE-META-REGISTRY-TRAINING-MANIFEST-v1.0.json"
        path.unlink()
        with self.assertRaisesRegex(ValueError,"SOURCE_SIZE_OR_MISSING_HOLD"):
            self.run_admit()
        path.symlink_to(self.root/self.path)
        with self.assertRaisesRegex(ValueError,"SOURCE_SYMLINK_HOLD"):
            self.run_admit()
    def test_origin_drift_or_context_tamper_fails_closed(self):
        self.verification["source_commit"]="f"*40
        with self.assertRaisesRegex(ValueError,"REGISTRY_GIT_COMMIT_DRIFT"):
            self.run_admit()
        self.verification["source_commit"]=self.commit
        self.context["graph"]["nodes"].append({"fake":True})
        with self.assertRaisesRegex(ValueError,"CONTEXT_SHA256_HOLD"):
            self.run_admit()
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
        with self.assertRaises(ValueError):
            choose_topic("not_a_run","schedule")
if __name__=="__main__":
    unittest.main()
