import copy
import hashlib
import pathlib
import subprocess
import tempfile
import unittest
from critic import BASELINE, EXAMS, seal
from incorruptible import (
    assess, assess_v2, canonical, replay_registry_seal, salted_commitment, shadow_plan,
)

class SignedExamTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.p=pathlib.Path(cls.tmp.name)
        subprocess.run(["openssl","genpkey","-algorithm","ED25519","-out",str(cls.p/"private")],check=True)
        subprocess.run(["openssl","pkey","-in",str(cls.p/"private"),"-pubout","-out",str(cls.p/"public")],check=True)
        cls.key=(cls.p/"public").read_bytes()
    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
    def setUp(self):
        bank=seal([format(i,"064x") for i in range(4)])
        cfg={"bank_sha256":bank,"compute_profile_sha256":"c"*64,
             "min_tasks":4,"min_correct_bps":7500,"min_gain_bps":2500}
        self.policy={"schema":"janus.ego.exam_policy.v1","custodian":"TEST_ONLY",
                     "key_sha256":hashlib.sha256(self.key).hexdigest(),
                     "exams":{e:dict(cfg) for e in EXAMS}}
        self.pin=seal(self.policy)
        self.receipt={"schema":"janus.ego.exam_receipt.v1","baseline":BASELINE,
             "policy_sha256":self.pin,"custodian":"TEST_ONLY","target":"a"*40,
             "predecessor":"b"*40,"exam":EXAMS[0],"bank_sha256":bank,
             "compute_profile_sha256":"c"*64,"external_llm":False,
             "rows":[{"id":format(i,"064x"),"before":i<2,"after":i<3,"control":i<2} for i in range(4)]}
    def sign(self):
        (self.p/"payload").write_bytes(canonical(self.receipt))
        subprocess.run(["openssl","pkeyutl","-sign","-inkey",str(self.p/"private"),
                        "-rawin","-in",str(self.p/"payload"),"-out",str(self.p/"sig")],check=True)
        return (self.p/"sig").read_bytes()
    def check(self,sig=None):
        return assess(self.receipt,self.sign() if sig is None else sig,self.key,
                      self.policy,self.pin,"a"*40,"b"*40)
    def v2_fixture(self):
        fingerprint=hashlib.sha256(self.key).hexdigest()
        separation={name:False for name in (
            "candidate_bank_read","candidate_answers_read","candidate_key_read",
            "trainer_bank_read","trainer_answers_read","trainer_key_read",
            "copilot_bank_read","copilot_answers_read","copilot_key_read",
            "scorer_candidate_writable","scorer_trainer_writable",
            "scorer_copilot_writable")}
        approval={"schema":"janus.ego.enrollment_approval.v1","approval_id":"fixture-approval",
            "custodian_id":"TEST_CUSTODIAN","approver":"TEST_OWNER","key_sha256":fingerprint,
            "scope":"JANUS_EGO_EXAM_V2","approved_at":"2026-01-01T00:00:00Z",
            "expires_at":2_000_000_000,"independence_attested":True,
            "access_control_sha256":"a"*64,"isolation_attestation_sha256":"b"*64,
            "separation":separation}
        approval_sha=seal(approval)
        enrollment={"schema":"janus.ego.custodian_enrollment.v1",
            "custodian_id":"TEST_CUSTODIAN","custodian_type":"INDEPENDENT_SERVICE",
            "key_sha256":fingerprint,"scope":"JANUS_EGO_EXAM_V2",
            "not_before":1_700_000_000,"expires_at":2_000_000_000,
            "approval_sha256":approval_sha,"status":"TEST_ONLY","test_fixture":True}
        commitments={name:{"commitment_sha256":format(i+1,"064x"),
            "salt_sha256":format(i+11,"064x")} for i,name in enumerate(
                ("task","prompt","answer","scorer","split"))}
        target="a"*40
        parent="b"*64
        nimb_ledger="c"*64
        exam=EXAMS[0]
        policy={"schema":"janus.ego.exam_policy.v2","custodian_id":"TEST_CUSTODIAN",
            "approval_sha256":approval_sha,"key_sha256":fingerprint,"target":target,
            "parent_checkpoint_sha256":parent,"nimb_ledger_sha256":nimb_ledger,
            "aifc_provenance_sha256":"6"*64,
            "enrollment_sha256":seal(enrollment),
            "exams":{lane:{"bank_version":"bank-test-v1",
                "bank_commitments_sha256":seal(commitments),
                "compute_profile_sha256":"d"*64,"min_tasks":4,
                "min_correct_bps":7500,"min_gain_bps":2500} for lane in EXAMS}}
        rows=[{"id":format(i+1,"064x"),"task_commitment_sha256":format(i+21,"064x"),
            "label_commitment_sha256":format(i+31,"064x"),"before":i<2,
            "after":i<3,"control":i<2} for i in range(4)]
        policy["exams"][exam]["rows_commitment_sha256"]=seal(sorted(
            [[row["id"],row["task_commitment_sha256"],row["label_commitment_sha256"]]
             for row in rows]))
        receipt={"schema":"janus.ego.exam_receipt.v2","baseline":BASELINE,
            "policy_sha256":seal(policy),"custodian_id":"TEST_CUSTODIAN",
            "evaluator_id":"TEST_CUSTODIAN","target":target,
            "parent_checkpoint_sha256":parent,"parent_tensor_sha256":"e"*64,
            "candidate_checkpoint_sha256":"f"*64,"candidate_tensor_sha256":"1"*64,
            "candidate_freeze":{"receipt_sha256":"2"*64,"target":target,
                "checkpoint_sha256":"f"*64,"tensor_sha256":"1"*64,
                "frozen_at":"2026-06-01T00:00:00Z"},
            "exam":exam,"exam_id":"abcdefab-cdef-4abc-8def-abcdefabcdef",
            "run_attempt":1,"bank_version":"bank-test-v1","commitments":commitments,
            "bank_registered_at":"2026-01-01T00:00:00Z",
            "training_started_at":"2026-02-01T00:00:00Z",
            "compute_profile_sha256":"d"*64,
            "challenge":{"release_sha256":"3"*64,"response_sha256":"4"*64,
                "released_at":"2026-06-02T00:00:00Z",
                "submitted_at":"2026-06-03T00:00:00Z",
                "labels_released_at":"2026-06-04T00:00:00Z"},
            "scoring_evidence_sha256":"5"*64,
            "labels":{"candidate_access":False,"trainer_access":False,
                "copilot_access":False,"inference_access":False},
            "overlap_count":0,"nimb_parent_sha256":parent,
            "nimb_ledger_sha256":nimb_ledger,"aifc_provenance_sha256":"6"*64,
            "rows":rows,"fixture_mode":"TEST_ONLY"}
        evidence={"candidate_freeze":copy.deepcopy(receipt["candidate_freeze"]),
            "release_sha256":"3"*64,"response_sha256":"4"*64,
            "scoring_evidence_sha256":"5"*64}
        return receipt,policy,enrollment,approval,target,parent,fingerprint,evidence
    def sign_v2(self,receipt):
        (self.p/"payload").write_bytes(canonical(receipt))
        subprocess.run(["openssl","pkeyutl","-sign","-inkey",str(self.p/"private"),
            "-rawin","-in",str(self.p/"payload"),"-out",str(self.p/"sig")],check=True)
        return (self.p/"sig").read_bytes()
    def check_v2(self,fixture=None,**kwargs):
        receipt,policy,enrollment,approval,target,parent,fingerprint,evidence=fixture or self.v2_fixture()
        values={"receipt":receipt,"signature":self.sign_v2(receipt),"key":self.key,
            "policy":policy,"pinned_policy_sha":seal(policy),"enrollment":enrollment,
            "approval":approval,"now":1_800_000_000,"target":target,"parent":parent,
            "seen_exam_runs":(),"pinned_replay_registry_sha256":replay_registry_seal(()),
            "expected_evidence":evidence,"pinned_evidence_sha256":seal(evidence),
            "test_only":True}
        values.update(kwargs)
        return assess_v2(**values)
    def test_signed_pass(self):
        r=self.check()
        self.assertEqual((r["verdict"],r["before"],r["after"],r["control"]),("PASS",2,3,2))
    def test_salted_commitment_is_domain_separated_and_canonical(self):
        first=salted_commitment("task",{"b":2,"a":1},b"x"*32)
        same=salted_commitment("task",{"a":1,"b":2},b"x"*32)
        other=salted_commitment("answer",{"a":1,"b":2},b"x"*32)
        self.assertEqual(first,same)
        self.assertNotEqual(first["commitment_sha256"],other["commitment_sha256"])
        self.assertNotIn("salt",first)
    def test_tamper_signature(self):
        sig=self.sign()
        self.receipt["rows"][3]["after"]=True
        with self.assertRaises(ValueError): self.check(sig)
    def test_wrong_target(self):
        self.receipt["target"]="f"*40
        with self.assertRaises(ValueError): self.check()
    def test_wrong_predecessor(self):
        self.receipt["predecessor"]="f"*40
        with self.assertRaises(ValueError): self.check()
    def test_policy_drift(self):
        self.policy["exams"][EXAMS[0]]["min_gain_bps"]=1
        with self.assertRaises(ValueError): self.check()
    def test_wrong_key(self):
        self.policy["key_sha256"]="0"*64
        self.pin=seal(self.policy)
        self.receipt["policy_sha256"]=self.pin
        with self.assertRaises(ValueError): self.check()
    def test_regression_despite_gain(self):
        self.receipt["rows"][0]["after"]=False
        self.receipt["rows"][3]["after"]=True
        r=self.check()
        self.assertEqual((r["verdict"],r["protected_losses"]),("FAIL",1))
    def test_equal_control(self):
        self.receipt["rows"][2]["control"]=True
        self.assertEqual(self.check()["verdict"],"FAIL")
    def test_duplicate_item(self):
        self.receipt["rows"][3]["id"]=self.receipt["rows"][0]["id"]
        with self.assertRaises(ValueError): self.check()
    def test_changed_item_membership(self):
        self.receipt["rows"][3]["id"]="e"*64
        with self.assertRaises(ValueError): self.check()
    def test_external_llm(self):
        self.receipt["external_llm"]=True
        with self.assertRaises(ValueError): self.check()
    def test_bank_mismatch(self):
        self.receipt["bank_sha256"]="d"*64
        with self.assertRaises(ValueError): self.check()
    def test_budget_and_debt(self):
        p=shadow_plan({EXAMS[0]:{"verdict":"FAIL"}},1)
        self.assertEqual((p["open_debt"],p["confirmed_failures"],p["unknown"]),(8,1,7))
        self.assertEqual(len(p["proposals"]),1)
        self.assertFalse(p["proposals"][0]["authority"])
        self.assertEqual(shadow_plan({},0)["proposals"],[])
    def test_no_tears_even_all_pass(self):
        p=shadow_plan({e:{"verdict":"PASS"} for e in EXAMS},8)
        self.assertEqual(p["ego_tears"],"LOCKED")
        self.assertIsNone(p["new_score"])
        self.assertIsNone(p["forecast"])
    def test_v2_test_fixture_is_never_a_pass(self):
        result=self.check_v2()
        self.assertEqual(result["verdict"],"TEST_ONLY")
        self.assertEqual(result["test_fixture_gate"],"TEST_ONLY_ACCEPTED")
        self.assertFalse(result["authority"])
        self.assertIsNone(result["new_score"])
        self.assertNotIn("PASS",result.values())
    def test_v2_rejects_task_commitment_tampering(self):
        fixture=self.v2_fixture()
        fixture[0]["commitments"]["task"]["commitment_sha256"]="9"*64
        with self.assertRaises(ValueError): self.check_v2(fixture)
        fixture=self.v2_fixture()
        fixture[0]["rows"][0]["label_commitment_sha256"]="9"*64
        with self.assertRaisesRegex(ValueError,"commitment mismatch"): self.check_v2(fixture)
    def test_v2_rejects_wrong_candidate_checkpoint(self):
        fixture=self.v2_fixture()
        fixture[0]["candidate_freeze"]["checkpoint_sha256"]="9"*64
        with self.assertRaises(ValueError): self.check_v2(fixture)
    def test_v2_rejects_replayed_exam_and_stale_enrollment(self):
        fixture=self.v2_fixture()
        receipt=fixture[0]
        with self.assertRaisesRegex(ValueError,"replayed"):
            seen={receipt["exam_id"]+":1"}
            self.check_v2(fixture,seen_exam_runs=seen,
                pinned_replay_registry_sha256=replay_registry_seal(seen))
        with self.assertRaisesRegex(ValueError,"replay registry pin"):
            self.check_v2(fixture,pinned_replay_registry_sha256="0"*64)
        with self.assertRaisesRegex(ValueError,"expired"):
            self.check_v2(fixture,now=2_000_000_001)
    def test_v2_rejects_test_enrollment_relabelled_as_live(self):
        fixture=self.v2_fixture()
        fixture[2]["status"]="ACTIVE"
        fixture[2]["test_fixture"]=False
        fixture[0]["fixture_mode"]="OWNER_APPROVED"
        with self.assertRaisesRegex(ValueError,"enrollment pin"):
            self.check_v2(fixture,test_only=False)
    def test_v2_rejects_noncanonical_uuid_replay(self):
        fixture=self.v2_fixture()
        identity=fixture[0]["exam_id"]+":1"
        fixture[0]["exam_id"]=fixture[0]["exam_id"].upper()
        with self.assertRaisesRegex(ValueError,"exam identity"):
            self.check_v2(fixture,seen_exam_runs=(identity,),
                          pinned_replay_registry_sha256=replay_registry_seal((identity,)))
    def test_v2_rejects_resigned_alternate_candidate_and_evidence(self):
        fixture=self.v2_fixture()
        fixture[0]["candidate_checkpoint_sha256"]="9"*64
        fixture[0]["candidate_freeze"]["checkpoint_sha256"]="9"*64
        with self.assertRaisesRegex(ValueError,"independent evidence pin"):
            self.check_v2(fixture)
        fixture=self.v2_fixture()
        fixture[0]["candidate_tensor_sha256"]="9"*64
        fixture[0]["candidate_freeze"]["tensor_sha256"]="9"*64
        with self.assertRaisesRegex(ValueError,"independent evidence pin"):
            self.check_v2(fixture)
        fixture=self.v2_fixture()
        fixture[0]["candidate_freeze"]["receipt_sha256"]="9"*64
        with self.assertRaisesRegex(ValueError,"independent evidence pin"):
            self.check_v2(fixture)
        for field in ("release_sha256","response_sha256"):
            fixture=self.v2_fixture()
            fixture[0]["challenge"][field]="9"*64
            with self.assertRaisesRegex(ValueError,"independent evidence pin"):
                self.check_v2(fixture)
        fixture=self.v2_fixture()
        fixture[0]["scoring_evidence_sha256"]="9"*64
        with self.assertRaisesRegex(ValueError,"independent evidence pin"):
            self.check_v2(fixture)
        with self.assertRaisesRegex(ValueError,"independent evidence pin"):
            self.check_v2(pinned_evidence_sha256="0"*64)
    def test_v2_live_structural_match_remains_hold(self):
        receipt,policy,enrollment,approval,target,parent,fingerprint,evidence=self.v2_fixture()
        enrollment["status"]="ACTIVE"
        enrollment["test_fixture"]=False
        policy["enrollment_sha256"]=seal(enrollment)
        receipt["policy_sha256"]=seal(policy)
        receipt["fixture_mode"]="OWNER_APPROVED"
        fixture=(receipt,policy,enrollment,approval,target,parent,fingerprint,evidence)
        result=self.check_v2(fixture,test_only=False)
        self.assertEqual(result["verdict"],"HOLD")
        self.assertFalse(result["authority"])
    def test_v2_requires_candidate_freeze_before_release(self):
        fixture=self.v2_fixture()
        fixture[0].pop("candidate_freeze")
        with self.assertRaises(ValueError): self.check_v2(fixture)
        fixture=self.v2_fixture()
        fixture[0]["challenge"]["released_at"]="2026-05-01T00:00:00Z"
        with self.assertRaisesRegex(ValueError,"order"): self.check_v2(fixture)
    def test_v2_rejects_early_label_disclosure(self):
        fixture=self.v2_fixture()
        fixture[0]["challenge"]["labels_released_at"]="2026-06-02T12:00:00Z"
        with self.assertRaisesRegex(ValueError,"order"): self.check_v2(fixture)
    def test_v2_rejects_future_exam_events(self):
        fixture=self.v2_fixture()
        with self.assertRaisesRegex(ValueError,"future"):
            self.check_v2(fixture,now=1_780_000_000)
    def test_v2_rejects_unknown_revoked_and_live_test_keys(self):
        fixture=self.v2_fixture()
        fixture[2]["key_sha256"]="0"*64
        fixture[1]["enrollment_sha256"]=seal(fixture[2])
        with self.assertRaises(ValueError): self.check_v2(fixture)
        fixture=self.v2_fixture()
        with self.assertRaisesRegex(ValueError,"revoked"):
            self.check_v2(fixture,revoked_fingerprints={fixture[6]})
        fixture=self.v2_fixture()
        with self.assertRaises(ValueError):
            self.check_v2(fixture,test_only=False)
    def test_v2_rejects_forged_approval_missing_policy_overlap_and_wrong_evaluator(self):
        fixture=self.v2_fixture()
        fixture[3]["approver"]="TEST_CUSTODIAN"
        with self.assertRaisesRegex(ValueError,"mismatched"): self.check_v2(fixture)
        fixture=self.v2_fixture()
        with self.assertRaisesRegex(ValueError,"policy"):
            self.check_v2(fixture,policy=None)
        fixture=self.v2_fixture()
        fixture[0]["overlap_count"]=1
        with self.assertRaisesRegex(ValueError,"overlap"): self.check_v2(fixture)
        fixture=self.v2_fixture()
        fixture[0]["evaluator_id"]="OTHER_EVALUATOR"
        with self.assertRaisesRegex(ValueError,"binding"): self.check_v2(fixture)
    def test_v2_insufficient_gains_and_protected_regression_reject(self):
        fixture=self.v2_fixture()
        for row in fixture[0]["rows"]:
            row["after"]=row["before"]
        self.assertEqual(self.check_v2(fixture)["test_fixture_gate"],"TEST_ONLY_REJECTED")
        fixture=self.v2_fixture()
        fixture[0]["rows"][0]["after"]=False
        fixture[0]["rows"][3]["after"]=True
        self.assertEqual(self.check_v2(fixture)["test_fixture_gate"],"TEST_ONLY_REJECTED")
