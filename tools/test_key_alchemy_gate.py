import unittest,copy
from key_alchemy_gate import preflight
def fixture():
    c={"schema":"janus.key.acquisition_candidate.v1","capability_id":"fixture.skill","kind":"learned_capability","paid_commitment":False,"external_calls_during_exam":0,"overlap_count":0,"exam_n":100,"direction":"higher","baseline":0.4,"candidate":0.8,"restored":0.79,"minimum_gain":0.1,"max_retention_loss":0.02,"regression_max_loss":0.01,"regression_tolerance":0.02,"costs":{"api_credits":5,"runner_seconds":100,"elapsed_seconds":120,"paid_usd":0}}
    for k in ("terms_verified","owner_consent_or_not_required","source_disconnected","checkpoint_restored","independent_exam_declared","native_weights_changed","regression_exam_complete"):c[k]=True
    for i,k in enumerate(("precommit_sha256","train_manifest_sha256","exam_manifest_sha256","baseline_weights_sha256","candidate_weights_sha256","exam_receipt_sha256","regression_receipt_sha256"),1):c[k]=str(i)*64
    c["restored_weights_sha256"]=c["candidate_weights_sha256"]
    return c
class Gate(unittest.TestCase):
    def reject(self,key,value,reason):
        c=fixture();c[key]=value;r=preflight(c);self.assertEqual(r["status"],"HOLD");self.assertIn(reason,r["reasons"]);self.assertFalse(r["promotion"])
    def test_positive_never_promotes(self):
        r=preflight(fixture());self.assertEqual(r["status"],"REVIEW_ELIGIBLE_NOT_ADMITTED");self.assertFalse(r["promotion"]);self.assertIsNone(r["gs_delta"]);self.assertIsNone(r["eta"])
    def test_integration(self):self.reject("kind","mcp_connected","NOT_LEARNED_CAPABILITY")
    def test_duplicate(self):self.assertIn("DUPLICATE_CAPABILITY",preflight(fixture(),["fixture.skill"])["reasons"])
    def test_paid(self):self.reject("paid_commitment",True,"PAID_OR_UNKNOWN")
    def test_cost(self):self.reject("costs",{},"COST_UNKNOWN")
    def test_external(self):self.reject("external_calls_during_exam",1,"EXTERNAL_ASSISTANCE")
    def test_disconnected(self):self.reject("source_disconnected",False,"SOURCE_DISCONNECTED")
    def test_leak(self):self.reject("overlap_count",1,"DATA_OVERLAP_OR_UNKNOWN")
    def test_same_manifest(self):self.reject("exam_manifest_sha256","2"*64,"DATA_OVERLAP_OR_UNKNOWN")
    def test_unchanged(self):self.reject("candidate_weights_sha256","4"*64,"UNCHANGED_WEIGHTS")
    def test_checkpoint(self):self.reject("restored_weights_sha256","8"*64,"CHECKPOINT_MISMATCH")
    def test_regression(self):self.reject("regression_max_loss",0.2,"REGRESSION")
    def test_retention(self):self.reject("restored",0.3,"RETENTION_FAILED")
    def test_small(self):self.reject("exam_n",5,"INSUFFICIENT_EXAM")
    def test_nan(self):self.reject("candidate",float("nan"),"INVALID_METRICS")
    def test_no_gain(self):self.reject("candidate",0.41,"NO_REQUIRED_GAIN")
    def test_lower(self):
        c=fixture();c.update(direction="lower",baseline=0.8,candidate=0.4,restored=0.41);self.assertEqual(preflight(c)["status"],"REVIEW_ELIGIBLE_NOT_ADMITTED")
    def test_missing_receipt(self):self.reject("exam_receipt_sha256",None,"EXAM_RECEIPT_SHA256")
if __name__=="__main__":unittest.main()
