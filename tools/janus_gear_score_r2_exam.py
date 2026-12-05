"""R2 retrospective exam, pinned actual archived measurements; no deployment."""
import copy,json,sys,unittest,hashlib
from pathlib import Path
from janus_model.gear_score_r2 import *
PIN="1cef479768ee4f0eaf24748b04fe5eb134dd2e1e"
def exact(suite,receipt,measurement,correct,total):
    return dict(kind="exact",suite=suite,receipt=receipt,measurement=measurement,correct=correct,total=total)
def make_entry(i,o,award=1000):
    return dict(id=i,organ=o,suite=sha({"reviewed_suite":i,"version":1}),award=award,kind="exact")
def profile(c,bundle,rows):
    return dict(bundle=bundle,catalog_sha256=c["sha256"],measurements=rows)
def retained(a,b,lost=0,old_false=0,new_false=0):
    return dict(receipt="e"*64,old_bundle=a["bundle"],new_bundle=b["bundle"],old_correct_lost=lost,false_releases_old=old_false,false_releases_new=new_false)
class Rules(unittest.TestCase):
    def setUp(self):
        self.entries=[make_entry("a","INT"),make_entry("b","LING")]
        self.c=make_catalog(self.entries);self.a=profile(self.c,"a"*64,{"a":exact(self.entries[0]["suite"],"c"*64,"a",1,2)})
    def candidate(self,n=2):
        b=copy.deepcopy(self.a);b["bundle"]="b"*64;b["measurements"]["a"]["correct"]=n;return b
    def test_growth(self):
        b=self.candidate();self.assertTrue(compare(self.c,self.a,b,retained(self.a,b))["allow"])
    def test_regression(self):
        b=self.candidate(0);self.assertFalse(compare(self.c,self.a,b,retained(self.a,b))["allow"])
    def test_false_release(self):
        b=self.candidate();self.assertFalse(compare(self.c,self.a,b,retained(self.a,b,new_false=1))["allow"])
    def test_old_item(self):
        b=self.candidate();self.assertFalse(compare(self.c,self.a,b,retained(self.a,b,lost=1))["allow"])
    def test_missing(self):
        b=self.candidate();b["measurements"]={};self.assertFalse(compare(self.c,self.a,b,retained(self.a,b))["allow"])
    def test_tie(self):
        b=self.candidate(1);self.assertFalse(compare(self.c,self.a,b,retained(self.a,b))["allow"])
    def test_denominator(self):
        b=self.candidate();b["measurements"]["a"]["total"]=3;self.assertFalse(compare(self.c,self.a,b,retained(self.a,b))["allow"])
    def test_duplicate(self):
        b=self.candidate();b["measurements"]["b"]=exact(self.entries[1]["suite"],"c"*64,"a",2,2)
        with self.assertRaises(ValueError):grade(self.c,b)
    def test_unreviewed(self):
        b=self.candidate();b["measurements"]["invented"]=b["measurements"]["a"]
        with self.assertRaises(ValueError):grade(self.c,b)
    def test_concrete_organ(self):
        e=make_entry("new_nimb_skill","NIMB");c=make_catalog([e]);p=profile(c,"a"*64,{e["id"]:exact(e["suite"],"c"*64,"nimb",1,1)})
        self.assertEqual(grade(c,p)["organs"]["NIMB"]["score"]["display"],1000)
    def test_unknown(self):self.assertIsNone(grade(self.c,self.a)["organs"]["PRE"]["score"])
    def test_no_cap(self):
        entries=[make_entry("cap"+str(i),"INT") for i in range(25)];c=make_catalog(entries)
        p=profile(c,"a"*64,{e["id"]:exact(e["suite"],"c"*64,e["id"],1,1) for e in entries})
        self.assertEqual(grade(c,p)["total"]["display"],25000)
    def test_reject_and_keep(self):
        b=self.candidate(0);s,e=transition(self.c,initial(self.c,self.a),b,retained(self.a,b));self.assertEqual(s["best"],self.a);self.assertEqual(len(s["events"]),1)
    def test_replay(self):
        b=self.candidate();s,_=transition(self.c,initial(self.c,self.a),b,retained(self.a,b))
        with self.assertRaises(ValueError):transition(self.c,s,b,retained(b,b))
    def test_compensation(self):
        b=self.candidate(0);b["measurements"]["b"]=exact(self.entries[1]["suite"],"d"*64,"b",1,1)
        d=compare(self.c,self.a,b,retained(self.a,b));self.assertGreater(d["delta"]["display"],0);self.assertFalse(d["allow"])
def main(path,out):
    raw=Path(path).read_bytes();assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==PIN
    d=json.loads(raw);g=d["gear_score_r1"]["result"];r=d["golem_r193"]["router_recovery"]["result"];v=d["golem_r194"]["result"];vr=v["version_packet"]["record"]
    assert g["receipt_sha256"]=="522483a9e994a4b16d81d8fa50d422a118c6583e3bb18ecdeaf0331dbf4feaf9"
    assert r["receipt_sha256"]=="9002a26122a72b201830d770e418eae6aef65f2d99d788f1b55fb62fb951370b"
    assert v["receipt_sha256"]=="06eb1248bad553ec901b74a803f49cab590e25113f38f4db470ecabf969f4d84"
    assert vr["parent"]==r["prior_router_sha256"] and vr["candidate"]==r["new_router_sha256"]
    suite=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Rules));assert suite.wasSuccessful()
    # Disjoint partitions of one archived system exam, not scores for each
    # underlying model invocation. No duplicate credit for renderer fidelity.
    e=[make_entry("individual_numeric_r193b","INT"),make_entry("joint_numeric_r193b","SYNC"),make_entry("unsupported_malformed_r193b","IMM")]
    c=make_catalog(e)
    def rows(name):
        x=r["results"][name];m=x["exam"]["per_mode"];assert sum(t["correct"] for t in m.values())==x["exam"]["correct"]
        vals=[(sum(m[k]["correct"] for k in ("relation","equality","parity")),576),(m["joint"]["correct"],192),(x["negative"]["correct"],84)]
        return {en["id"]:exact(en["suite"],r["receipt_sha256"],r["receipt_sha256"]+":"+en["id"],a,b) for en,(a,b) in zip(e,vals)}
    a=profile(c,vr["parent"],rows("original_router"));b=profile(c,vr["candidate"],rows("expanded_router"))
    ret=retained(a,b,vr["old_lost"],vr["old_false"],vr["new_false"]);ret["receipt"]=v["receipt_sha256"]
    state,event=transition(c,initial(c,a),b,ret);assert not event["decision"]["allow"] and state["best"]==a
    # Separate scorecards: not summed across incompatible research executions.
    native_entry=dict(id="native_language_r1",organ="ESSENCE",suite=g["parent"]["contract_sha256"],award=10000,kind="native_r1")
    nc=make_catalog([native_entry]);np=profile(nc,g["parent_checkpoint"],{native_entry["id"]:dict(kind="native_r1",suite=native_entry["suite"],receipt=g["receipt_sha256"],measurement="native_r1",record=g["parent"])})
    ver=v["arms"]["version_adapter"];ve=make_entry("version_metadata_qa_r194","VERSION_MEMORY");vc=make_catalog([ve])
    vp=profile(vc,sha(ver["modules"]),{ve["id"]:exact(ve["suite"],v["receipt_sha256"],"version_metadata_qa_r194",ver["exam1"]["correct"]+ver["exam2"]["correct"],ver["exam1"]["n"]+ver["exam2"]["n"])})
    report={"schema":"janus.gear_score.r2.exam.v1","tests":suite.testsRun,"registry_blob":PIN,"catalog":c,"best":event["decision"]["best"],"candidate":event["decision"]["candidate"],"decision":event["decision"],"retained_best_bundle":state["best"]["bundle"],"ledger":state,"separate_profiles":{"native":grade(nc,np),"version_metadata":grade(vc,vp)},"no_global_cap":True,"production_changed":False,"limits":"Retrospective pinned aggregate receipts; partition identity is authored and not independent re-execution. Award weights provisional. Numeric system scores are INT/SYNC/IMM diagnostic proxies, not all organ functions; SYNC does not establish Trinity coordination. Separate native and version QA profiles cannot be summed into live total. Missing organs unmeasured, not zero. Catalog growth requires reviewed disjoint suite identity and matched re-evaluation; hashes alone do not authenticate evidence. No production admission."}
    report["receipt_sha256"]=sha(report);out=Path(out);out.mkdir(parents=True,exist_ok=True);(out/"report.json").write_text(json.dumps(report,indent=2));print("GEAR_R2 "+json.dumps({k:v for k,v in report.items() if k!="ledger"},sort_keys=True))
if __name__=="__main__":main(*sys.argv[1:])
