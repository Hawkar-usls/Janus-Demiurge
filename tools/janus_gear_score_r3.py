"""R3 full organ metrology ledger. Research profiles, not a live organism score.
Each metric has a pinned contract, unique ownership, unit, scope, and evidence.
Historical diagnostics are not admission or a common scale for heterogeneous organs."""
import copy,hashlib,json,math,sys,time,unittest
from pathlib import Path
from fractions import Fraction
from janus_model.gear_score_r2 import ALL_SLOTS
SLOTS=ALL_SLOTS+("FATHER","SON","SPIRIT","SOVEREIGN","FLANDERS_HOUSE","AI_QUEEN","SUPREME","AI_ACADEMY","DIGIT_ADD","DIGIT_SUB","WORLD_MODEL","SEMANTIC_CORTEX","LANGUAGE_FOUNDATION","JANUS_VOICE","OMNI","GENESIS","HELIOS","MARKET","COSMOS","ORION","EYE","TOPA","SMOTRYASHCHIY","FIRST_FOLLOWERS","HRAIN","APMA")
def sha(x,ascii=False):return hashlib.sha256(json.dumps(x,ensure_ascii=ascii,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def verify_hash(x):
    if not isinstance(x,str) or len(x)!=64 or any(c not in "0123456789abcdef" for c in x):raise ValueError("SHA")
def score(c,n,award=1000):
    if type(c)!=int or type(n)!=int or not 0<=c<=n or n<=0 or type(award)!=int or award<=0:raise ValueError("COUNTS")
    return Fraction(award*c,n)
def fmt(x):return {"exact":str(x),"display":round(float(x),2)}
def metric(id,owner,profile,partition,scope,kind="exact",award=1000):
    if owner not in SLOTS or not all(isinstance(x,str) and x for x in (id,profile,partition,scope)) or kind not in ("exact","legacy_r1") or type(award)!=int or award<=0:raise ValueError("CONTRACT")
    r=dict(id=id,owner=owner,profile=profile,partition=partition,scope=scope,kind=kind,award=award);r["suite"]=sha(r);return r
def catalog(entries):
    d={e["id"]:e for e in entries}
    if len(d)!=len(entries) or len({e["partition"] for e in entries})!=len(entries):raise ValueError("DUPLICATE_CREDIT")
    for e in entries:
        if e!=metric(**{k:v for k,v in e.items() if k!="suite"}):raise ValueError("CONTRACT_TAMPER")
    return {"schema":"janus.gs.r3.v1","slots":list(SLOTS),"entries":d,"sha256":sha({"slots":list(SLOTS),"entries":d})}
def observation(e,receipt,bundle,source,c=None,n=None,legacy=None,status="HISTORICAL",extra=None):
    verify_hash(receipt);verify_hash(bundle)
    if status not in ("HISTORICAL","REEXECUTED","REJECTED_CANDIDATE"):raise ValueError("STATUS")
    if not isinstance(source,dict) or not source:raise ValueError("SOURCE")
    if e["kind"]=="exact":s=score(c,n,e["award"])
    else:
        if c is not None or n is not None or not isinstance(legacy,str):raise ValueError("LEGACY")
        s=Fraction(legacy)
        if not 0<=s<=e["award"]:raise ValueError("LEGACY_RANGE")
    return {"metric":e["id"],"suite":e["suite"],"owner":e["owner"],"profile":e["profile"],"partition":e["partition"],"receipt":receipt,"bundle":bundle,"source":source,"correct":c,"total":n,"score":fmt(s),"status":status,"extra":extra or {}}
def dashboard(cat,rows):
    if cat!=catalog(list(cat["entries"].values())):raise ValueError("CATALOG_TAMPER")
    seen=set();slots={o:[] for o in SLOTS};profiles={}
    for r in rows:
        e=cat["entries"][r["metric"]]
        if r["suite"]!=e["suite"] or r["owner"]!=e["owner"] or r["profile"]!=e["profile"] or r["partition"]!=e["partition"]:raise ValueError("MISATTRIBUTION")
        if r["partition"] in seen:raise ValueError("DOUBLE_CREDIT")
        seen.add(r["partition"]);verify_hash(r["receipt"]);verify_hash(r["bundle"])
        if r["score"]!=fmt(score(r["correct"],r["total"],e["award"]) if e["kind"]=="exact" else Fraction(r["score"]["exact"])):raise ValueError("SCORE_TAMPER")
        slots[r["owner"]].append(r);profiles.setdefault(r["profile"],[]).append(r)
    # Same owner may have multiple noncomparable contracts. Expose score per
    # contract, never choose the highest or silently add separate profiles.
    return {"organs":{k:{"score":v[0]["score"] if len(v)==1 else None,"status":"MEASURED" if len(v)==1 else "MULTIPLE_PROFILES" if v else "UNMEASURED","metrics":[r["metric"] for r in v]} for k,v in slots.items()},"profiles":{k:{"metrics":[r["metric"] for r in v],"score":fmt(sum((Fraction(r["score"]["exact"]) for r in v),Fraction(0))) if k=="R2_RETAINED_ROUTER" and len({r["bundle"] for r in v})==1 and len(v)==3 else None} for k,v in profiles.items()},"measured_slots":sum(bool(v) for v in slots.values()),"registered_slots":len(slots),"live_total":None,"global_cap":None}
def compare(a,b,retention):
    if a["suite"]!=b["suite"] or a["partition"]!=b["partition"] or a["total"]!=b["total"]:raise ValueError("INCOMPARABLE")
    delta=Fraction(b["score"]["exact"])-Fraction(a["score"]["exact"])
    if type(retention.get("old_correct_lost"))!=int or type(retention.get("new_false_releases"))!=int or type(retention.get("old_false_releases"))!=int or min(retention.values())<0:raise ValueError("RETENTION")
    reasons=[]
    if delta<=0:reasons.append("NO_GAIN" if delta==0 else "REGRESSION")
    if retention["old_correct_lost"]:reasons.append("LOST_CORRECT")
    if retention["new_false_releases"]>retention["old_false_releases"]:reasons.append("FALSE_RELEASE_REGRESSION")
    return {"delta":fmt(delta),"allow_research_best":not reasons,"reasons":reasons}
class Rules(unittest.TestCase):
    def setUp(self):
        self.e=metric("test","INT","p","unique","authored");self.c=catalog([self.e]);self.a=observation(self.e,"a"*64,"b"*64,{"ref":"test"},3,4)
    def test_null(self):self.assertIsNone(dashboard(self.c,[])["organs"]["AURA"]["score"])
    def test_zero(self):self.assertEqual(dashboard(self.c,[observation(self.e,"a"*64,"b"*64,{"ref":"test"},0,4)])["organs"]["INT"]["score"]["display"],0)
    def test_duplicate(self):
        with self.assertRaises(ValueError):dashboard(self.c,[self.a,self.a])
    def test_alias(self):
        with self.assertRaises(ValueError):catalog([self.e,metric("second","AURA","p","unique","same")])
    def test_tamper(self):
        with self.assertRaises(ValueError):dashboard(self.c,[{**self.a,"owner":"AURA"}])
    def test_score_tamper(self):
        with self.assertRaises(ValueError):dashboard(self.c,[{**self.a,"score":{"exact":"1000","display":1000}}])
    def test_counts(self):
        with self.assertRaises(ValueError):score(5,4)
    def test_no_global(self):self.assertIsNone(dashboard(self.c,[self.a])["live_total"])
    def test_uncapped(self):self.assertEqual(score(1,1,25000),25000)
    def test_multisuite(self):
        e=metric("other","INT","q","other","different");c=catalog([self.e,e]);z=observation(e,"a"*64,"b"*64,{"ref":"test"},1,1)
        self.assertIsNone(dashboard(c,[self.a,z])["organs"]["INT"]["score"])
    def test_noncomparability(self):
        with self.assertRaises(ValueError):compare(self.a,{**self.a,"total":5},{"old_correct_lost":0,"new_false_releases":0,"old_false_releases":0})
    def test_regression(self):
        b=observation(self.e,"a"*64,"c"*64,{"ref":"test"},4,4)
        self.assertFalse(compare(self.a,b,{"old_correct_lost":1,"new_false_releases":0,"old_false_releases":0})["allow_research_best"])
    def test_false_release(self):
        b=observation(self.e,"a"*64,"c"*64,{"ref":"test"},4,4)
        self.assertFalse(compare(self.a,b,{"old_correct_lost":0,"new_false_releases":1,"old_false_releases":0})["allow_research_best"])
    def test_gain(self):
        b=observation(self.e,"a"*64,"c"*64,{"ref":"test"},4,4)
        self.assertTrue(compare(self.a,b,{"old_correct_lost":0,"new_false_releases":0,"old_false_releases":0})["allow_research_best"])
    def test_wrong_bundle(self):
        with self.assertRaises(ValueError):observation(self.e,"a"*64,"x",{"ref":"test"},1,1)
def main(root,archive,out):
    import torch
    from janus_model.checkpoint_admission import PROMOTED,preflight,sha256_file
    from janus_ai_academy_r2 import DigitCell,make_pairs,metric as arithmetic_metric
    from janus_ai_academy_r22 import subcompose
    from nimb_r2 import exam as nimb_exam, Journal
    from samurai_r52_selective_intelligence import workload,session
    root,archive,out=map(Path,(root,archive,out));out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    pin=preflight(PROMOTED);entries=[];rows=[];diagnostics={};sources={}
    def load(key,receipt):
        p=root/key/"report.json";d=json.loads(p.read_text());body={k:v for k,v in d.items() if k!="receipt_sha256"}
        assert d["receipt_sha256"]==receipt and receipt in (sha(body),sha(body,True)),key
        sources[key]={"receipt":receipt,"report_sha256":sha256_file(p),"source":"downloaded primary workflow artifact"}
        return d
    def archived(file,blob):
        p=archive/"data"/file;raw=p.read_bytes();assert hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()==blob
        sources[file]={"blob":blob,"source":"pinned archived record, primary log reviewed externally; not freshly run"};return json.loads(raw)
    def add(id,owner,profile,partition,scope,receipt,bundle,source,c=None,n=None,legacy=None,extra=None,status="HISTORICAL",award=1000):
        e=metric(id,owner,profile,partition,scope,"legacy_r1" if legacy is not None else "exact",award);entries.append(e);r=observation(e,receipt,bundle,source,c,n,legacy,status,extra);rows.append(r);return r
    r2=load("gear-r2","206c3e7b04fb581fa9dcba2a62139bfa8f6213187d123a5adf404a46ac00ba8e")
    for k,o,c,n in (("individual_numeric_r193b","INT",108,576),("joint_numeric_r193b","SYNC",93,192),("unsupported_malformed_r193b","IMM",84,84)):
        a=add(k,o,"R2_RETAINED_ROUTER","r193b:"+k,"retained R19.3b diagnostic partition, not full organ",r2["receipt_sha256"],r2["best"]["bundle"],sources["gear-r2"],c,n)
        assert a["score"]==r2["best"]["capabilities"][k]
    for k,o,profile in (("native","ESSENCE","R1_NATIVE"),("version_metadata","VERSION_MEMORY","R194_METADATA")):
        r=r2["separate_profiles"][k];v=r["organs"][o]["score"]
        if k=="native":a=add("native_language_r1",o,profile,"legacy-native-r1","legacy anchor/competency score, not general intelligence",r2["receipt_sha256"],r["bundle"],sources["gear-r2"],legacy=v["exact"],award=10000)
        else:a=add("version_metadata_r194",o,profile,"r194-metadata","version metadata adapter QA only",r2["receipt_sha256"],r["bundle"],sources["gear-r2"],120,120)
        assert a["score"]==v
    diagnostics["r2_rejected"]={"best":r2["best"]["total"],"candidate":r2["candidate"]["total"],"veto":r2["decision"]["reasons"]}
    a2=load("academy-r2","6c0a111c0320582e1799c23b7ce2aed2aff6be4dee9b487dc09ea2f5e866bae6")
    a22=load("academy-r22","296ce64bfc3f0f14f7573c1560007f5ac034bf7d2af223218beaa11a782af5df")
    a23=load("academy-r23","32fbb2b3bfbfd748cad4792b3e0e48ab47742a58ed9a1817f2b3266e94866049")
    a24=load("academy-r24","4735cf0a5b7ddcd2d64ff0f1be2bfe45b6618360702f24d130c6986078b65687")
    a25=load("academy-r25","e3ad32cbe80f9051787cd8a4fcc1f13196da36eaa47be3fa78b99ef1e7634610")
    a27=load("language-r27","967914a195fbffc6d7d105da881a2dd9e36d41c6c9f6e3ea5942b027b78dde1a")
    queen=load("ai-queen","958618fe7c3e4ded8bdafe427137addec168f0ae391a97729182e049391e3dbd")
    sup=load("supreme-r3","971cdf6d14236d2fcb2fb1010cfc5b897955738861fcb5184963ddf7ee026a71")
    assert all(d["checkpoint"]==pin for d in (a2,a22,a23,a24,a25,a27,queen,sup))
    add("academy_full_courses","AI_ACADEMY","ACADEMY_CURRICULUM","academy-course-completion","full courses completed, not lab passes",a2["receipt_sha256"],pin,sources["academy-r2"],a2["full_courses_completed"],a2["catalog_courses"],extra={"practical_labs":a2["passed_practical_labs"]})
    # Fresh re-execution of two acquired skill weights; no repeated retention credit.
    def cell(path,h):
        assert sha256_file(path)==h;m=DigitCell();m.load_state_dict(torch.load(path,weights_only=True)["state"]);return m.eval()
    ash="135c569830392ab1c0a12ddc5db13171c1b3b174ae4e865d6a62837e87995ce2";ssh=a22["subtraction"]["sha256"]
    am=cell(root/"academy-r2"/"learned_digit_cell.pt",ash);sm=cell(root/"academy-r22"/"subtraction.pt",ssh)
    ap=make_pairs(901,512,4,8)+[(10**k-1,i) for k in range(4,10) for i in range(1,17)]
    sp=[tuple(sorted(p,reverse=True)) for p in make_pairs(902,512,4,8)]+[(10**k,i) for k in range(4,10) for i in range(1,17)]
    t=time.process_time();ar=arithmetic_metric(am,ap);acpu=time.process_time()-t;t=time.process_time();sv=subcompose(sm,sp);scpu=time.process_time()-t;sr=sum(v==a-b for v,(a,b) in zip(sv,sp))
    for o,h,c,ps,cpu in (("DIGIT_ADD",ash,ar["correct"],ap,acpu),("DIGIT_SUB",ssh,sr,sp,scpu)):
        ev={"weight":h,"pairs":ps,"correct":c,"n":len(ps),"cpu_seconds":cpu};ev["receipt"]=sha(ev);(out/(o+".json")).write_text(json.dumps(ev,indent=2))
        add(o.lower(),o,"ACADEMY_SKILL_REEXECUTION",o+":seed901-902","fresh generated whole-number pairs; all digit primitives previously trained",ev["receipt"],h,{"artifact_file":o+".json"},c,len(ps),status="REEXECUTED",extra={"cpu_seconds":cpu,"correct_per_cpu_second":c/cpu})
    # Explicitly separate oracle execution from learned extraction and language generation.
    z=a24["results"]["structured_graph"];add("world_graph_execution","WORLD_MODEL","R24_ORACLE_GRAPH","r24:oracle_graph","gold graph input, deterministic execution with learned cells",a24["receipt_sha256"],pin,sources["academy-r24"],z["correct"],z["n"])
    z=a25["results"]["selected"];add("semantic_graph_positive","SEMANTIC_CORTEX","R25_RAW_LANGUAGE","r25:positive_raw_graph","selected neural graph builder, valid prompts only; rejected",a25["receipt_sha256"],a25["weights"][a25["chosen"]["model"]],sources["academy-r25"],z["graph_exact_positive"],z["positive"],status="REJECTED_CANDIDATE",extra={"keyword_positive":a25["results"]["lexical"]["positive_correct"]})
    z=a23["aura"];add("bounded_phrase_decoder","AURA","R23_PHRASE","r23:phrase_after_correct_operation","8 learned phrases with deterministic number slot; conditional, not free speech",a23["receipt_sha256"],z["sha256"],sources["academy-r23"],z["correct"],z["n"])
    z=a27["results"][a27["chosen"]];add("grounded_qa","LANGUAGE_FOUNDATION","R27_QA","r27:heldout_qa","rejected QA candidate; normalized exact, prefix may omit answer",a27["receipt_sha256"],a27["weights"][a27["chosen"]],sources["language-r27"],z["exact"],z["n"],status="REJECTED_CANDIDATE",extra={"f1":z["f1"],"answer_coverage":sum(x["exam_covered"] for x in a27["provenance"].values()),"anchor_bpb":a27["anchor_bpb"][a27["chosen"]]})
    z=a27["general_monitor"][a27["chosen"]];add("free_no_context","LING","R27_GENERAL","r27:no_context_general","12 prior monitoring questions, not full conversation; rejected candidate",a27["receipt_sha256"],a27["weights"][a27["chosen"]],sources["language-r27"],z["exact"],z["n"],status="REJECTED_CANDIDATE")
    diagnostics["language_retention"]={"anchor_bpb":a27["anchor_bpb"],"qa_parent":a27["results"]["parent"]["exact"],"qa_selected":a27["results"][a27["chosen"]]["exact"],"qa_shuffled":a27["mismatched_context"]["exact"],"gate":a27["research_gate"]}
    n=next(x for x in queen["results"] if x["name"]=="JANUS Native")
    add("ai_queen_native","AI_QUEEN","AI_QUEEN_R1","aiqueen:96_monitor","96 common forced-choice items, not official/world rank",queen["receipt_sha256"],pin,sources["ai-queen"],n["correct_norm"],n["n"],extra={"cpu_seconds":n["cpu_seconds"],"parameters":n["parameters"]})
    f=sup["results"]["fresh"];add("supreme_fresh","SUPREME","SUPREME_R3","supreme:fresh192","rejected semantic fusion candidate on 192 fresh public items",sup["receipt_sha256"],sha({"receipt":sup["receipt_sha256"],"arm":"fusion"}),sources["supreme-r3"],f["fusion"]["correct"],f["fusion"]["n"],status="REJECTED_CANDIDATE",extra={"baseline_correct":f["native"]["correct"],"answer_only":f["answer_only"]["correct"],"lost":f["retention"]["lost"]})
    diagnostics["flanders_house"]={"benchmark_protocol":"same 96-item pilot","native_score":n["score"],"model_results":[{k:x[k] for k in ("name","correct_norm","n","cpu_seconds","parameters")} for x in queen["results"]],"scope":"performance of compared models, not a score of Flanders monitoring reliability; no duplicate credit"}
    # Primary logs for these two archived OMNI reports were inspected in the
    # initiating audit. Recompute record hash, not a fabricated native receipt.
    tr=archived("JANUS-OMNI-R52J-NIMB-COGNITIVE-EXCHANGE-IMMUNITY-RESULT-2026-12-04.json","cdf7fbd7069cabc2af7939137f9cfd63754c2516")
    ta=archived("JANUS-OMNI-R52J-NATIVE-TACHYON-RESULT-2026-12-04.json","eafa1589e87d38da6d63dd1f178245d43dfcf5c7")
    ts={"repo":"Hawkar-usls/-Terminal-for-Janus","run":tr["run"],"job":tr["job"],"archive_blob":sources["JANUS-OMNI-R52J-NIMB-COGNITIVE-EXCHANGE-IMMUNITY-RESULT-2026-12-04.json"]["blob"]}
    add("trinity_synthesis","TRINITY","OMNI_PEER_EXCHANGE","omni:three_synthesis_groups","protected GENERAL synthesis on 3 authored groups; not native live",sha(tr),sha({"head":tr["head"]}),ts,tr["actual_report"]["protected_fact_correct"],len(tr["actual_report"]["cases"]),status="REJECTED_CANDIDATE",extra={"raw_initial":5,"raw_reply":2,"protected_source_fields":6})
    z=ta["primary"];assert z["each_encoding"]["tachyon"]["predictions"]==0
    add("tachyon_face_forecast","TACHYON","OMNI_FACE_FORECAST","omni:40_face_positions","coverage-inclusive success, abstentions count as no forecast; conditional accuracy undefined",sha(ta),sha({"head":ta["head"]}),{"repo":"Hawkar-usls/-Terminal-for-Janus","run":ta["run"],"job":ta["job"]},0,z["face_and_frozen_response_positions"],extra={"coverage":0,"conditional_accuracy":None,"persistence_exact":5,"mode_exact":11,"encodings_not_multiplied":8})
    # Reexecute original NIMB structural reference; exclude its synthetic forecast checks.
    nimb=nimb_exam();checks={k:v for k,v in nimb["checks"].items() if k not in ("forecast_vs_random_synthetic","oracle_bound")}
    ne={"checks":checks,"source":"pinned NIMB R2 reference","scope":"local SQLite structural simulation, not cross-host or cognitive memory"};ne["receipt"]=sha(ne);(out/"nimb.json").write_text(json.dumps(ne,indent=2))
    add("nimb_journal","NIMB","NIMB_STRUCTURAL","nimb:local-journal-checks","original local SQLite reference invariants, not learned knowledge",ne["receipt"],sha({"blob":"b82ce52d9f38ec6c94a54f93c7a1d9e833627372"}),{"artifact_file":"nimb.json"},sum(checks.values()),len(checks),status="REEXECUTED")
    # Reexecute SAMURAI policy on fresh seed, report exact output parity and cost.
    ts=time.process_time();work=list(workload(903,120));scan=[session(f,b,"scan")[0] for f,b in work];scan_cpu=time.process_time()-ts
    ts=time.process_time();adapt=[session(f,b,"adaptive")[0] for f,b in work];adapt_cpu=time.process_time()-ts
    same=sum(a==b for a,b in zip(scan,adapt));se={"snapshots":len(work),"same":same,"scan_cpu":scan_cpu,"adaptive_cpu":adapt_cpu,"scope":"authored symbolic fixture; scan time includes fixture generation; timing not matched, no speed credit"};se["receipt"]=sha(se);(out/"samurai.json").write_text(json.dumps(se,indent=2))
    add("samurai_symbolic_parity","SAMURAI","SAMURAI_POLICY","samurai:seed903:120","exact output parity with reference scan, not neural wisdom",se["receipt"],sha({"blob":"081b031c57c649201277b8aea6012a7b58609e89"}),{"artifact_file":"samurai.json"},same,len(work),status="REEXECUTED")
    cat=catalog(entries);dash=dashboard(cat,rows)
    tests=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Rules));assert tests.wasSuccessful()
    assert sha256_file(PROMOTED)==pin
    report={"schema":"janus.gs.r3.exam.v1","checkpoint":pin,"catalog":cat,"observations":rows,"dashboard":dash,"diagnostics":diagnostics,"sources":sources,"tests":tests.testsRun,"production_changed":False,"scope":"Unified research measurement inventory, not a live full-organism score. Provisional 1000 award per bounded exact suite; inherited R1 scale preserved. Some metrics are engineering/diagnostic, some rejected candidates, some archived aggregate logs. No scores for unmeasured organs, no global total or rankings across unlike contracts. No double counting repeated retention/overlapping proxy metrics. Hashes ensure identity not authenticity or blind independence. No live observer or automatic ingestion; catalog revision required for new capabilities."}
    report["receipt_sha256"]=sha(report);(out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("GEAR_R3 "+json.dumps({k:v for k,v in report.items() if k not in ("catalog","sources")},ensure_ascii=False,sort_keys=True),flush=True)
if __name__=="__main__":main(*sys.argv[1:])
