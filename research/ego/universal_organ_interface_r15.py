"""R1.5 local universal organ contract: fixed typed calls, actual reference
implementations, honest HOLD for unavailable interfaces. No provider dispatch,
automatic merges, arbitrary command execution or native admission."""
import argparse,collections,copy,hashlib,importlib.util,json,os,pathlib,re,sys,time,subprocess
from datetime import datetime,timezone

def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def digest(x):return hashlib.sha256(canonical(x)).hexdigest()
def filehash(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def blob(p):
    b=p.read_bytes();return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
def read(p):return json.loads(p.read_text(encoding="utf8"))
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
def load(name,root,path,expected=None):
    f=root/path
    if expected and blob(f)!=expected:raise ValueError("source blob mismatch")
    # Different pinned repositories may use the same top-level tools package.
    # Bind imports to this checkout and keep each module's resolved globals.
    saved={k:v for k,v in sys.modules.items() if k=="tools" or k.startswith("tools.")}
    for k in saved:sys.modules.pop(k)
    old=list(sys.path);sys.path[:0]=[str(root.resolve()),str((root/"tools").resolve())]
    try:
        spec=importlib.util.spec_from_file_location(name,f);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
    finally:
        sys.path[:]=old
        for k in list(sys.modules):
            if k=="tools" or k.startswith("tools."):sys.modules.pop(k)
        sys.modules.update(saved)

class Federation:
    def __init__(self,slots,out,root):
        self.slots=slots;self.out=out;self.handlers={};self.errors={};self.guard=None;self.receipts=[];self.root=root;self.last=root;self.seen=set()
        self.run=int(os.environ["GITHUB_RUN_ID"]);self.attempt=int(os.environ["GITHUB_RUN_ATTEMPT"]);self.commit=os.environ["GITHUB_SHA"]
    def register(self,organ,operation,root,path,expected,fn,scope):
        assert organ in self.slots and organ not in self.handlers
        p=root/path
        if expected and blob(p)!=expected:raise ValueError("source pin")
        self.handlers[organ]=(operation,fn,{"checkout":root.name,"source_commit":subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip(),"path":path,"blob":blob(p),"sha256":filehash(p),"scope":scope})
    def call(self,request):
        # Only fixed operations; callers cannot pass executable code, file paths,
        # provider identifiers or arbitrary keyword arguments.
        if not isinstance(request,dict) or set(request)!={"organ","operation","request_id"}:raise ValueError("request schema")
        org,op,rid=(request[k] for k in ("organ","operation","request_id"))
        if not all(isinstance(x,str) for x in (org,op,rid)) or not re.fullmatch(r"[a-zA-Z0-9_.:-]{1,100}",rid):raise ValueError("request id")
        if rid in self.seen:raise ValueError("replayed request")
        self.seen.add(rid);h=self.handlers.get(org)
        result=None;source=None;duration=0;guard_receipt=None
        if self.guard is not None:
            eligible=h is not None and org in self.slots and op==h[0]
            atom=(rid,"operation","allowlisted");policy=(rid,"authority","local_only")
            facts=((atom,eligible,"synthetic"),(policy,True,"synthetic"))
            verdict,_=self.guard.session(facts,((atom,policy),),"adaptive")
            conflict,_=self.guard.session(facts+((atom,not eligible,"synthetic"),),((atom,policy),),"adaptive")
            assert conflict[0]=="UNKNOWN"
            guard_receipt={"verdict":verdict,"conflict":conflict,"permit":verdict==["TRUE","TRUE"]}
        if org not in self.slots:status="HOLD_UNKNOWN_ORGAN"
        elif h is None:status="HOLD_NO_ADAPTER"
        elif op!=h[0]:status="HOLD_OPERATION_NOT_ALLOWED"
        elif guard_receipt is None or not guard_receipt["permit"]:status="HOLD_SAMURAI"
        else:
            source=h[2];t=time.monotonic_ns()
            try:
                result=h[1]();canonical(result);status="EXECUTED_LOCAL_REFERENCE"
            except Exception as e:
                status="HOLD_ADAPTER_ERROR";result={"error":type(e).__name__,"detail":str(e)[:240]}
            duration=(time.monotonic_ns()-t)//1000000
        rec={"schema":"janus.organ.call.r15","sequence":len(self.receipts),"previous":self.last,"run_id":self.run,"attempt":self.attempt,"change_sha":self.commit,"request":request,"request_sha256":digest(request),"status":status,"samurai_gate":guard_receipt,"source":source,"output":result,"output_sha256":digest(result),"duration_ms":duration,"time_utc":datetime.now(timezone.utc).isoformat(),"native_admission":False,"external_effects":False}
        rec["receipt_sha256"]=digest(rec)
        with (self.out/"organ-calls.jsonl").open("a",encoding="utf8") as f:
            f.write(json.dumps(rec,ensure_ascii=False,allow_nan=False)+"\n");f.flush();os.fsync(f.fileno())
        self.last=rec["receipt_sha256"];self.receipts.append(rec);return rec
    def verify(self,rows):
        last=self.root;seen=set()
        for i,r in enumerate(rows):
            x=dict(r);h=x.pop("receipt_sha256",None)
            if h!=digest(x) or x["sequence"]!=i or x["previous"]!=last or x["request"]["request_id"] in seen or x["request_sha256"]!=digest(x["request"]) or x["output_sha256"]!=digest(x["output"]) or x["run_id"]!=self.run or x["attempt"]!=self.attempt or x["change_sha"]!=self.commit:return False
            seen.add(x["request"]["request_id"]);last=h
        return last==self.last

def main(a):
    o=a.out;o.mkdir(parents=True,exist_ok=True)
    inventory=read(a.inventory/"organ-contract.json");slots=[x["organ"] for x in inventory["slots"]]
    assert len(slots)==83 and len(set(slots))==83 and not inventory["full_admission"]
    prior=read(a.prior/"result.json");exam=read(a.prior/"exam.json")
    assert prior["status"]=="SHADOW_FAIL" and len(exam)==32 and prior["ledger_final"]=="fa0c99147ce594e3a1c5915a6fb2a14d26bb2a3b4072c911ddd45fe6168011ba"
    assert filehash(a.prior/"qatar-sense-candidate.pt")==prior["qatar_candidate_sha256"]
    fed=Federation(slots,o,prior["ledger_final"])
    fed.guard=load("r15_samurai_gate",a.demi,"tools/samurai_r52_selective_intelligence.py","081b031c57c649201277b8aea6012a7b58609e89")
    def attach(org,op,root,path,expected,make,scope):
        try:
            m=load("r15_"+org.lower(),root,path,expected);fn=make(m)
            fed.register(org,op,root,path,expected,fn,scope)
        except Exception as e:
            fed.errors[org]={"error":type(e).__name__,"detail":str(e)[:240]}
    attach("SAMURAI","review",a.demi,"tools/samurai_r52_selective_intelligence.py","081b031c57c649201277b8aea6012a7b58609e89",
        lambda m:lambda:{"original_checks":m.checks(),"scope":"original symbolic fixture checks"},"local symbolic evidence, not natural language truth")
    def make_demi(m):
        def run():
            events=[("system",("certainty_without_support",) if r["forecast"]["weight"]==0 else ()) for r in exam]
            r=m.run(events,context="ORGAN_INTERFACE_R15")
            assert all(not x["evidence_status_mutated"] and x["authority_delta"]==0 for x in r["trace"])
            return r
        return run
    attach("DEMI_HEAD","recenter",a.demi,"tools/plus_plus_recenter.py","41d1d58d5f9d33808eb4791a04cb173530158806",make_demi,"prior observed forecast routing; reference state machine")
    attach("MCP_CORE","policy",a.mcp,"research_policy.py","c7900dc250d7bbacd30cb7f9edef0d6475eacc82",
        lambda m:lambda:{"policy":m.get_policy(),"resources":m.resource_catalog()},"read-only policy; not SDK or remote dispatch")
    def make_key(m):
        def run():
            with __import__("tempfile").TemporaryDirectory() as td:
                ledger=m.QuotaLedger(pathlib.Path(td)/"quota.sqlite")
                tasks=[{"id":"r15-local-exam","priority":100,"organ":"QATAR","capability":"reasoning","baseline_pass":True,"public_input":True},{"id":"r15-no-quota","priority":10,"organ":"QATAR","capability":"reasoning","baseline_pass":False,"public_input":True}]
                r=m.schedule(tasks,[],{}, {},ledger,int(time.time()))
                assert r["provider_calls"]==r["paid_calls"]==0 and r["execution_authority"] is False
                assert r["records"][0]["result"]["status"]=="LOCAL_SUFFICIENT" and r["records"][1]["result"]["status"]=="HIBERNATE_REVIEW"
                return r
        return run
    attach("KEY","plan",a.key,"tools/key_r2_distributor.py","7a6bc173486199ea0197328a524bf240a6a62110",make_key,"original no-dispatch planner; current quotas unverified")
    def make_rowan(m):
        def run():
            with __import__("tempfile").TemporaryDirectory() as td:
                l=m.QuotaLedger(pathlib.Path(td)/"quota.sqlite")
                state=l.inspect("github",int(time.time()));assert state["status"]=="UNKNOWN" and state["remaining"] is None
                refused=False
                try:l.reserve("r15:unverified",{"github":1},int(time.time()))
                except m.Hold:refused=True
                assert refused
                return {"quota":state,"unverified_reservation_rejected":refused,"authority":False}
        return run
    attach("ROWAN","quota",a.key,"tools/scavenger_r21_atlas.py","5d46be1eff8d01824fac6c11fa5137d6e7b46e48",make_rowan,"original local SQLite quota gate; no live shared quota")
    attach("GOLEM","capabilities",a.key,"tools/golem_r15_federation.py",None,
        lambda m:lambda:m.capability_plan("reasoning","Hawkar-usls/Janus-Demiurge",{}),"original capability discovery; deliberately no credential access")
    attach("FLOW","advise",a.flow,"tools/flow_i0_wave.py","86194efd8a0fa95fb16d0384ab6bd073f8d8f614",
        lambda m:lambda:m.choose({"epoch":0,"available":"UNKNOWN","quota":None,"free_confirmed":False,"authorized":False,"cancelled":False,"in_flight":0,"drained":True},[]),"original fail-closed scheduler; no resource effects")
    attach("I0","validate",a.flow,"tools/i0_measurement_adapter.py","9318765887372ef64d38f734b6317ab03e342a37",
        lambda m:lambda:{"incomplete_measurement_valid":m.verify_summary({"schema":m.INPUT_SCHEMA}),"measurement_status":"UNKNOWN","scope":"no physical measurement supplied"},"original summary validator; no hardware measurement or claim")
    def make_aura(m):
        def run():
            db=m.AuraIndex(o/"aura-local.sqlite")
            try:
                ingest=db.ingest_file(a.prior/"result.json")
                found=db.semantic_search("samurai route learning retention",limit=4)
                return {"ingest":ingest,"results":found,"scope":"exact prior experiment report, lexical retrieval not semantic truth"}
            finally:db.close()
        return run
    attach("AURA","retrieve",a.aura,"tools/aura_semantic_predictive_core_v2.py","9993659b1cab5878cc9da3769bd87e23068dc65f",make_aura,"original local index over actual prior result")
    attach("BEACON","provenance",a.beacon,"tools/beacon_independent_trust_recovery.py","466fcb147a170c07bb9bb012ababf98fa8fd4cc3",
        lambda m:lambda:{"relation":m.source_relation(["EXTERNAL_WITNESS","TRUSTED_META_REGISTRY_IMPORTER"]),"independent_attestation":False},"original known source topology; not authenticated new observation")
    def make_anarchy(m):
        def run():
            st=m.Snapshot()
            r=[]
            for i,x in enumerate(exam):
                delta=x["scores"]["guarded_route"]-x["scores"]["direct"]
                st,z=m.evaluate(st,i,[m.Observation("QATAR","IMPAIRED" if delta<-.05 else "FLOW" if delta else "HEALTHY",digest(x),True)])
                r.append(z)
            return {"debt":st.debt,"observed":len(r),"final":r[-1]}
        return run
    attach("ANARCHY","observe",a.anarchy,"tools/anarchy_r1_shadow.py","bbc9a7cfec943cf4abbc87c9c60f0810f234e8d9",make_anarchy,"original evaluator over verified prior artifact, not live health")
    attach("EGO","review",a.ego,"research/ego/critic.py",None,
        lambda m:lambda:{"review":m.review(fed.commit,{}),"prior_result_sha256":filehash(a.prior/"result.json"),"prior_status":prior["status"]},"original critic; current independent evidence absent; prior result kept separate")
    # A prior result may be used as research evidence, not as a fresh cognitive call.
    def make_tachyon(m,own=False):
        def run():
            t=m.Tachyon();e=m.Tachyon();records=[]
            for x in exam:
                p=t.issue();sp=e.issue();y=(x["actual_utility"]+1)*6
                t.observe(y)
                if p:
                    err=abs(y-p["1"]["entropy"]);e.observe(err)
                    records.append({"forecast":p,"target":y,"self_forecast":sp,"absolute_error":err})
            return {"updates":dict(e.updates if own else t.updates),"weights":dict(e.w if own else t.w),"observations":len(records),"scope":"chronological replay of prior outcomes, not fresh heldout"}
        return run
    attach("TACHYON","replay",a.tachyon,"tools/swarm_tachyon_conductor_r38.py",None,lambda m:make_tachyon(m),"original delayed horizon settlement")
    attach("SELF_TACHYON","replay",a.tachyon,"tools/swarm_tachyon_conductor_r38.py",None,lambda m:make_tachyon(m,True),"original separate error specialization, prior data")
    def make_beat(m):
        def run():
            b=m.BrainWave();notes=[]
            for r in exam:
                q=r["scores"]["guarded_route"];e=abs(r["actual_utility"]-r["forecast"]["fusion"])
                b.state(entropy=e*6,loss=5*(1-q),fit=q,sync=1-min(1,e),activity=1.,attention=q,drift=min(1,e))
                n=b.note();b.remember(n["semi"],q);notes.append(n)
            return {"notes":notes,"scope":"local replay sonification, not global pulse"}
        return run
    attach("BITMAKER","pulse",a.tachyon,"tools/swarm_beatmaker_r37.py",None,make_beat,"original musical generator")
    def make_nimb(m):
        def run():
            l=m.Ledger(o/"nimb-interface.jsonl",prior["ledger_final"])
            for r in fed.receipts:l.add("ORGAN_CALL",{"receipt":r["receipt_sha256"],"organ":r["request"]["organ"],"status":r["status"]})
            return {"events":l.n,"last":l.last,"parent":prior["ledger_final"]}
        return run
    attach("NIMB","journal",a.tachyon,"tools/tachyon_self_triforce_r11.py",None,make_nimb,"original local append-only ledger; not global persistence")
    # The entire catalog accepts typed requests; absent handlers return explicit HOLD.
    # Run NIMB last so it receives the observed receipts of preceding calls.
    for k in [x for x in slots if x!="NIMB"]+["NIMB"]:
        op=fed.handlers[k][0] if k in fed.handlers else "inspect"
        r=fed.call({"organ":k,"operation":op,"request_id":"catalog:"+k})
        print("ORGAN_INTERFACE_CALL "+json.dumps({"organ":k,"status":r["status"],"receipt":r["receipt_sha256"],"error":r["output"] if r["status"]=="HOLD_ADAPTER_ERROR" else None},ensure_ascii=True),flush=True)
    catalog_rows=list(fed.receipts);checks={}
    checks["samurai_all_calls"]=all(r["samurai_gate"] is not None and r["samurai_gate"]["conflict"][0]=="UNKNOWN" for r in catalog_rows)
    checks["catalog_coverage"]=len(catalog_rows)==83 and {r["request"]["organ"] for r in catalog_rows}==set(slots)
    checks["wrong_operation"]=fed.call({"organ":"SAMURAI","operation":"execute_shell","request_id":"negative:op"})["status"]=="HOLD_OPERATION_NOT_ALLOWED"
    checks["unknown_organ"]=fed.call({"organ":"NOT_REGISTERED","operation":"inspect","request_id":"negative:organ"})["status"]=="HOLD_UNKNOWN_ORGAN"
    try:fed.call({"organ":"SAMURAI","operation":"review","request_id":"catalog:SAMURAI"});checks["duplicate_rejected"]=False
    except ValueError:checks["duplicate_rejected"]=True
    try:fed.call({"organ":"SAMURAI","operation":"review","request_id":"negative:schema","command":"invalid"});checks["schema_rejected"]=False
    except ValueError:checks["schema_rejected"]=True
    disk=[json.loads(l) for l in (o/"organ-calls.jsonl").read_text().splitlines() if l]
    checks["receipt_chain"]=fed.verify(disk)
    bad=copy.deepcopy(disk);bad[0]["output"]={"tampered":True}
    checks["tamper_rejected"]=not fed.verify(bad)
    checks["parent_unchanged"]=filehash(a.prior/"qatar-sense-candidate.pt")==prior["qatar_candidate_sha256"]
    executed=[r["request"]["organ"] for r in catalog_rows if r["status"]=="EXECUTED_LOCAL_REFERENCE"]
    missing=[r["request"]["organ"] for r in catalog_rows if r["status"]!="EXECUTED_LOCAL_REFERENCE"]
    report={"status":"HOLD_INCOMPLETE_FEDERATION","catalog_slots":83,"typed_calls":len(catalog_rows),"executed_local_references":executed,"unresolved":missing,"adapter_load_errors":fed.errors,"call_status_counts":dict(collections.Counter(r["status"] for r in catalog_rows)),"checks":checks,"receipt_root":fed.last,"receipt_count":len(disk),"native_admission":False,"full_federation":False,"paid_calls":0,"pc_used":False,"gs_delta":0,"scope":"local fixed-operation dispatcher; original reference modules; no remote MCP, independent BEACON, live quota or fresh native cognitive validation; ten metric slots remain unmeasured"}
    write(o/"result.json",report);write(o/"organ-interface.json",{"catalog":[{"organ":k,"operation":fed.handlers[k][0] if k in fed.handlers else None,"source":fed.handlers[k][2] if k in fed.handlers else None,"status":"EXECUTED_LOCAL_REFERENCE" if k in executed else "HOLD"} for k in slots],"full_federation":False})
    print("UNIVERSAL_ORGAN_RESULT "+json.dumps(report,ensure_ascii=True),flush=True)
    assert all(checks.values()),"interface contract failed"

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("inventory","prior","demi","mcp","key","flow","aura","beacon","anarchy","ego","tachyon","out"):p.add_argument("--"+k,type=pathlib.Path,required=True)
    main(p.parse_args())
