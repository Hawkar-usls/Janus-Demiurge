"""KEY R3 / R3.2 isolated three-role cache and agent hibernation contract.
Original SWARM factory; no network, credentials, live scheduling or production writes."""
import copy,hashlib,json,random,sys,time
from pathlib import Path
from key_agent_cache_r3 import fresh,learn,exam,digest,source_hash
ROOT=Path(".key-hibernation")
SCHEMA="janus.key.cognitive.r32"
def fingerprint():return hashlib.sha256(Path(__file__).read_bytes()+Path("tools/key_agent_cache_r3.py").read_bytes()+source_hash().encode()).hexdigest()
def key(role,kind,inputs):
    return digest([SCHEMA,fingerprint(),sys.version,role,kind,inputs])
def put(role,kind,inputs,data):
    k=key(role,kind,inputs)
    e={"role":role,"kind":kind,"inputs":inputs,"payload":data,"digest":digest(data)}
    (ROOT/(k+".json")).write_text(json.dumps(e,sort_keys=True,allow_nan=False))
    return k
def get(role,kind,inputs,expected):
    k=key(role,kind,inputs)
    p=ROOT/(k+".json")
    if not p.exists():return None
    e=json.loads(p.read_text())
    if (e["role"],e["kind"],e["inputs"])!=(role,kind,inputs) or digest(e["payload"])!=e["digest"] or e["digest"]!=expected:raise ValueError("integrity")
    return e["payload"]
def need(role,kind,inputs,expected):
    v=get(role,kind,inputs,expected)
    if v is None:raise ValueError("missing exact cache")
    return v
def choose(cold_seconds,transport_seconds,decode_seconds,quota_ok,exact_hit):
    # TACHYON cost-estimate reference policy, not a learned predictor.
    if not quota_ok or not exact_hit:return "COLD_OR_HOLD"
    return "WARM" if cold_seconds>transport_seconds+decode_seconds else "COLD"
def plan(ids,active):
    # DEMI HEAD reference routing, no execution authority.
    if not set(active)<=set(ids) or len(active)!=len(set(active)):raise ValueError("invalid active set")
    return {"active":sorted(active),"sleeping":sorted(set(ids)-set(active))}
def birth():
    ROOT.mkdir(exist_ok=False)
    bank=fresh()
    learn(bank,101,16384)
    ids=[a["id"] for a in bank]
    route=plan(ids,ids[:7])
    rows=[]
    for a in bank:
        inp={"id":a["id"],"generation":1,"updates":16384,"train_seed":101}
        k=put("DEMIURGE","agent",inp,a)
        rows.append({"inputs":inp,"key":k,"digest":digest(a)})
    # Historical measured transport cost from genesis; not a future target.
    h={"run":48247784933,"cold_seconds":1.115893883,"transport_seconds":1.166850815,"decode_seconds":0.011670654}
    ti={"source_run":h["run"],"as_of":"2026-12-09T06:57:14Z"}
    di={"ids":ids,"active":route["active"],"generation":1}
    put("TACHYON","historical_cost",ti,h)
    put("DEMI_HEAD","route",di,route)
    manifest={"schema":SCHEMA,"fingerprint":fingerprint(),"agents":rows,"tachyon":{"inputs":ti,"digest":digest(h)},"demi_head":{"inputs":di,"digest":digest(route)},"bank_digest":digest(bank),"mse":exam(bank)}
    (ROOT/"manifest.json").write_text(json.dumps(manifest,sort_keys=True))
    receipt={"manifest_digest":digest(manifest),"agents":len(bank),"sleeping":len(route["sleeping"]),"active":len(route["active"])}
    Path("hibernation-birth.json").write_text(json.dumps(receipt))
    print("HIBERNATION_BIRTH",json.dumps(receipt))
def restore(expected):
    t=time.perf_counter()
    m=json.loads((ROOT/"manifest.json").read_text())
    assert digest(m)==expected and m["fingerprint"]==fingerprint() and m["schema"]==SCHEMA
    h=need("TACHYON","historical_cost",m["tachyon"]["inputs"],m["tachyon"]["digest"])
    route=need("DEMI_HEAD","route",m["demi_head"]["inputs"],m["demi_head"]["digest"])
    rows={r["inputs"]["id"]:r for r in m["agents"]}
    def wake(i):
        r=rows[i]
        return need("DEMIURGE","agent",r["inputs"],r["digest"])
    active=[wake(i) for i in route["active"]]
    assert len(active)==7 and len(route["sleeping"])==16
    active_before=digest(active)
    # Sleepers remain as data; only active agents receive this phase of training.
    learn(active,102,512)
    assert digest(active)!=active_before
    sleepers=[wake(i) for i in route["sleeping"]]
    assert all(digest(a)==rows[a["id"]]["digest"] for a in sleepers)
    assert all(a["model"]["updates"]==16384 for a in sleepers)
    assert all(a["model"]["updates"]==16896 for a in active)
    combined=sorted(active+sleepers,key=lambda a:a["id"])
    decode=time.perf_counter()-t
    t=time.perf_counter()
    control=fresh();learn(control,101,16384)
    assert digest(control)==m["bank_digest"] and exam(control)==m["mse"]
    cold=time.perf_counter()-t
    learn([a for a in control if a["id"] in route["active"]],102,512)
    assert digest(control)==digest(combined)
    # All original identities wake and continue, with matched cold control.
    learn(combined,103,256);learn(control,103,256)
    assert digest(control)==digest(combined)
    assert choose(h["cold_seconds"],h["transport_seconds"],h["decode_seconds"],True,True)=="COLD"
    assert choose(10,1,.1,True,True)=="WARM"
    assert choose(10,1,.1,False,True)=="COLD_OR_HOLD"
    assert choose(10,1,.1,True,False)=="COLD_OR_HOLD"
    r=m["agents"][0];assert get("DEMIURGE","agent",dict(r["inputs"],generation=2),r["digest"]) is None
    assert get("TACHYON","agent",r["inputs"],r["digest"]) is None
    path=ROOT/(r["key"]+".json");raw=path.read_text();bad=json.loads(raw);bad["payload"]["model"]["updates"]+=1;path.write_text(json.dumps(bad))
    try:
        try: wake(r["inputs"]["id"])
        except ValueError: pass
        else: raise AssertionError("tamper accepted")
    finally:path.write_text(raw)
    report={"status":"PASS_HIBERNATION_REFERENCE","agents":23,"active_phase":7,"sleeping_phase":16,"woken":23,"exact_continuation":True,"protected_sleepers":16,"final_mse":exam(combined),"cold_retrain_seconds":cold,"warm_selective_restore_and_phase_seconds":decode,"historical_policy":choose(h["cold_seconds"],h["transport_seconds"],h["decode_seconds"],True,True),"policy_type":"cost reference, not trained TACHYON","roles":"isolated reference implementations, not native integration","scope":"same PR/run cache, synthetic tasks, no production dispatch","gs_delta":0,"native_admission":"HOLD","paid_api_calls":0}
    Path("hibernation-report.json").write_text(json.dumps(report,indent=2));print("HIBERNATION_RESULT",json.dumps(report))
if __name__=="__main__":
    if sys.argv[1]=="birth":birth()
    elif sys.argv[1]=="restore":restore(sys.argv[2])
    else:raise ValueError("mode")
