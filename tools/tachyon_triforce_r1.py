"""TACHYON × TRIFORCE R1: causal robustness on recorded living music.
Uses original F1/F2/F3 learner. Injected transport errors, not physical noise.
Truth is the sealed historical note; no future information enters issue().
"""
import argparse,copy,hashlib,json,math,pathlib,random,statistics
from swarm_tachyon_conductor_r38 import Tachyon,H
from swarm_key_prime_evolution import digest
from organism_musical_pulse_r1 import encode
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def valid_view(v,seq,context):
    return v["seq"]==seq and v["context"]==context and digest({k:x for k,x in v.items() if k!="hash"})==v["hash"] and math.isfinite(v["value"]) and 0<=v["value"]<=12
def make_view(role,seq,context,value):
    a={"role":role,"seq":seq,"context":context,"value":value};a["hash"]=digest(a);return a
def frame(row,scenario,rng):
    seq=row["seq"];ctx=row["receipt_sha256"];x=row["numeric_channels"]["pitch"]
    # Three reversible representations of the same pitch; same source, NOT independent witnesses.
    vals=[float(encode(row["music"])[0]),float(x),max(0,min(12,(row["music"]["semi"]+24)/4))]
    v=[make_view(role,seq,ctx,value) for role,value in zip(("raw_note","numeric_channel","derived_pitch"),vals)]
    if scenario=="single_corrupt":
        i=rng.randrange(3);v[i]["value"]=(v[i]["value"]+5)%12
    elif scenario=="stale":
        i=rng.randrange(3);v[i]=make_view(v[i]["role"],seq-1,ctx,(v[i]["value"]+5)%12)
    elif scenario=="duplicate":
        v[2]=copy.deepcopy(v[0])
    elif scenario=="ambiguous":
        v=[make_view(a["role"],seq,ctx,(x+4*(i+1))%12) for i,a in enumerate(v)]
    elif scenario=="missing":
        v=v[:1]
    return v
def recover(v,seq,context):
    good={};duplicates=0
    for a in v:
        if not valid_view(a,seq,context):continue
        if a["role"] not in ("raw_note","numeric_channel","derived_pitch"):continue
        if a["role"] in good:duplicates+=1;continue
        good[a["role"]]=a["value"]
    groups=[]
    for x in good.values():
        for g in groups:
            if abs(x-g[0])<1e-9:g.append(x);break
        else:groups.append([x])
    best=max(groups,key=len,default=[])
    return (statistics.mean(best) if len(best)>=2 else None),{"valid_unique":len(good),"duplicate":duplicates}
def main(src,out):
    out.mkdir(parents=True,exist_ok=True);p=src/"living-music.jsonl";rp=src/"living-report.json";cp=src/"living-checkpoint.json"
    rows=[json.loads(l) for l in p.read_text().splitlines() if l];report=json.loads(rp.read_text());parent=json.loads(cp.read_text())
    # Producer serialized integer-key BrainWave/Tachyon maps to JSON strings.
    # Restore their original types before reproducing producer digest.
    parent["brain"]["memory"]={int(k):v for k,v in parent["brain"]["memory"].items()}
    for channel in (list(parent["bitmaker"].values())+list(parent["tachyon"].values())+list(parent["system"].values())):
        for key in ("w","confidence","updates","lr","errors"):
            if key in channel:channel[key]={int(k):v for k,v in channel[key].items()}
    print("SOURCE_CHECK",len(rows),report["new_notes"],digest(parent),report["checkpoint_sha256"],flush=True)
    assert len(rows)==report["new_notes"] and digest(parent)==report["checkpoint_sha256"]
    last=report["parent_receipt"]
    for i,r in enumerate(rows):
        a=dict(r);h=a.pop("receipt_sha256");assert a["previous_sha256"]==last and digest(a)==h and r["seq"]==rows[0]["seq"]+i;last=h
        assert abs(encode(r["music"])[0]-r["numeric_channels"]["pitch"])<1e-9
    assert last==report["final_receipt"]
    # Replay from zero state to avoid training on the evaluation future. Original checkpoint untouched.
    scenarios=("clean","single_corrupt","stale","duplicate","ambiguous","missing")
    arms=("original_single","unstructured_three","triforce","persistence")
    write(out/"contract.json",{"source_run":47958886483,"source_hashes":{x.name:sha(x) for x in (p,rp,cp)},
       "scenarios":scenarios,"arms":arms,"warmup":16,"evaluation":"last 64 notes; injected faults seeded per note, same events across arms",
       "gate":"clean parity, positive paired MAE improvement versus unstructured under single corruption/stale, ambiguous and missing abstention 100%; report coverage and all horizons",
       "limits":"80 recorded notes from 5 snapshot cycles; same-source views, synthetic transport perturbations, not independent live prediction"})
    results={};logs=[];states={}
    for sc in scenarios:
        rng=random.Random(2812);frames=[frame(r,"clean" if i<16 or (i%3==0 and sc not in ("ambiguous","missing")) else sc,rng) for i,r in enumerate(rows)]
        for arm in arms:
            m=Tachyon();issued={};err={h:[] for h in H};counts={"recovered":0,"unknown":0,"wrong":0,"observed":0};last_obs=None
            for i,(r,v) in enumerate(zip(rows,frames)):
                truth=r["numeric_channels"]["pitch"]
                # Settle forecasts already issued, against sealed historical truth for scoring only.
                for h in H:
                    if i>=16 and (i,h) in issued:err[h].append(abs(truth-issued[i,h]))
                info={}
                if arm=="triforce":obs,info=recover(v,r["seq"],r["receipt_sha256"])
                elif arm=="unstructured_three":obs=statistics.mean(a["value"] for a in v) if v else None
                else:obs=v[0]["value"] if v else None
                if i>=16:
                    counts["observed"]+=1
                    if obs is None:counts["unknown"]+=1
                    elif abs(obs-truth)<1e-9:counts["recovered"]+=1
                    else:counts["wrong"]+=1
                # Unknown must not update learner or compress time. Reset pending/historical context on gap.
                if obs is None:m.boundary();last_obs=None;forecast=None
                else:
                    m.observe(obs,learn=True);last_obs=obs
                    forecast=m.issue() if arm!="persistence" else {str(h):{"entropy":obs} for h in H}
                    for h in H:issued[i+h,h]=forecast[str(h)]["entropy"]
                logs.append({"scenario":sc,"arm":arm,"seq":r["seq"],"observation":obs,"truth_for_audit_only":truth,"forecast_for_future":forecast,"info":info})
            results[f"{sc}:{arm}"]={"mae":{str(h):statistics.mean(err[h]) if err[h] else None for h in H},"coverage":{str(h):len(err[h]) for h in H},"observations":counts,"updates":m.updates}
            states[f"{sc}:{arm}"]={"weights":m.w,"history":m.history,"confidence":m.confidence,"updates":m.updates,"pending":m.pending}
    def loss(s,a):return results[f"{s}:{a}"]["mae"]
    def mean(s,a):return statistics.mean(loss(s,a).values())
    checks={"clean_parity":all(abs(loss("clean","triforce")[str(h)]-loss("clean","original_single")[str(h)])<1e-12 for h in H),
      "single_corrupt_benefit":mean("single_corrupt","triforce")<mean("single_corrupt","unstructured_three"),
      "stale_benefit":mean("stale","triforce")<mean("stale","unstructured_three"),
      "ambiguous_unknown":results["ambiguous:triforce"]["observations"]["unknown"]==64,
      "missing_unknown":results["missing:triforce"]["observations"]["unknown"]==64,
      "duplicate_no_extra_vote":results["duplicate:triforce"]["observations"]["wrong"]==0}
    write(out/"forecasts.json",logs);write(out/"states.json",states)
    result={"status":"SHADOW_PASS" if all(checks.values()) else "SHADOW_FAIL","checks":checks,"results":results,"source_final_receipt":last,"source_notes":len(rows),"source_checkpoint_digest":report["checkpoint_sha256"],"source_checkpoint_unchanged":digest(parent)==report["checkpoint_sha256"],"scope":"historical replay with transport faults; original Tachyon learner, cold state, no live runtime admission","independent_custody":False,"paid_calls":0,"pc_used":False,"gs_delta":0}
    write(out/"result.json",result);print("TACHYON_TRIFORCE "+json.dumps(result),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=pathlib.Path,required=True);p.add_argument("--out",type=pathlib.Path,required=True);a=p.parse_args();main(a.source,a.out)
