"""R1D: inherit an exact historical policy; only admit a better local candidate.
No production activation, no destructive writes, no independent scientific claim.
"""
from __future__ import annotations
import hashlib,json,math,os,statistics,subprocess,zlib
from pathlib import Path
from janus_model.extensions import temporal_address as nimb
from restored.ascended_demon_conservation import restore
ROOT=Path("runtime/ascended-r1d")
SRC=Path("beetle-history")
PARENT=Path("restored/ascended_demon/r1c-inherited-policy.json")
PIN="c9acbd2dc4d5cdf6e576fe05a968cfa64b6db78f"
def sha(x):return hashlib.sha256(x).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
def put(name,x):
    b=canon(x)
    with (ROOT/name).open("xb") as f:f.write(b)
    return sha(b)
def req(x,m):
    if not x:raise ValueError(m)
def select(rows,n):
    n=min(len(rows),n)
    return [rows[i*(len(rows)-1)//(n-1)] for i in range(n)] if n>1 else rows[:n]
def corpus():
    req(subprocess.check_output(["git","-C",str(SRC),"rev-parse","HEAD"],text=True).strip()==PIN,"PIN")
    names=subprocess.check_output(["git","-C",str(SRC),"ls-files","-z","--","data/beetle-inbox","data/beetle-runtime"]).split(b"\0")
    raw=[];unique=[];seen=set()
    for name in sorted(names):
        if not name:continue
        p=SRC/os.fsdecode(name)
        if p.is_symlink() or not p.is_file() or p.suffix.lower() not in {".json",".jsonl",".txt",".md"} or not 0<p.stat().st_size<=1024*1024:continue
        raw.append(p)
        if p.suffix not in {".json",".jsonl",".txt",".md"}:continue
        h=sha(p.read_bytes())
        if h not in seen:seen.add(h);unique.append(p)
    return raw,unique
def feature(p):return math.log1p(p.stat().st_size)
def outcome(p):
    b=p.read_bytes();h=sha(b);packed=zlib.compress(b,6)
    req(restore(packed,h,len(b))==b and p.read_bytes()==b,"LOSSLESS")
    return {"path":str(p),"sha256":h,"size":len(b),"score":1-len(packed)/len(b)}
def mae(y,p):return statistics.mean(abs(a-b) for a,b in zip(y,p))
def clip(x):return min(1.,max(0.,x))
def pred(policy,x):
    return clip(policy["value"]+policy.get("slope",0)*(x-policy.get("center",0)))
def main():
    ROOT.mkdir(parents=True,exist_ok=False)
    original=PARENT.read_bytes();parent=json.loads(original)
    req(parent["run_id"]==48528409182 and parent["source_pin"]==PIN and parent["policy"]=={"kind":"mean","value":.7437540218319262,"alpha":0},"PARENT")
    parent_policy=parent["policy"];parent_hash=sha(canon(parent_policy));receipt_hash=sha(original)
    ledger=nimb.Ledger()
    g=ledger.append("GENESIS","ascended-r1c-observed",{"parents":[],"checkpoint_sha256":parent_hash,"evidence_sha256":receipt_hash,"outcome":"OBSERVED"})
    fork=ledger.append("FORK","ascended-r1d-inherit",{"parents":[g["id"]],"checkpoint_sha256":parent_hash,"evidence_sha256":receipt_hash,"outcome":"OBSERVED"})
    raw,allfiles=corpus()
    req(len(allfiles)>=120,"PARENT_CORPUS")
    old=select(allfiles,120);train=old[:64];val=old[64:86]
    r1c=select([p for p in allfiles if p not in set(old)],64)
    r1a=select(raw,32)
    excluded=set(old+r1c+r1a)
    excluded_hashes={sha(p.read_bytes()) for p in excluded}
    remaining=[p for p in allfiles if p not in excluded and sha(p.read_bytes()) not in excluded_hashes]
    if len(remaining)<20:
        report={"status":"HOLD_INSUFFICIENT_FRESH_HISTORICAL_FILES","available":len(remaining),"parent_retained":True,"gs_delta":0}
        put("result.json",report);put("nimb.json",ledger.document());print("ASCENDED_R1D",json.dumps(report));return
    test=select(remaining,64)
    plan=put("plan.json",{"parent_policy_sha256":parent_hash,"parent_receipt_sha256":receipt_hash,"train":[str(p) for p in train],"validation":[str(p) for p in val],"test":[str(p) for p in test],"excluded_prior_paths":len(excluded),"metric":"MAE","candidate":"ridge correction to exact inherited mean","ridge_penalties":[.1,1.,10.,100.],"validation_relative_gain_required":.01,"test_relative_gain_required":.01,"historical_not_prospective":True})
    training=[outcome(p) for p in train];ty=[o["score"] for o in training]
    req(abs(statistics.mean(ty)-parent_policy["value"])<1e-12,"PARENT_REPLAY")
    xs=[feature(p) for p in train];center=statistics.mean(xs)
    num=sum((x-center)*(y-parent_policy["value"]) for x,y in zip(xs,ty))
    den=sum((x-center)**2 for x in xs)
    policies=[{"kind":"ridge_residual","value":parent_policy["value"],"center":center,"slope":num/(den+l),"ridge":l} for l in (.1,1.,10.,100.)]
    validation=[outcome(p) for p in val];vy=[o["score"] for o in validation];vx=[feature(p) for p in val]
    parent_val=mae(vy,[pred(parent_policy,x) for x in vx])
    scores=[mae(vy,[pred(q,x) for x in vx]) for q in policies]
    best=min(range(len(policies)),key=lambda i:(scores[i],-policies[i]["ridge"]))
    candidate=policies[best];candidate_hash=put("candidate-policy.json",candidate)
    validation_pass=scores[best]<.99*parent_val
    policy=put("frozen-policy.json",{"plan_sha256":plan,"parent_sha256":parent_hash,"candidate_sha256":candidate_hash,"validation_pass":validation_pass,"parent_validation_mae":parent_val,"candidate_validation_mae":scores[best],"all_validation_scores":scores})
    preds=[{"path":str(p),"parent":pred(parent_policy,feature(p)),"candidate":pred(candidate,feature(p))} for p in test]
    frozen=put("frozen-predictions.json",{"policy_sha256":policy,"rows":preds})
    obs=[outcome(p) for p in test];y=[o["score"] for o in obs]
    pm=mae(y,[r["parent"] for r in preds]);cm=mae(y,[r["candidate"] for r in preds])
    accepted=validation_pass and cm<.99*pm
    effective=candidate if accepted else parent_policy
    effective_hash=put("effective-policy.json",effective)
    settlement=put("settlement.json",obs)
    advance=ledger.append("ADVANCE","ascended-r1d-candidate",{"parents":[fork["id"]],"checkpoint_sha256":candidate_hash,"evidence_sha256":settlement,"outcome":"SUCCESS" if accepted else "FAILURE"})
    if not accepted:
        ledger.append("FORK","ascended-r1d-rollback",{"parents":[g["id"]],"checkpoint_sha256":parent_hash,"evidence_sha256":settlement,"outcome":"OBSERVED"})
    put("nimb.json",ledger.document())
    req(nimb.load(ROOT/"nimb.json",ledger.tip).document()==ledger.document(),"NIMB_REPLAY")
    req(PARENT.read_bytes()==original,"PARENT_MUTATED")
    report={"schema":"janus.ascended.hereditary_result.v1","run_id":os.getenv("GITHUB_RUN_ID"),"parent_replayed":True,"parent_policy_sha256":parent_hash,"candidate_sha256":candidate_hash,"effective_policy_sha256":effective_hash,"parent_validation_mae":parent_val,"candidate_validation_mae":scores[best],"parent_test_mae":pm,"candidate_test_mae":cm,"validation_pass":validation_pass,"candidate_research_admitted":accepted,"parent_retained":not accepted,"test_count":len(test),"exact_roundtrips":len(train)+len(val)+len(test),"source_delete_operations":0,"frozen_predictions_sha256":frozen,"nimb_replay":True,"nimb_tip":ledger.tip,"neural_training":False,"independent_aifc":False,"semantic_utility_proven":False,"production_promotion":False,"gs_delta":0}
    put("result.json",report);print("ASCENDED_R1D",json.dumps(report,sort_keys=True))
if __name__=="__main__":main()
