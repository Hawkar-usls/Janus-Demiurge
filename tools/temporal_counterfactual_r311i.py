"""Bounded audit of a rejected option; never authorizes production weights.
HOLD evidence is kept even when no counterfactual is measurable.
"""
import json,math,os,subprocess,sys,time,hashlib
from pathlib import Path
from janus_model.extensions import temporal_address as t
from restored import ghost_rider_adversarial_challenger as ghost
from tools import temporal_causal_curiosity_r35 as native
ROOT=Path("runtime/temporal-allocation-r32")
PARENT=Path("janus_model/checkpoints/promoted.pt")
STATE=Path("janus_model/state/TEMPORAL_ALLOCATION_R32.json")
AUDIT=Path("runtime/counterfactual-r311i")
DURABLE=Path("janus_model/state/counterfactual-r311i")
def need(ok,why):
    if not ok:raise ValueError(why)
def read(p):return json.loads(Path(p).read_bytes())
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(t.canonical(x)+b"\n")
def filehash(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run_identity(x):return x["run"]==os.environ["GITHUB_RUN_ID"] and x["attempt"]==os.environ["GITHUB_RUN_ATTEMPT"]
def freeze():
    w=read(ROOT/"anticipatory-execution.json");a=read(ROOT/"method-admission.json")
    need(t.verified(w) and t.verified(a) and run_identity(w) and run_identity(a) and w["admission_sha256"]==a["sha256"] and w["parent"]==a["parent"] and w["authority"] is False,"WITNESS")
    p=read(ROOT/"plan.json") if w["plan_sha256"] else None
    if p:need(t.digest(p)==w["plan_sha256"] and run_identity(p) and p["parent"]==w["parent"],"PLAN")
    challenge=ghost.prepare_challenge("Holding automatic training always avoids a harmful learning attempt.",source_ref="R311H:"+w["sha256"])
    proposals={
      "DIRECT_NEGATION":"A bounded rejected option could pass MAAT; a HOLD alone cannot demonstrate that it would fail.",
      "ASSUMPTION_ATTACK":"A failure at one learning rate or corpus does not establish failure at another.",
      "ALTERNATIVE_CAUSAL_STORY":"An observed difference could follow from corpus or generation shift rather than the selection policy.",
      "MISSING_EVIDENCE":"Measure a real isolated candidate from the held parent and preserve the original gate, exact scope and charged research cost."
    }
    attacks=[ghost.seal_candidate(challenge,k,v) for k,v in proposals.items()]
    result={"schema":"janus.counterfactual.r311i.plan.v1","run":w["run"],"attempt":w["attempt"],"parent":w["parent"],"witness_sha256":w["sha256"],"plan_sha256":w["plan_sha256"],"challenge":challenge,"hypotheses":attacks,"status":"HOLD_UNMEASURED","reason":"NO_ENFORCED_HOLD_OR_BOUND_PLAN","audit":None,"authority":False}
    if w["status"]=="HOLD_ENFORCED" and p and not a["forced"] and (a.get("route") or {}).get("status")=="HOLD_DESCENDANT_METHOD_EVIDENCE":
        prior=read(STATE)
        need(prior["seal"]==t.digest({k:v for k,v in prior.items() if k!="seal"})==p["prior_state_seal"],"STATE")
        need(filehash(PARENT)==p["parent"],"PARENT")
        marker=DURABLE/"reservations"/(t.sha(p["parent"])+".json")
        positive=[c for c in prior.get("curiosity_history",[]) if c["parent"]==p["parent"] and c["status"]=="MATCHED_LOCAL_METHOD_PAIR" and c["alternative_lr"]==.000015 and c["alternative"]["gate_pass"] is True and c["delta_candidate_utility"]>0]
        if marker.exists():result["reason"]="PARENT_AUDIT_BUDGET_ALREADY_RESERVED"
        elif not p.get("novel_training_hashes"):result["reason"]="NO_VERIFIED_NOVEL_TRAIN_RECORDS"
        elif not positive:result["reason"]="NO_MATCHED_POSITIVE_TARGET_EVIDENCE"
        else:
            c=positive[-1];ev=next(e for e in prior["history"] if e["run"]==c["run"])
            need(c["seal"]==t.digest({k:v for k,v in c.items() if k!="seal"})==ev["causal_curiosity_seal"] and c["baseline"]["receipt_sha256"]==ev["receipt_sha256"] and c["baseline"]["batch_sha256"]==c["alternative"]["batch_sha256"] and c["paired_updates"]==48,"SOURCE_PAIR")
            manifest=read("runtime/corpus/corpus_manifest.json")
            need(manifest["source_digest"]==p["corpus"],"CORPUS")
            result.update(status="BOUNDED_AUDIT_ELIGIBLE",reason="ONE_ISOLATED_FEASIBILITY_PAIR_PER_PARENT",audit={"action":"REFLECT","source_pair":c["seal"],"source_run":c["run"],"lr":.000015,"steps":24,"control":"KEEP_NO_UPDATE","train_sha256":filehash("runtime/corpus/train.txt"),"holdout_sha256":filehash("runtime/corpus/holdout.txt"),"manifest_sha256":filehash("runtime/corpus/corpus_manifest.json"),"corpus":p["corpus"],"seed":1337,"max_updates":24,"promotion_authority":False})
    out=t.seal(result);write(ROOT/"counterfactual-plan.json",out)
    print("R311I_COUNTERFACTUAL_PLAN",json.dumps({k:v for k,v in out.items() if k not in ("challenge","hypotheses")},sort_keys=True),flush=True)
def reserve():
    f=read(ROOT/"counterfactual-plan.json")
    need(t.verified(f) and run_identity(f) and f["status"]=="BOUNDED_AUDIT_ELIGIBLE" and f["authority"] is False,"AUDIT_PLAN")
    marker=DURABLE/"reservations"/(t.sha(f["parent"])+".json")
    need(not marker.exists(),"ALREADY_RESERVED")
    write(marker,t.seal({"schema":"janus.counterfactual.r311i.reservation","run":f["run"],"attempt":f["attempt"],"parent":f["parent"],"audit_plan_sha256":f["sha256"],"max_updates":24,"authority":False}))
    print(marker)
def execute():
    f=read(ROOT/"counterfactual-plan.json");w=read(ROOT/"anticipatory-execution.json")
    need(t.verified(f) and t.verified(w) and run_identity(f) and f["witness_sha256"]==w["sha256"] and w["status"]=="HOLD_ENFORCED" and f["status"]=="BOUNDED_AUDIT_ELIGIBLE","AUDIT_BIND")
    a=f["audit"];marker=DURABLE/"reservations"/(t.sha(f["parent"])+".json")
    m=read(marker)
    need(t.verified(m) and run_identity(m) and m["audit_plan_sha256"]==f["sha256"] and m["max_updates"]==a["steps"]==24 and a["lr"]==.000015,"RESERVATION")
    remote=subprocess.check_output(["git","show","origin/main:"+marker.as_posix()])
    need(remote==marker.read_bytes(),"RESERVATION_NOT_DURABLE")
    need(filehash(PARENT)==f["parent"] and filehash("runtime/corpus/train.txt")==a["train_sha256"] and filehash("runtime/corpus/holdout.txt")==a["holdout_sha256"] and filehash("runtime/corpus/corpus_manifest.json")==a["manifest_sha256"],"AUDIT_INPUT")
    AUDIT.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,JANUS_NEURAL_ACTIVITY_DIR=str((AUDIT/"spans").resolve()),JANUS_NEURAL_ACTIVITY_SOURCE=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    cmd=[sys.executable,"-m","janus_model.train_registry","--train","runtime/corpus/train.txt","--holdout","runtime/corpus/holdout.txt","--corpus-manifest","runtime/corpus/corpus_manifest.json","--incumbent",str(PARENT),"--out",str(AUDIT/"candidate.pt"),"--receipt",str(AUDIT/"receipt.json"),"--steps","24","--batch-size","12","--lr",str(a["lr"]),"--seed",str(a["seed"]),"--continuity-dir",str(AUDIT/"continuity"),"--continuity-interval","40"]
    start=time.monotonic_ns()
    need(subprocess.run(cmd+["--stop-after","12"],env=env,timeout=180).returncode==75,"STOP")
    seal=read(AUDIT/"continuity/latest-receipt.json")["manifest_sha256"]
    need(subprocess.run(cmd+["--resume-seal",seal],env=env,timeout=180).returncode in (0,2),"RESUME")
    r=read(AUDIT/"receipt.json")
    need(r["parent_checkpoint_sha256"]==f["parent"] and r["source_digest"]==a["corpus"] and r["steps"]==24 and filehash(PARENT)==f["parent"],"OUTCOME")
    o=native.measure(r,native.trace(AUDIT/"continuity",r,AUDIT/"spans"))
    out=t.seal({"schema":"janus.counterfactual.r311i.observation.v1","run":f["run"],"attempt":f["attempt"],"parent":f["parent"],"audit_plan_sha256":f["sha256"],"reservation_sha256":m["sha256"],"witness_sha256":w["sha256"],"candidate":o,"actual_audit_updates":24,"audit_wall_ns":time.monotonic_ns()-start,"keep_control":"same parent, zero parameter updates, no separate training","opportunity_proxy":o["utility"],"status":"OBSERVED_BOUNDED_REJECTED_OPTION","counterfactual_saved_compute":None,"policy_effect":None,"scope":"real isolated 24-step candidate vs unchanged parent on same evaluation; not the blocked long profile; no reactive recovery cost or independent capability proof","authority":False,"gs_delta":0})
    write(ROOT/"counterfactual-observation.json",out)
    print("R311I_COUNTERFACTUAL_OBSERVATION",json.dumps(out,sort_keys=True),flush=True)
if __name__=="__main__":
    {"freeze":freeze,"reserve":reserve,"execute":execute}[sys.argv[1]]()
