"""Bounded audit of a rejected option; never authorizes production weights.
HOLD evidence is kept even when no counterfactual is measurable.
"""
import json,math,os,subprocess,sys,time,hashlib,tempfile
from pathlib import Path
from janus_model.extensions import temporal_address as t
from restored import ghost_rider_adversarial_challenger as ghost
from janus_model.algorithmic.topa_router import TOPAEpistemicRouter
from tools import temporal_causal_curiosity_r35 as native
from janus_model.train_registry import resolve_training_seed
ROOT=Path("runtime/temporal-allocation-r32")
PARENT=Path("janus_model/checkpoints/promoted.pt")
STATE=Path("janus_model/state/TEMPORAL_ALLOCATION_R32.json")
AUDIT=Path("runtime/counterfactual-r311i")
DURABLE=Path("janus_model/state/counterfactual-r311i")
RESEARCH_MAX_PER_PARENT=3
def research_marker(parent,audit):
    return DURABLE/"reservations-r54"/t.sha(parent)/(t.sha(audit["research_identity"])+".json")
def research_identity(parent,train,holdout,lr,seed,mode="EXPLORATION"):
    need(type(seed) is int and 0<=seed<=0x7FFFFFFF and mode in ("EXPLORATION","EXACT_REPLAY","MATCHED_COMPARISON"),"RESEARCH_SEED")
    return t.digest({"schema":"janus.research.identity.r56.v1","parent":parent,"train_sha256":train,"holdout_sha256":holdout,"lr":lr,"steps":24,"seed":seed,"seed_mode":mode,"batch_size":12})
def validate_seed(audit):
    seed,source=resolve_training_seed(1337)
    need(audit["seed_mode"]=="EXPLORATION" and audit["requested_seed"]==1337 and audit["seed"]==seed and audit["seed_derivation"]==source,"FROZEN_SEED_BINDING")
    return seed
def prior_reservations(parent):
    legacy=DURABLE/"reservations"/(t.sha(parent)+".json")
    root=DURABLE/"reservations-r54"/t.sha(parent)
    paths=sorted(root.glob("*.json"))
    for path in paths:
        q=read(path)
        need(t.verified(q) and q["parent"]==parent and q["authority"] is False and q["max_updates"]==24 and q["research_identity"]==path.stem,"RESEARCH_LEDGER")
    return len(paths)+int(legacy.exists())

def need(ok,why):
    if not ok:raise ValueError(why)
def read(p):return json.loads(Path(p).read_bytes())
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(t.canonical(x)+b"\n")
def filehash(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run_identity(x):return x["run"]==os.environ["GITHUB_RUN_ID"] and x["attempt"]==os.environ["GITHUB_RUN_ATTEMPT"]
# TOPA checks scientific admissibility, not hypothesis truth or utility.
# The original GHOST RIDER candidates remain intact and separately sealed.
TOPA_TESTS={
    "DIRECT_NEGATION":"On a verified held parent, compare the isolated bounded candidate against the unchanged parent using original MAAT; a passing candidate refutes universal harmfulness in this scope.",
    "ASSUMPTION_ATTACK":"Compare rates on matched real parent, corpus, seed, batches and evaluation; retain both gate outcomes and charged costs.",
    "ALTERNATIVE_CAUSAL_STORY":"Repeat matched interventions across independently held-out real corpus groups and generations; do not attribute unmatched differences to the method.",
    "MISSING_EVIDENCE":"Require a sealed pre-outcome plan, actual native receipt, original MAAT evaluation and measured research cost; absent observations remain UNKNOWN."
}
def topa_review(challenge,attacks,w,a,audit):
    need(t.verified(w) and t.verified(a) and w["admission_sha256"]==a["sha256"] and w["run"]==a["run"] and w["attempt"]==a["attempt"] and w["parent"]==a["parent"],"TOPA_ADMISSION_BINDING")
    router=TOPAEpistemicRouter()
    need([v["lane"] for v in attacks]==list(ghost.LANES),"GHOST_LANES")
    records=[]
    for v in attacks:
        lane=v["lane"]
        need(v==ghost.seal_candidate(challenge,lane,v["candidate_text"]),"GHOST_CANDIDATE_BINDING")
        envelope={"claim_id":"R311J:"+w["run"]+":"+w["attempt"]+":"+lane,
                  "origin_agent_id":"GHOST_RIDER","claim_text":v["candidate_text"],
                  "claim_kind":"HYPOTHESIS","evidence_class":"HYPOTHESIS_ONLY",
                  "status":"HYPOTHESIS_ONLY","provenance_channel":"MODEL_INFERENCE",
                  "firsthand_status":"NOT_APPLICABLE",
                  "source_pointers":["sha256:"+w["sha256"],"sha256:"+v["candidate_sha256"]],
                  "alternative_hypotheses":[challenge["claim"]]+[x["candidate_text"] for x in attacks if x["lane"]!=lane],
                  "falsification_tests":[TOPA_TESTS[lane]]}
        records.append({"lane":lane,"candidate_sha256":v["candidate_sha256"],
                        "envelope":envelope,"assessment":router.assess(envelope)})
    valid=all(x["assessment"]["admissible"] and not x["assessment"]["world_truth_implied"] for x in records)
    return t.seal({"schema":"janus.counterfactual_curiosity.topa.r311j.v1",
                   "witness_sha256":w["sha256"],"admission_sha256":a["sha256"],
                   "audit_sha256":t.digest(audit) if audit else None,
                   "records":records,"admissible_hypotheses":sum(x["assessment"]["admissible"] for x in records),
                   "all_admissible":valid,
                   "research_status":"BOUNDED_TEST_CANDIDATE" if valid and audit else "HOLD_UNMEASURED",
                   "expected_information_value":None,"calibrated_risk":None,"opportunity_rank":None,
                   "scope":"original TOPA claim validation; alternatives are hypotheses, not observations; no scoring or authority",
                   "authority":False})
def selective_review(f,w,a):
    """Choose operational disposition, not truth or estimated optimal utility."""
    from tools.key_resource_immunity import request_plan
    from tools.beacon_external_receiver import check
    key=request_plan("member:orchestrator","reasoning","selective-"+w["run"]+"-"+w["attempt"])
    check(key)
    need(key["status"]=="PLAN_ONLY" and key["paid_budget"]==0 and key["execution_authority"] is False and all(x["execution_authority"] is False for x in key["routes"]),"KEY_SELECTIVE")
    review=f["topa_review"];need(t.verified(review),"TOPA_SEAL")
    audit=f["audit"]
    # REALIZE is the already authorized native action, never a promotion
    # decision. Its authorization predates this observation. RESEARCH is
    # frozen before reserving any additional gradients. DEFER retains unknown.
    if a["allow_training"]:
        selected="REALIZE";reason="EXISTING_NATIVE_ADMISSION"
    elif w["status"]=="HOLD_ENFORCED" and f["status"]=="BOUNDED_AUDIT_ELIGIBLE" and audit and review["all_admissible"] is True and review["research_status"]=="BOUNDED_TEST_CANDIDATE":
        need(audit["steps"]==audit["max_updates"]==24 and audit["promotion_authority"] is False,"RESEARCH_BUDGET")
        selected="RESEARCH";reason="FALSIFIABLE_BOUNDED_RESEARCH_WITHOUT_PROMOTION"
    else:
        selected="DEFER";reason=f["reason"]
    return t.seal({"schema":"janus.selective_curiosity.r311k.v1","run":w["run"],"attempt":w["attempt"],"parent":w["parent"],"admission_sha256":a["sha256"],"witness_sha256":w["sha256"],"topa_sha256":review["sha256"],"key_plan":key,"selected":selected,"reason":reason,"options":{"REALIZE":{"eligible":a["allow_training"],"scope":"existing native admission, no added authority","expected_net_value":None},"RESEARCH":{"eligible":selected=="RESEARCH","additional_gradient_limit":24 if selected=="RESEARCH" else 0,"audit_sha256":t.digest(audit) if audit else None,"expected_information_value":None},"DEFER":{"eligible":True,"additional_gradient_limit":0,"opportunity_cost":None}},"selection_kind":"EVIDENCE_RULE_NOT_NEURAL_OR_ECONOMIC_OPTIMUM","full_cost_estimate":None,"calibrated_outcome_distribution":None,"external_execution":False,"paid_budget":0,"authority":False,"gs_delta":0})
def require_selective(f,w,a):
    q=f["selective_review"]
    need(t.verified(q) and q==selective_review(f,w,a) and q["selected"]=="RESEARCH","SELECTIVE_RESEARCH_GATE")
def require_topa(f,w,a):
    review=f["topa_review"]
    need(t.verified(review) and review==topa_review(f["challenge"],f["hypotheses"],w,a,f["audit"])
         and review["all_admissible"] is True and review["research_status"]=="BOUNDED_TEST_CANDIDATE",
         "TOPA_RESEARCH_GATE")
    require_selective(f,w,a)
# R3.11L: recover deferred research from existing durable receipts, not a
# second truth store. A context change requests reevaluation, not execution.
def hereditary_review(p,run,attempt):
    parent=p["parent"]
    t.sha(parent)
    archive=DURABLE/"observations"
    paths=[v for v in archive.glob("*/*/selective-curiosity.json")
           if v.parent.parent.name.isdecimal() and v.parent.name.isdecimal()
           and int(v.parent.parent.name)<int(run)]
    paths.sort(key=lambda v:(int(v.parent.parent.name),int(v.parent.name)),reverse=True)
    # Bounded read window; the original archive remains complete and immutable.
    limit=64
    prior=read(STATE)
    need(prior["seal"]==t.digest({k:v for k,v in prior.items() if k!="seal"}),"HEREDITARY_STATE")
    becoming=prior.get("becoming")
    parents={}
    if becoming is not None:
        need(t.verified(becoming),"HEREDITARY_BECOMING")
        for row in becoming["observations"]:
            if int(row["run"])>=int(run):continue
            before=t.sha(row["checkpoint_before"]);after=t.sha(row["checkpoint_after"])
            if before!=after:
                need(after not in parents or parents[after]==before,"HEREDITARY_ANCESTRY_CONFLICT")
                parents[after]=before
    ancestors=set()
    cursor=parent
    while cursor in parents:
        cursor=parents[cursor]
        need(cursor!=parent and cursor not in ancestors,"HEREDITARY_ANCESTRY_CYCLE")
        ancestors.add(cursor)
    topics={};dispositions=[];errors=[]
    for v in paths[:limit]:
        try:
            q=read(v);w=read(v.parent/"anticipatory-execution.json")
            a=read(v.parent/"method-admission.json");cf=read(v.parent/"counterfactual-plan.json")
            rid=v.parent.parent.name;aid=v.parent.name
            need(all(t.verified(z) and z["run"]==rid and z["attempt"]==aid and z["authority"] is False for z in (q,w,cf)) and t.verified(a) and a["run"]==rid and a["attempt"]==aid and a["promotion_authority"] is False,"HEREDITARY_SEALS")
            need(q["parent"]==w["parent"]==a["parent"]==cf["parent"] and cf["selective_review"]==q and cf["witness_sha256"]==w["sha256"]==q["witness_sha256"] and w["admission_sha256"]==a["sha256"]==q["admission_sha256"],"HEREDITARY_BINDING")
            review=cf["topa_review"]
            need(t.verified(review) and review["sha256"]==q["topa_sha256"] and review["witness_sha256"]==w["sha256"] and review["admission_sha256"]==a["sha256"] and review["authority"] is False,"HEREDITARY_TOPA")
            relation="SAME_PARENT" if q["parent"]==parent else "OBSERVED_ANCESTOR" if q["parent"] in ancestors else "OTHER_OR_UNVERIFIED_LINEAGE"
            need(q["selected"] in ("REALIZE","RESEARCH","DEFER"),"HEREDITARY_DISPOSITION")
            d={"run":rid,"attempt":aid,"sha256":q["sha256"],"parent":q["parent"],"relation":relation,"selected":q["selected"],"reason":q["reason"]}
            dispositions.append(d)
            if q["selected"]!="DEFER" or relation=="OTHER_OR_UNVERIFIED_LINEAGE":continue
            for item in review["records"]:
                ass=item["assessment"];env=item["envelope"]
                if ass["admissible"] is not True or ass["world_truth_implied"] is not False or env["evidence_class"]!="HYPOTHESIS_ONLY":continue
                lane=item["lane"]
                need(lane in ghost.LANES and env["falsification_tests"],"HEREDITARY_HYPOTHESIS")
                # Identity excludes run/checkpoint; provenance is retained separately.
                identity=t.digest({"lane":lane,"text":env["claim_text"],"tests":env["falsification_tests"]})
                rec=topics.setdefault(identity,{"id":identity,"lane":lane,"hypothesis":env["claim_text"],"falsification_tests":env["falsification_tests"],"sources":[],"status":"OPEN_UNMEASURED","value":None})
                rec["sources"].append({**d,"candidate_sha256":item["candidate_sha256"],"topa_sha256":review["sha256"]})
        except (ValueError,KeyError,TypeError,OSError) as exc:
            errors.append({"run":v.parent.parent.name,"attempt":v.parent.name,"error":type(exc).__name__,"reason":str(exc)[:120]})
    novelty=p.get("novel_training_hashes")
    # A new run, changing receipt count, or aggregate registry revision is
    # not new evidence. Freeze exact train-set identity and verified paired
    # outcomes from prior actual native feedback. No future rows in AKINATOR.
    training_set=p.get("train_record_set_sha256")
    if training_set is not None:t.sha(training_set)
    history={e["run"]:e for e in prior["history"] if int(e["run"])<int(run)}
    pairs={}
    for v in prior.get("curiosity_history",[]):
        e=history.get(v["run"])
        if e is None or v["parent"]!=parent or v["status"]!="MATCHED_LOCAL_METHOD_PAIR":continue
        need(v["seal"]==t.digest({k:x for k,x in v.items() if k!="seal"})==e["causal_curiosity_seal"] and v["baseline"]["receipt_sha256"]==e["receipt_sha256"] and v["baseline"]["batch_sha256"]==v["alternative"]["batch_sha256"] and v["paired_updates"]==48,"MATURATION_PAIR")
        # Distinct actual content; repeat runs on the same bytes aren't new groups.
        key=t.sha(v["corpus_bytes_sha256"])
        pairs.setdefault(key,{"corpus":key,"source_pair":v["seal"],"gate":v["alternative"]["gate_pass"],"delta":v["delta_candidate_utility"]})
    prerequisites={
      "DIRECT_NEGATION":["ISOLATED_CANDIDATE_EVALUATION","VERIFIED_PARENT_RETENTION"],
      "ASSUMPTION_ATTACK":["MATCHED_METHOD_COMPARISON","COMPARABLE_RESOURCE_METROLOGY"],
      "ALTERNATIVE_CAUSAL_STORY":["FRESH_CORPUS_GROUPS","CROSS_GENERATION_REPLICATION"],
      "MISSING_EVIDENCE":["DURABLE_PREOUTCOME_AND_OUTCOME","INDEPENDENT_VERIFICATION"]}
    for rec in topics.values():
        facts={"parent":parent,"train_record_set_sha256":training_set,"matched_target_content_groups":sorted(pairs),"verified_capability_vector":None}
        fp=t.digest({"question":rec["id"],"context":facts}) if training_set is not None else None
        triggers=[]
        rec["maturation"]={"context":facts,"fingerprint":fp,"hypothesized_prerequisites":prerequisites[rec["lane"]],"observed_pair_sources":list(pairs.values()),"predicted_value_change":None,"capability_condition_value":None,"status":"UNKNOWN_UNCALIBRATED","authority":False}
        if fp is None:
            rec["status"]="DEFER_CONTEXT_IDENTITY_MISSING"
        else:
            mark=DURABLE/"maturation"/rec["id"]/(fp+".json")
            if mark.exists():
                m=read(mark)
                need(t.verified(m) and m["question_id"]==rec["id"] and m["context_fingerprint"]==fp and m["context"]==facts and m["authority"] is False,"MATURATION_MARKER")
                if int(m["run"])<int(run):
                    src=archive/m["run"]/m["attempt"]/"counterfactual-plan.json"
                    old=read(src);need(t.verified(old) and old["sha256"]==m["source_plan_sha256"],"MATURATION_SOURCE")
                    h=old["hereditary_review"];need(t.verified(h) and any(x["id"]==rec["id"] and x["maturation"]["fingerprint"]==fp for x in h["unresolved_hypotheses"]),"MATURATION_SOURCE_TOPIC")
                    rec["maturation"]["prior_marker_sha256"]=m["sha256"]
                    rec["status"]="DEFER_ALREADY_REVIEWED_CONTEXT"
                else:rec["status"]="DEFER_CONTEXT_MARKER_NOT_EARLIER"
            else:
                if any(s["relation"]=="OBSERVED_ANCESTOR" for s in rec["sources"]):triggers.append("CHECKPOINT_ANCESTRY_CHANGED")
                if type(novelty) is int and novelty>0:triggers.append("NOVEL_TRAIN_RECORD_SET")
                if pairs:triggers.append("MATCHED_TARGET_CONTENT_EVIDENCE_PRESENT")
                rec["status"]="REASSESS_EVIDENCE" if triggers and not errors else "DEFER_UNMEASURED_CONTEXT"
                rec["maturation"]["register_context"]=True
        rec["reevaluation_triggers"]=triggers
    return t.seal({"schema":"janus.hereditary_curiosity.r311m.v1","run":run,"attempt":attempt,"parent":parent,
                   "source_state_seal":prior["seal"],"archive_paths_found":len(paths),"read_limit":limit,
                   "window_truncated":len(paths)>limit,"verified_dispositions":dispositions,"read_errors":errors,
                   "unresolved_hypotheses":list(topics.values()),"novel_training_hashes":novelty,
                   "status":"READBACK_PARTIAL_HOLD" if errors else "READBACK_OBSERVED" if dispositions else "HOLD_NO_PRIOR_DISPOSITIONS",
                   "scope":"bounded prior receipt readback; static Ghost Rider hypotheses not agent-generated questions; triggers are advisory, not measured value or renewed authorization",
                   "authority":False,"gs_delta":0})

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
        manifest=read("runtime/corpus/corpus_manifest.json")
        need(manifest["source_digest"]==p["corpus"],"CORPUS")
        train=filehash("runtime/corpus/train.txt");holdout=filehash("runtime/corpus/holdout.txt")
        need(Path("runtime/corpus/train.txt").stat().st_size>0 and Path("runtime/corpus/holdout.txt").stat().st_size>0,"EMPTY_CORPUS")
        existing=prior_reservations(p["parent"])
        # Research may start without a positive result. Do not replay identical
        # parent/data/profile or spend an unbounded budget on the same parent.
        rates=(.000015,.00003,.0000075)
        seed,seed_source=resolve_training_seed(1337)
        choices=[(lr,research_identity(p["parent"],train,holdout,lr,seed)) for lr in rates]
        choices=[(lr,i) for lr,i in choices if not research_marker(p["parent"],{"research_identity":i}).exists()]
        if existing>=RESEARCH_MAX_PER_PARENT:result["reason"]="PARENT_RESEARCH_BUDGET_EXHAUSTED"
        elif not choices:result["reason"]="MATCHED_RESEARCH_ALREADY_RESERVED"
        else:
            lr,ident=choices[0]
            result.update(status="BOUNDED_AUDIT_ELIGIBLE",reason="BOUNDED_RESEARCH_DOES_NOT_REQUIRE_POSITIVE_TARGET_EVIDENCE",audit={"action":"REFLECT","source_pair":None,"source_run":None,"lr":lr,"steps":24,"control":"KEEP_NO_UPDATE","train_sha256":train,"holdout_sha256":holdout,"manifest_sha256":filehash("runtime/corpus/corpus_manifest.json"),"corpus":p["corpus"],"seed":seed,"requested_seed":1337,"seed_mode":"EXPLORATION","seed_derivation":seed_source,"max_updates":24,"promotion_authority":False,"research_identity":ident,"parent_reservation_limit":RESEARCH_MAX_PER_PARENT,"prior_reservations":existing})
    result["topa_review"]=topa_review(challenge,attacks,w,a,result["audit"])
    if not result["topa_review"]["all_admissible"]:
        result.update(status="HOLD_UNMEASURED",reason="TOPA_HYPOTHESIS_REJECTED",audit=None)
        result["topa_review"]=topa_review(challenge,attacks,w,a,None)
    result["selective_review"]=selective_review(result,w,a)
    if p:
        try:
            result["hereditary_review"]=hereditary_review(p,w["run"],w["attempt"])
        except (ValueError,KeyError,TypeError,OSError) as exc:
            result["hereditary_review"]=t.seal({"schema":"janus.hereditary_curiosity.r311l.v1","run":w["run"],"attempt":w["attempt"],"parent":w["parent"],"status":"HOLD_READBACK","error":type(exc).__name__,"reason":str(exc)[:120],"authority":False,"gs_delta":0})
        print("R311L_HEREDITARY",json.dumps({k:v for k,v in result["hereditary_review"].items() if k not in ("verified_dispositions","unresolved_hypotheses")},sort_keys=True),flush=True)
    # Preserve the pre-training knowledge-use diagnostic even when gradients
    # were held. A missing diagnostic is not a negative readiness label.
    result["epistemic_readiness"]={"status":"UNKNOWN_NO_VERIFIED_DIAGNOSTIC","observation":None,"authority":False}
    if p and (ROOT/"readiness-observation.json").exists():
        try:
            o=read(ROOT/"readiness-observation.json");rplan=read(ROOT/"readiness-plan.json")
            need(t.verified(o) and t.verified(rplan) and run_identity(o) and run_identity(rplan)
                 and o["parent"]==rplan["parent"]==p["parent"]
                 and o["plan_sha256"]==rplan["plan_sha256"]==t.digest(p)
                 and o["readiness_plan_sha256"]==rplan["sha256"] and o["authority"] is False
                 and rplan["authority"] is False and o["gradient_updates"]==0,"R311N_READINESS_BINDING")
            result["epistemic_readiness"]={"status":"OBSERVED_NARROW_DIAGNOSTIC","observation":o,"plan":rplan,"authority":False}
        except (ValueError,KeyError,TypeError,OSError) as exc:
            result["epistemic_readiness"]={"status":"UNKNOWN_INVALID_DIAGNOSTIC","error":type(exc).__name__,"reason":str(exc)[:120],"observation":None,"authority":False}
    result["epistemic_resonance"]={"status":"UNKNOWN_NO_VERIFIED_PAIRED_DIAGNOSTIC","observation":None,"authority":False}
    if p and (ROOT/"resonance-observation.json").exists():
        try:
            x=read(ROOT/"resonance-observation.json");xp=read(ROOT/"resonance-plan.json")
            current=result["epistemic_readiness"]
            need(current["status"]=="OBSERVED_NARROW_DIAGNOSTIC" and t.verified(x) and t.verified(xp) and run_identity(x) and run_identity(xp)
                 and x["parent"]==xp["parent"]==p["parent"] and x["ancestor"]==xp["ancestor"]
                 and x["resonance_plan_sha256"]==xp["sha256"] and x["current_readiness_sha256"]==current["observation"]["sha256"]
                 and x["readiness_plan_sha256"]==xp["readiness_plan_sha256"]==current["plan"]["sha256"]
                 and x["suite_sha256"]==xp["suite_sha256"]==current["plan"]["suite_sha256"]
                 and x["gradient_updates"]==0 and x["authority"] is False and xp["authority"] is False,"R311O_RESONANCE_BINDING")
            result["epistemic_resonance"]={"status":"OBSERVED_PAIRED_DIAGNOSTIC","observation":x,"plan":xp,"authority":False}
        except (ValueError,KeyError,TypeError,OSError) as exc:
            result["epistemic_resonance"]={"status":"UNKNOWN_INVALID_PAIRED_DIAGNOSTIC","error":type(exc).__name__,"reason":str(exc)[:120],"observation":None,"authority":False}
    out=t.seal(result);write(ROOT/"counterfactual-plan.json",out)
    write(ROOT/"selective-curiosity.json",result["selective_review"])
    print("R311K_SELECTIVE",json.dumps({k:v for k,v in result["selective_review"].items() if k!="key_plan"},sort_keys=True),flush=True)
    print("R311I_COUNTERFACTUAL_PLAN",json.dumps({k:v for k,v in out.items() if k not in ("challenge","hypotheses")},sort_keys=True),flush=True)
def reserve():
    f=read(ROOT/"counterfactual-plan.json")
    need(t.verified(f) and run_identity(f) and f["status"]=="BOUNDED_AUDIT_ELIGIBLE" and f["authority"] is False,"AUDIT_PLAN")
    w=read(ROOT/"anticipatory-execution.json");a=read(ROOT/"method-admission.json")
    need(t.verified(w) and t.verified(a) and run_identity(w) and run_identity(a)
         and f["witness_sha256"]==w["sha256"] and w["admission_sha256"]==a["sha256"],"TOPA_WITNESS_BINDING")
    require_topa(f,w,a)
    audit=f["audit"]
    marker=research_marker(f["parent"],audit)
    need(audit["research_identity"]==research_identity(f["parent"],audit["train_sha256"],audit["holdout_sha256"],audit["lr"],validate_seed(audit),audit["seed_mode"]),"RESEARCH_IDENTITY")
    need(not marker.exists() and prior_reservations(f["parent"])<RESEARCH_MAX_PER_PARENT,"ALREADY_RESERVED_OR_BUDGET")
    write(marker,t.seal({"schema":"janus.counterfactual.r311i.reservation","run":f["run"],"attempt":f["attempt"],"parent":f["parent"],"audit_plan_sha256":f["sha256"],"selective_sha256":f["selective_review"]["sha256"],""research_identity":audit["research_identity"],"training_seed":audit["seed"],"seed_mode":audit["seed_mode"],"max_updates":24,"authority":False}))
    # Reserve against the latest remote tree without touching the worktree or
    # bypassing concurrent writers. Parent and total budget are rechecked.
    def git(*args,env=None,input=None):
        return subprocess.check_output(["git",*args],env=env,input=input,timeout=90)
    with tempfile.TemporaryDirectory(prefix="janus-research-index-",dir=os.environ["RUNNER_TEMP"]) as tmp:
        idx=Path(tmp)/"index"; env=dict(os.environ,GIT_INDEX_FILE=str(idx)); data=marker.read_bytes()
        for _ in range(3):
            git("fetch","origin","main")
            base=git("rev-parse","origin/main").decode().strip()
            state=json.loads(git("show",base+":janus_model/state/JANUS_MODEL_STATE.json"))
            need(state["checkpoint_sha256"]==f["parent"],"REMOTE_PARENT_CHANGED")
            remote=git("ls-tree","-r","--name-only",base,"--",marker.parent.as_posix()).decode().splitlines()
            legacy=git("ls-tree",base,"--",(DURABLE/"reservations"/(f["parent"]+".json")).as_posix())
            need(marker.as_posix() not in remote and len(remote)+int(bool(legacy))<RESEARCH_MAX_PER_PARENT,"REMOTE_RESERVATION_BUDGET")
            if idx.exists():idx.unlink()
            git("read-tree",base,env=env)
            blob=git("hash-object","-w","--stdin",input=data).decode().strip()
            git("update-index","--add","--cacheinfo","100644,"+blob+","+marker.as_posix(),env=env)
            tree=git("write-tree",env=env).decode().strip()
            commit=git("-c","user.name=janus-nimb-durability","-c","user.email=janus-nimb-durability@users.noreply.github.com","commit-tree",tree,"-p",base,"-m",f"Reserve isolated native research {f['run']}").decode().strip()
            need(git("diff-tree","--no-commit-id","--name-only","-r",base,commit).decode().splitlines()==[marker.as_posix()],"RESERVATION_WRITE_SCOPE")
            if subprocess.run(["git","push","origin",commit+":refs/heads/main"],timeout=90).returncode==0:
                git("fetch","origin","main")
                need(git("show","origin/main:"+marker.as_posix())==data,"RESERVATION_READBACK")
                print("R54_RESEARCH_RESERVATION_MAIN_READBACK=PASS",flush=True)
                return
        raise ValueError("RESERVATION_PUSH_HOLD")
def execute():
    f=read(ROOT/"counterfactual-plan.json");w=read(ROOT/"anticipatory-execution.json")
    need(t.verified(f) and t.verified(w) and run_identity(f) and f["witness_sha256"]==w["sha256"] and w["status"]=="HOLD_ENFORCED" and f["status"]=="BOUNDED_AUDIT_ELIGIBLE","AUDIT_BIND")
    admission=read(ROOT/"method-admission.json")
    need(t.verified(admission) and run_identity(admission) and w["admission_sha256"]==admission["sha256"],"TOPA_ADMISSION_BINDING")
    require_topa(f,w,admission)
    a=f["audit"];marker=research_marker(f["parent"],a)
    m=read(marker)
    need(t.verified(m) and run_identity(m) and m["audit_plan_sha256"]==f["sha256"] and m["selective_sha256"]==f["selective_review"]["sha256"] and m["max_updates"]==a["steps"]==24 and a["lr"] in (.000015,.00003,.0000075) and m["research_identity"]==a["research_identity"]==research_identity(f["parent"],a["train_sha256"],a["holdout_sha256"],a["lr"],validate_seed(a),a["seed_mode"]),"RESERVATION")
    need(m["training_seed"]==a["seed"] and m["seed_mode"]==a["seed_mode"],"RESERVATION_SEED")
    remote=subprocess.check_output(["git","show","origin/main:"+marker.as_posix()])
    need(remote==marker.read_bytes(),"RESERVATION_NOT_DURABLE")
    need(filehash(PARENT)==f["parent"] and filehash("runtime/corpus/train.txt")==a["train_sha256"] and filehash("runtime/corpus/holdout.txt")==a["holdout_sha256"] and filehash("runtime/corpus/corpus_manifest.json")==a["manifest_sha256"],"AUDIT_INPUT")
    AUDIT.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,JANUS_NEURAL_ACTIVITY_DIR=str((AUDIT/"spans").resolve()),JANUS_NEURAL_ACTIVITY_SOURCE=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    cmd=[sys.executable,"-m","janus_model.train_registry","--train","runtime/corpus/train.txt","--holdout","runtime/corpus/holdout.txt","--corpus-manifest","runtime/corpus/corpus_manifest.json","--incumbent",str(PARENT),"--out",str(AUDIT/"candidate.pt"),"--receipt",str(AUDIT/"receipt.json"),"--steps","24","--batch-size","12","--lr",str(a["lr"]),"--seed",str(a["seed"]),"--exact-seed","--continuity-dir",str(AUDIT/"continuity"),"--continuity-interval","40"]
    env["JANUS_TRAINING_SCOPE"]="ISOLATED_NATIVE_RESEARCH_NO_PROMOTION"
    cmd=[sys.executable,"tools/janus_terminal_training_relay.py","24",str(a["lr"]),"--",*cmd]
    start=time.monotonic_ns()
    need(subprocess.run(cmd+["--stop-after","12"],env=env,timeout=240).returncode==75,"STOP")
    seal=read(AUDIT/"continuity/latest-receipt.json")["manifest_sha256"]
    need(subprocess.run(cmd+["--resume-seal",seal],env=env,timeout=240).returncode in (0,2),"RESUME")
    r=read(AUDIT/"receipt.json")
    need(r["parent_checkpoint_sha256"]==f["parent"] and r["source_digest"]==a["corpus"] and r["steps"]==24 and r["training_seed"]==a["seed"] and r["training_seed_source"]=="CLI_FROZEN_EXACT" and filehash(PARENT)==f["parent"],"OUTCOME")
    o=native.measure(r,native.trace(AUDIT/"continuity",r,AUDIT/"spans"))
    out=t.seal({"schema":"janus.counterfactual.r311i.observation.v1","run":f["run"],"attempt":f["attempt"],"parent":f["parent"],"audit_plan_sha256":f["sha256"],"reservation_sha256":m["sha256"],"selective_sha256":f["selective_review"]["sha256"],"witness_sha256":w["sha256"],"candidate":o,"research_identity":a["research_identity"],"research_lr":a["lr"],"training_seed":a["seed"],"seed_mode":a["seed_mode"],"production_checkpoint_unchanged":True,"production_promotion":False,"actual_audit_updates":24,"audit_wall_ns":time.monotonic_ns()-start,"keep_control":"same parent, zero parameter updates, no separate training","opportunity_proxy":o["utility"],"net_opportunity_value":None,"independent_ego_attestation":None,"status":"OBSERVED_BOUNDED_REJECTED_OPTION","counterfactual_saved_compute":None,"policy_effect":None,"scope":"real isolated 24-step candidate vs unchanged parent on same evaluation; not the blocked long profile; no reactive recovery cost or independent capability proof","authority":False,"gs_delta":0})
    write(ROOT/"counterfactual-observation.json",out)
    print("R311I_COUNTERFACTUAL_OBSERVATION",json.dumps(out,sort_keys=True),flush=True)
    print("R54_NATIVE_RESEARCH_UPDATES=24;PRODUCTION_PROMOTION=FALSE",flush=True)
if __name__=="__main__":
    {"freeze":freeze,"reserve":reserve,"execute":execute}[sys.argv[1]]()
