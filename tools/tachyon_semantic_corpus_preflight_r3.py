"""Representation invariance R1 / TACHYON: real measured comparator corpus.

No trainer, synthetic observations, new model, scheduler or exam archive.
Existing R1 source and temporal anchor, R2 reference methods and Native scoring.
Dec26 review-only candidate, post-G68-publication Dec27 open diagnosis.
Separate source, target-free prompts and frozen-checkpoint witnesses.
"""
import datetime as dt
import math
import statistics as st
import sys
from fractions import Fraction
from pathlib import Path
from tools import tachyon_temporal_anchor_r1 as r
from tools import tachyon_temporal_anchor_r2 as choice
from janus_model.extensions import tachyon_causal_memory as tc, temporal_address as t

SCHEMA="janus.representation_invariance.temporal_choice.preflight.r1"
WINDOWS=(("2026-12-26","2026-12-27"),("2026-12-27","2026-12-28"))
CUTOFF="2026-12-27T15:35:12Z"   # G68 producer completion; actual API run 52130957126
PARENTS={"G67":"f1c46522f87171c0480ace9b8a4aa004c75f38f228663a62af252cec7572c3ba",
         "G68-NEW":"955f45f84e4ed7c1b98ce8fb1ca8d2d5eeac19fae5d7adf6539f215ea809bd5a"}
PAIRS=(("r37","short"),("r37","last"),("short","last"))
SCALE=1000000

def context():
    return dict(choice.ctx(),semantic_code_sha256=r.sha(Path(__file__).read_bytes()))

def views(pair):
    # Numeric measurements in the prompt are information known only after
    # outcome settlement. This is a comparator, not a future prediction.
    x,y=pair
    r.require(type(x) is int and type(y) is int and 0<=x<=SCALE and 0<=y<=SCALE and x!=y,"PAIR")
    out=[]
    for mode in ("fixed","integer"):
        for swapped in (False,True):
            a,b=(y,x) if swapped else (x,y)
            fmt=(lambda v:f"{v//SCALE}.{v%SCALE:06d}") if mode=="fixed" else str
            prompt=f"Measured error. Lower is better. A={fmt(a)} B={fmt(b)}. Choose A or B:"
            out.append(dict(format=mode,swapped=swapped,prompt=prompt,label="A" if a<b else "B"))
    return out

def exact_probs(prior):
    def empirical(rows):return Fraction(1+sum(x["conclusion"]=="success" for x in rows),2+len(rows))
    return {"r37":empirical(prior),"short":empirical(prior[-3:]),
            "last":Fraction(3 if prior[-1]["conclusion"]=="success" else 1,4)}

def build(src):
    actual=r.stamp(src["replay_issued_at"]); seen=set(); keys=set()
    training=[];diagnostic=[];holds={};raw_groups=[]
    def hold(reason):holds[reason]=holds.get(reason,0)+1
    for w in sorted(src["windows"],key=lambda x:(x["start"],x["workflow"])):
        if w["status"]!="READBACK_COMPLETE_API_SCOPE":hold("SOURCE_"+w["status"]);continue
        raw={str(x["id"]):x for x in w["rows"] if r.eligible(x)}
        history=[r.event(x,w["workflow"]) for x in raw.values()]
        is_train=w["start"]==WINDOWS[0][0]
        for hour in (range(4,23) if is_train else range(16,23)):
            cutoff=r.day(w["start"])+dt.timedelta(hours=hour)
            if not is_train:r.require(cutoff>r.stamp(CUTOFF),"DIAGNOSTIC_CHRONOLOGY")
            anchor=tc.freeze_temporal_anchor(history,as_of=r.iso(cutoff),
                replay_issued_at=r.iso(actual),horizon_seconds=3600)
            prior=[raw[x] for x in anchor["known_event_ids"]][-12:]
            if len(prior)<3:hold("HOLD_PREFIX");continue
            r.require(all(r.stamp(x["updated_at"])<=cutoff for x in prior),"PREFIX_FUTURE")
            y,status=r.target(w,cutoff,1)
            if not y:hold(status);continue
            ident=w["workflow"],y["id"]
            if ident in seen:hold("DUPLICATE_REAL_TARGET");continue
            seen.add(ident)
            r.require(r.stamp(y["updated_at"])<=actual,"OUTCOME_NOT_SETTLED")
            probs=exact_probs(prior)
            # Predeclared pair by clock hour, never by outcome or score.
            methods=PAIRS[hour%3]
            obs=int(y["conclusion"]=="success")
            errors=[(probs[m]-obs)**2 for m in methods]
            ints=[round(v*SCALE) for v in errors]
            if ints[0]==ints[1]:hold("TIED_OR_ROUNDING_TIE");continue
            key=t.digest(sorted(ints))
            raw_groups.append(dict(split="candidate" if is_train else "diagnostic",
                workflow=w["workflow"],target_success=bool(obs),semantic_key=key))
            # No identical numeric semantic pair crossing or within groups.
            if key in keys:hold("SEMANTIC_PAIR_DUPLICATE");continue
            keys.add(key)
            root=r.event(y,w["workflow"])
            gid=t.digest(dict(target=root["sha256"],anchor=anchor["sha256"],methods=list(methods)))
            row=dict(group=gid,semantic_key=key,workflow=w["workflow"],cutoff=r.iso(cutoff),
                source_target_event=root,source_anchor=anchor,target_success=bool(obs),
                methods=list(methods),measured_error_numerators=[v.numerator for v in errors],
                measured_error_denominators=[v.denominator for v in errors],
                quantized_errors=ints,views=views(ints))
            (training if is_train else diagnostic).append(row)
    return training,diagnostic,holds,raw_groups

def summaries(rows):
    return dict(groups=len(rows),views=sum(len(r["views"]) for r in rows),
        outcome_success=sum(x["target_success"] for x in rows),
        outcome_failure=sum(not x["target_success"] for x in rows),
        by_workflow={w:sum(x["workflow"]==w for x in rows) for w in r.WORKFLOWS},
        label_counts={a:sum(v["label"]==a for x in rows for v in x["views"]) for a in "AB"})

def prepare(out):
    actual=dt.datetime.now(r.UTC);windows=[]
    for start,end in WINDOWS:
        r.require(r.day(end)<actual,"WINDOW_NOT_HISTORICAL")
        for wf in r.WORKFLOWS:windows.append(r.fetch_window(wf,start,end))
    source=r.write(out/"source.json",dict(schema=SCHEMA+".source",**context(),
        replay_issued_at=r.iso(actual),windows=windows))
    train,diag,holds,raw=build(source)
    cand=r.write(out/"candidate.json",dict(schema=SCHEMA+".candidate",**context(),
        source_sha256=source["sha256"],status="REAL_COMPARATOR_CORPUS_INTAKE_HOLD",
        groups=train,summary=summaries(train),training_admitted=False,
        independent_source_exclusion=False,target_kind="ALREADY_MEASURED_REFERENCE_ERROR_COMPARISON",
        synthetic_observations=0,derived_views_are_independent=False))
    # No source outcome, identity, label, source/shadow candidate digest or
    # error winner is exported in the model input except visible measurements.
    prompts=[dict(group=x["group"],prompts=[v["prompt"] for v in x["views"]]) for x in diag]
    r.write(out/"diagnostic-projection.json",dict(schema=SCHEMA+".diagnostic_projection",
        groups=prompts,scope="OPEN_POST_G68_COMPARATOR_DIAGNOSIS_NOT_MAAT"))
    print("SEMANTIC_CORPUS",len(train),len(diag),sum(len(w["rows"]) for w in windows),flush=True)

def native(inp,out,founder,descendant):
    p=r.load(inp)
    r.require(p["schema"]==SCHEMA+".diagnostic_projection","PROJECTION")
    import torch
    from janus_model.checkpoint_admission import preflight
    from janus_model.train_registry import load_checkpoint
    from janus_model.decision import continuation_avg_nll
    from janus_model.model import ByteTokenizer
    torch.set_num_threads(1);witness={};calls=0
    for name,path in zip(PARENTS,(founder,descendant)):
        digest=preflight(path,expected_sha256=PARENTS[name])
        model,_=load_checkpoint(path,expected_sha256=digest)
        model.eval();rows=[]
        for item in p["groups"]:
            r.require(set(item)=={"group","prompts"} and len(item["prompts"])==4,"PROMPT_SHAPE")
            scores=[]
            for prompt in item["prompts"]:
                r.require(len(ByteTokenizer.encode(prompt,bos=True))+1<=model.config.context_length,"CONTEXT")
                r.require(all(len(ByteTokenizer.encode(a,eos=False))==1 for a in "AB"),"LABEL_TOKEN")
                losses={a:continuation_avg_nll(model,prompt,a) for a in "AB"}
                r.require(all(math.isfinite(x) for x in losses.values()),"FINITE")
                scores.append(dict(prompt_sha256=r.sha(prompt.encode()),nll=losses))
                calls+=2
            rows.append(dict(group=item["group"],scores=scores))
        r.require(preflight(path,expected_sha256=digest)==digest,"CHECKPOINT_MUTATION")
        witness[name]=dict(checkpoint_sha256=digest,rows=rows);del model
    r.write(out/"native.json",dict(schema=SCHEMA+".native",**context(),projection_sha256=p["sha256"],
         checkpoints=witness,model_forward_calls=calls,gradient_updates=0,
         scope="SEQUENTIAL_READ_ONLY_HISTORICAL_LINEAGE_DIAGNOSTICS"))

def evaluate(src,candidate,proj,nat,out):
    s,c,p,n=map(r.load,(src,candidate,proj,nat))
    train,diag,holds,raw=build(s)
    r.require(c["groups"]==train and c["source_sha256"]==s["sha256"] and c["summary"]==summaries(train),"CANDIDATE_REPLAY")
    r.require(p["groups"]==[dict(group=x["group"],prompts=[v["prompt"] for v in x["views"]]) for x in diag],"PROMPT_REPLAY")
    r.require(n["projection_sha256"]==p["sha256"] and n["gradient_updates"]==0,"NATIVE_BINDING")
    for x in (s,c,n):
        for k in ("run_id","run_attempt","checkout_sha","code_sha256","r2_code_sha256","semantic_code_sha256"):
            r.require(x[k]==context()[k],"RUN_BINDING")
    r.require(not {x["semantic_key"] for x in train}&{x["semantic_key"] for x in diag},"SEMANTIC_OVERLAP")
    r.require(not {x["source_target_event"]["event_id"] for x in train}&{x["source_target_event"]["event_id"] for x in diag},"TARGET_OVERLAP")
    groups={x["group"]:x for x in diag};metrics={};correct_ids={}
    r.require(set(n["checkpoints"])==set(PARENTS),"LINEAGE_NAMES")
    calls=0
    for name,ck in n["checkpoints"].items():
        r.require(ck["checkpoint_sha256"]==PARENTS[name],"CHECKPOINT_IDENTITY")
        rows={x["group"]:x for x in ck["rows"]}
        r.require(len(rows)==len(ck["rows"]) and set(rows)==set(groups),"GROUP_BINDING")
        strict=[];correct=0;invariant=0
        for gid,x in groups.items():
            scores=rows[gid]["scores"]
            r.require(len(scores)==4,"SCORE_COUNT")
            labels=[]; semantic=[]
            for v,q in zip(x["views"],scores):
                r.require(q["prompt_sha256"]==r.sha(v["prompt"].encode()) and set(q["nll"])==set("AB")
                    and all(math.isfinite(a) for a in q["nll"].values()),"SCORE_BINDING")
                a,b=(q["nll"][k] for k in "AB")
                label="A" if a<b else ("B" if b<a else None)
                labels.append(label);correct+=int(label==v["label"])
                semantic.append(None if label is None else (int(label=="B")^int(v["swapped"])))
                calls+=2
            strict.append(all(a==v["label"] for a,v in zip(labels,x["views"])))
            invariant+=int(None not in semantic and len(set(semantic))==1)
        correct_ids[name]={gid for gid,ok in zip(groups,strict) if ok}
        metrics[name]=dict(groups=len(groups),strict_correct_groups=sum(strict),semantic_invariant_groups=invariant,
                           correct_views=correct,total_views=4*len(groups))
    r.require(calls==n["model_forward_calls"],"CALL_COUNT")
    result=r.write(out/"result.json",dict(schema=SCHEMA+".result",**context(),
        status="REAL_SEMANTIC_CORPUS_AND_EXISTING_LINEAGE_DIAGNOSTIC_REVIEW_HOLD",synthetic_observations=0,
        source_sha256=s["sha256"],candidate_sha256=c["sha256"],projection_sha256=p["sha256"],native_sha256=n["sha256"],
        source_count=sum(len(w["rows"]) for w in s["windows"]),source_windows=[{k:v for k,v in w.items() if k!="rows"}|{"rows_count":len(w["rows"])} for w in s["windows"]],
        candidate=summaries(train),diagnostic=summaries(diag),raw_distinct_nontied_groups=len(raw),hold_counts=holds,
        metrics=metrics,strict_g67_retained_in_g68=len(correct_ids["G67"]&correct_ids["G68-NEW"]),
        strict_g68_new=len(correct_ids["G68-NEW"]-correct_ids["G67"]),model_forward_calls=calls,
        model_sha256=PARENTS,gradient_updates=0,training_admitted=False,independent_exam=False,
        candidate_source_exclusion_proven=False,ocean_intake="REVIEW_ONLY_NOT_ADMITTED",
        native_trainer_compatibility="HOLD_EXISTING_LIVE_TRAINER_SF_TASK_NOT_COMPARATOR_AB",
        inheritance_scope="EXISTING_FROZEN_G67_G68_OPEN_DIAGNOSTIC_NOT_NEW_SKILL_TRAINING",
        targets_exported_to_native=False,limitations=[
            "Derived label-order and numeric-format views of actual measured forecast errors are not independent events.",
            "This is observed-error comparison, not prediction or proof of organ routing.",
            "Public post-G68 development diagnostic, not sealed independent MAAT.",
            "Current API updated_at is an availability proxy; no contemporaneous attestation.",
            "No independent candidate source exclusion or comparator trainer approval; no weights, optimizer, RNG, or promotion changes."]))
    print("SEMANTIC_RESULT",metrics,flush=True)


# R35 extends the existing semantic preflight to the actual R2 anchor task.
# Prior R34 was open research; its observed targets are development candidates,
# never a sealed exam. New target window is predeclared and starts after R34.
ANCHOR_SCHEMA=SCHEMA+".anchor_r35"
R34_RAW="15922c2ae7935295a61596bf95c7f6b4bff83e240e5082303c12c5369ed879de"
R34_SEAL="765ebddf6e7a32325b565b1a2e0592105477bdd476ae4549975e6cfa64bc1055"
FRESH_START="2026-12-29T00:00:00Z"
FRESH_END="2026-12-29T08:00:00"
FRESH_SCOPE="R35_NEW_TARGETS_AFTER_R34"

def anchor_prompt_case(case):
    return dict(id=case["id"],options=[dict(age_hours=o["age_hours"],prefix=o["prefix"]) for o in case["options"]])

def anchor_semantic_key(case):
    return t.digest(case["options"])

def anchor_groups(old,fresh):
    # R34 raw reconstruction is exact (existing r.write format).
    import json
    raw=(json.dumps(old,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    r.require(r.sha(raw)==R34_RAW and t.verified(old) and old["sha256"]==R34_SEAL
        and old["scope"]==choice.DIRAC_SCOPE,"R34_SOURCE_BINDING")
    r.require(fresh["scope"]==FRESH_SCOPE and [(w["workflow"],w["start"],w["end"]) for w in fresh["windows"]]==[
        (wf,"2026-12-26",FRESH_END) for wf in r.WORKFLOWS],"R35_SOURCE_WINDOWS")
    groups=[];diagnostic=[];holds={};targets=set();keys=set();prompts_seen=set()
    def hold(reason):holds[reason]=holds.get(reason,0)+1
    for source,dest,is_training in ((old,groups,True),(fresh,diagnostic,False)):
        # Second development pass: fixed hourly grid after G68 publication,
        # before R34 source end (strict six-hour horizon). Keep earliest eligible
        # group per target even if all anchors tie; do not mine duplicates.
        projected,audit=choice.project(source,decision_hours=tuple(range(40,66)) if is_training else (72,73))
        for a in audit:
            if a["status"]!="RESOLVED":hold(("TRAIN_" if is_training else "FRESH_")+a["status"])
        for case in projected["cases"]:
            cutoff=r.stamp(case["decision_at"])
            if (is_training and cutoff<=r.stamp(CUTOFF)) or (not is_training and cutoff<r.stamp(FRESH_START)):
                hold("BEFORE_ROLE_CUTOFF");continue
            window=[w for w in source["windows"] if w["workflow"]==case["workflow"]]
            r.require(len(window)==1,"R35_WORKFLOW_BINDING")
            row,status=r.target(window[0],cutoff,choice.HOURS)
            if row is None:continue
            if r.stamp(row["updated_at"])>r.stamp(source["replay_issued_at"]):
                hold("OUTCOME_NOT_SETTLED");continue
            identity=(case["workflow"],str(row["id"]))
            if identity in targets:hold("TARGET_DUPLICATE");continue
            targets.add(identity) # first eligible decision, fixed before observing winner
            # Strictly one distinct real target and complete group of 3 cyclic views.
            reduced=anchor_prompt_case(case);key=anchor_semantic_key(reduced)
            prompt_rows=choice.prompts(reduced,"anchor")
            prompt_hashes={r.sha(p.encode()) for _,p in prompt_rows}
            if key in keys or prompts_seen&prompt_hashes or len(prompt_hashes)!=3:
                hold("SEMANTIC_OR_PROMPT_OVERLAP");continue
            obs=int(row["conclusion"]=="success")
            estimates=[Fraction(1+o["prefix"].count("S"),2+len(o["prefix"])) for o in reduced["options"]]
            r.require(all(abs(float(p)-o["probabilities"]["r37"])<1e-12 for p,o in zip(estimates,case["options"])),"REFERENCE_ESTIMATOR")
            errors=[(p-obs)**2 for p in estimates]
            best=[i for i,e in enumerate(errors) if e==min(errors)]
            winner=best[0] if len(best)==1 else None
            keys.add(key);prompts_seen.update(prompt_hashes)
            if is_training and len(best)==3:hold("TRAIN_ALL_ANCHORS_TIED_NO_INFORMATION");continue
            if is_training and len(best)==2:hold("TRAIN_PARTIAL_TIE_SET_SUPERVISION")
            event=r.event(row,case["workflow"])
            r.require(r.stamp(row["created_at"])>cutoff,"TARGET_CHRONOLOGY")
            if not is_training:r.require(r.stamp(row["created_at"])>=r.stamp(FRESH_START),"NEW_TARGET_REQUIRED")
            gid=t.digest(dict(case_id=case["id"],semantic_key=key))
            dest.append(dict(group=gid,semantic_key=key,case=reduced,target=event,
                anchor_sha256=[o["view"]["sha256"] for o in case["options"]],
                reference="r37_FIXED_ACROSS_ALL_ANCHOR_AGES",
                error_numerators=[e.numerator for e in errors],
                error_denominators=[e.denominator for e in errors],winner_index=winner,optimal_indices=best,
                views=[dict(prompt=p,order=order,allowed_labels=[choice.LABELS[j] for j,i in enumerate(order) if i in best])
                    for order,p in prompt_rows]))
    return groups,diagnostic,holds

def anchor_prepare(prior_path,out):
    raw=prior_path.read_bytes()
    r.require(r.sha(raw)==R34_RAW,"R34_RAW_ARTIFACT")
    prior=r.load(prior_path)
    now=dt.datetime.now(r.UTC)
    r.require(now>r.day(FRESH_END),"FRESH_WINDOW_NOT_MATURE")
    fresh=dict(scope=FRESH_SCOPE,replay_issued_at=r.iso(now),windows=[
        r.fetch_window(wf,"2026-12-26",FRESH_END) for wf in r.WORKFLOWS])
    source=r.write(out/"source.json",dict(schema=ANCHOR_SCHEMA+".source",**context(),
        prior=prior,prior_raw_sha256=R34_RAW,fresh=fresh,synthetic_observations=0))
    train,diag,holds=anchor_groups(prior,fresh)
    # Candidate artifact stays outside native diagnostic and training jobs.
    r.write(out/"candidate.json",dict(schema=ANCHOR_SCHEMA+".candidate",**context(),
        source_sha256=source["sha256"],groups=train,hold_counts=holds,
        status="REAL_ANCHOR_GROUP_CANDIDATE_ADMISSION_HOLD",training_admitted=False,
        independent_source_exclusion=False,target_kind="SET_OF_LOWEST_REALIZED_BRIER_FIXED_R37_NOT_FUTURE_KNOWLEDGE",
        objective_contract="MEAN_CYCLIC_SET_MARGINAL_NLL_REVIEW_ONLY_NOT_EXECUTED",
        views_are_independent=False,synthetic_observations=0))
    r.write(out/"diagnostic-projection.json",dict(schema=ANCHOR_SCHEMA+".diagnostic_projection",
        groups=[dict(group=x["group"],case=x["case"]) for x in diag],
        scope="NEW_TARGET_OPEN_LINEAGE_DIAGNOSIS_NOT_MAAT"))
    print("R35_ANCHOR_PREPARED",len(train),len(diag),holds,flush=True)

def anchor_native(inp,out,founder,descendant):
    p=r.load(inp)
    r.require(p["schema"]==ANCHOR_SCHEMA+".diagnostic_projection","R35_PROJECTION")
    import torch
    from janus_model.checkpoint_admission import preflight
    from janus_model.train_registry import load_checkpoint
    torch.set_num_threads(1);witness={};calls=0
    for name,path in zip(PARENTS,(founder,descendant)):
        digest=preflight(path,expected_sha256=PARENTS[name])
        model,_=load_checkpoint(path,expected_sha256=digest)
        model.eval();rows=[]
        for item in p["groups"]:
            case=item["case"]
            r.require(set(item)=={"group","case"} and set(case)=={"id","options"} and
                all(set(o)=={"age_hours","prefix"} for o in case["options"]),"R35_TARGET_FREE")
            q=choice.invoke(case,"anchor",model);calls+=9
            rows.append(dict(group=item["group"],choice=q))
        r.require(preflight(path,expected_sha256=digest)==digest,"R35_CHECKPOINT_CHANGED")
        witness[name]=dict(checkpoint_sha256=digest,rows=rows);del model
    r.write(out/"native.json",dict(schema=ANCHOR_SCHEMA+".native",**context(),
        projection_sha256=p["sha256"],checkpoints=witness,model_forward_calls=calls,
        gradient_updates=0,scope="FROZEN_EXISTING_G67_G68_NO_NEW_SKILL_TRAINING"))

def anchor_evaluate(src,cand,proj,nat,out):
    from janus_model.model import ByteTokenizer
    from tools.tachyon_experience_bridge_r1 import anchor_ocean_replay
    s,c,p,n=map(r.load,(src,cand,proj,nat))
    train,diag,holds=anchor_groups(s["prior"],s["fresh"])
    r.require(s["schema"]==ANCHOR_SCHEMA+".source" and c["schema"]==ANCHOR_SCHEMA+".candidate"
        and p["schema"]==ANCHOR_SCHEMA+".diagnostic_projection" and n["schema"]==ANCHOR_SCHEMA+".native"
        and c["source_sha256"]==s["sha256"] and c["groups"]==train and c["hold_counts"]==holds
        and c["training_admitted"] is False and c["independent_source_exclusion"] is False,"R35_REPLAY")
    r.require(p["groups"]==[dict(group=x["group"],case=x["case"]) for x in diag]
        and n["projection_sha256"]==p["sha256"] and n["gradient_updates"]==0,"R35_MODEL_BINDING")
    for obj in (s,c,n):
        for k in ("run_id","run_attempt","checkout_sha","code_sha256","r2_code_sha256","semantic_code_sha256"):
            r.require(obj[k]==context()[k],"R35_RUN_BINDING")
    commitment=[];lengths=[];labels={a:0 for a in choice.LABELS}
    for group in train:
        rows=[]
        for v in group["views"]:
            tokens=ByteTokenizer.encode(v["prompt"],bos=True)
            allowed=[ByteTokenizer.encode(a) for a in v["allowed_labels"]]
            r.require(len(tokens)+1<=128 and 1<=len(allowed)<=2 and all(a in ([65],[66],[67]) for a in allowed) and
                {v["order"][choice.LABELS.index(a)] for a in v["allowed_labels"]}==set(group["optimal_indices"]) and
                ByteTokenizer.decode(tokens)==v["prompt"],"R35_GROUP_NATIVE_FORMAT")
            lengths.append(len(tokens)+1)
            for label in v["allowed_labels"]:labels[label]+=1
            rows.append(t.digest(dict(input_ids=tokens,allowed_target_tokens=[a[0] for a in allowed])))
        commitment.append(dict(group=group["group"],source_event_sha256=group["target"]["sha256"],
            semantic_key=group["semantic_key"],views_sha256=t.digest(rows)))
    r.require(len(set(labels.values()))==1,"R35_LABEL_POSITION_BALANCE")
    r.require(set(n["checkpoints"])==set(PARENTS),"R35_LINEAGE")
    expected={x["group"]:x for x in diag};metrics={};correct={};calls=0
    for name,ck in n["checkpoints"].items():
        r.require(ck["checkpoint_sha256"]==PARENTS[name],"R35_CHECKPOINT_IDENTITY")
        rows={x["group"]:x["choice"] for x in ck["rows"]}
        r.require(len(rows)==len(ck["rows"]) and set(rows)==set(expected),"R35_GROUP_BINDING")
        stable=0;unanimous=0;wins=set();set_wins=0;informative=sum(len(x["optimal_indices"])<3 for x in diag);unique=len([x for x in diag if x["winner_index"] is not None])
        for gid,g in expected.items():
            q=rows[gid];choice.verify_call(g["case"],"anchor",q);calls+=9
            stable+=int(q["index"] is not None)
            unanimous+=int(len(set(q["votes"]))==1)
            if g["winner_index"] is not None and q["index"]==g["winner_index"]:wins.add(gid)
            if len(g["optimal_indices"])<3 and q["index"] in g["optimal_indices"]:set_wins+=1
        correct[name]=wins
        metrics[name]=dict(groups=len(diag),unique_winner_groups=unique,tied_groups=len(diag)-unique,
            stable_choices=stable,unanimous_semantic_choices=unanimous,correct_stable_unique_groups=len(wins),
            informative_groups=informative,correct_stable_optimal_set_groups=set_wins)
    r.require(calls==n["model_forward_calls"],"R35_FORWARD_COUNT")
    result=r.write(out/"result.json",dict(schema=ANCHOR_SCHEMA+".result",**context(),
        status="ANCHOR_FORMAT_VERIFIED_SOURCE_ADMISSION_HOLD",
        source_sha256=s["sha256"],candidate_sha256=c["sha256"],projection_sha256=p["sha256"],native_sha256=n["sha256"],
        source_prior_raw_sha256=R34_RAW,source_prior_seal=R34_SEAL,
        fresh_cutoff_start=FRESH_START,fresh_cutoff_end=FRESH_END+"Z",
        fresh_source_count=sum(len(w["rows"]) for w in s["fresh"]["windows"]),
        fresh_target_groups=len(diag),candidate_groups=len(train),derived_views=3*len(train),
        candidate_unique_groups=sum(len(g["optimal_indices"])==1 for g in train),
        candidate_partial_tie_groups=sum(len(g["optimal_indices"])==2 for g in train),
        objective_contract="MEAN_CYCLIC_SET_MARGINAL_NLL_REVIEW_ONLY_NOT_EXECUTED",
        candidate_membership_commitment_sha256=t.digest(commitment),
        min_tokens_including_target=min(lengths,default=0),max_tokens_including_target=max(lengths,default=0),
        label_counts=labels,within_replay_disjoint=True,group_atomic=True,metrics=metrics,hold_counts=holds,
        existing_g67_correct_retained_g68=len(correct["G67"]&correct["G68-NEW"]),
        existing_g68_correct_not_g67=len(correct["G68-NEW"]-correct["G67"]),
        model_sha256=PARENTS,model_forward_calls=calls,gradient_updates=0,synthetic_observations=0,
        independent_source_exclusion=False,independent_exam=False,training_admitted=False,
        native_trainer_contract="HOLD_ABC_GROUP_OBJECTIVE_NOT_ADMITTED_BY_SF_OR_TEXT_TRAINER",
        hereditary_training_executed=False,raw_exam_labels_exported=False,
        blockers=["LIFETIME_TRAIN_VALIDATION_SPENT_EXCLUSION","INDEPENDENT_FROZEN_MAAT",
                  "REVIEWED_HEREDITARY_ABC_GROUP_OBJECTIVE","NATIVE_METHOD_ADMISSION"],
        limitations=["Development labels derive from actual settled R34 targets; not new independent training admission.",
            "Fresh targets created after R34 cutoff; warm-up history is shared; lifetime exclusion remains unproved.",
            "Optimal realized Brier set under one estimator is retrospective supervision, not guaranteed best prospective anchor. All-tied cases have no preference information.",
            "Existing frozen descendant is not a newly trained descendant of this corpus."]))
    anchor_ocean_replay(result,out)
    print("R35_ANCHOR_RESULT",len(train),len(diag),metrics,flush=True)

if __name__=="__main__":
    m=sys.argv[1]
    if m=="prepare":prepare(Path(sys.argv[2]))
    elif m=="anchors-prepare":anchor_prepare(*(Path(x) for x in sys.argv[2:4]))
    elif m=="anchors-native":anchor_native(*(Path(x) for x in sys.argv[2:6]))
    elif m=="anchors-evaluate":anchor_evaluate(*(Path(x) for x in sys.argv[2:7]))
    elif m=="native":native(*(Path(x) for x in sys.argv[2:6]))
    elif m=="evaluate":evaluate(*(Path(x) for x in sys.argv[2:7]))
    else:raise ValueError("STAGE")
