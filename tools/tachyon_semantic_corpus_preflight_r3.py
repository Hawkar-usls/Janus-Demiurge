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

if __name__=="__main__":
    m=sys.argv[1]
    if m=="prepare":prepare(Path(sys.argv[2]))
    elif m=="native":native(*(Path(x) for x in sys.argv[2:6]))
    elif m=="evaluate":evaluate(*(Path(x) for x in sys.argv[2:7]))
    else:raise ValueError("STAGE")
