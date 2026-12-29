"""R2: one Native checkpoint selects its temporal organ's anchor and estimator.

Fresh disjoint historic Actions windows, outcome-isolated Native, no gradients.
Same R1 source/cutoff primitives and same Native decision primitive.
A selection is evidence of execution, not proof of competence or learning.
"""
import datetime as dt
import math
import statistics as st
import sys
from pathlib import Path
from tools import tachyon_temporal_anchor_r1 as r
from janus_model.extensions import tachyon_causal_memory as tc, temporal_address as t
from janus_model.extensions.tachyon_memory_value import organic_workflow_baseline_r37 as baseline

WINDOWS=(("2026-09-10","2026-09-18"),("2026-10-10","2026-10-18"),
         ("2026-11-10","2026-11-18"),("2026-12-09","2026-12-17"))
DIRAC_WINDOWS=(("2026-12-26","2026-12-29"),)
DIRAC_SCOPE="R34_DISJOINT_R1_R2_EXACT_PLATFORM_READBACK"
AGES=(0,6,24)
METHODS=("r37","short","last")
HOURS=6
LABELS="ABC"
MARGIN=.01
SCHEMA="janus.tachyon.temporal_anchor.choice.r2"
PARENT="2056952afbb3d160eab8cf9eec5e5c84ceefbe57adeb1640d98e59ff7f7f6084"
def ctx():
    return dict(r.context(),r2_code_sha256=r.sha(Path(__file__).read_bytes()))
def probabilities(rows):
    return {"r37":baseline(rows)["p_workflow_success"],
            "short":baseline(rows[-3:])["p_workflow_success"],
            "last":.75 if rows[-1]["conclusion"]=="success" else .25}

def project(source, *, decision_hours=None):
    actual=r.stamp(source["replay_issued_at"])
    cases=[];audit=[];feedback={};seen=set()
    dirac=source.get("scope")==DIRAC_SCOPE
    if decision_hours is not None:
        r.require((source.get("scope")=="R35_NEW_TARGETS_AFTER_R34" and decision_hours==(72,73)) or
            (dirac and decision_hours==tuple(range(40,66))), "R35_WINDOW_POLICY")
    if dirac:
        r.require([(w["workflow"],w["start"],w["end"]) for w in source["windows"]]==[
            (wf,start,end) for start,end in DIRAC_WINDOWS for wf in r.WORKFLOWS],"DIRAC_SOURCE_WINDOWS")
    for w in sorted(source["windows"],key=lambda x:(x["start"],x["workflow"])):
        if not w["status"].startswith("READBACK"):
            audit.append({"workflow":w["workflow"],"start":w["start"],"status":"HOLD_SOURCE"})
            continue
        raw={str(x["id"]):x for x in w["rows"] if r.eligible(x)}
        history=[r.event(x,w["workflow"]) for x in raw.values()]
        for hour in (decision_hours if decision_hours is not None else ((30,36,42,48,54,60) if dirac else (48,72,96,120))):
            decision=r.day(w["start"])+dt.timedelta(hours=hour)
            cid=f"{w['workflow']}:{r.iso(decision)}"
            options=[]
            for age in AGES:
                cutoff=decision-dt.timedelta(hours=age)
                view=tc.freeze_temporal_anchor(history,as_of=r.iso(cutoff),
                    replay_issued_at=r.iso(actual),horizon_seconds=(age+HOURS)*3600)
                prior=[raw[x] for x in view["known_event_ids"]][-12:]
                if len(prior)<3:break
                r.require(all(r.stamp(x["updated_at"])<=cutoff for x in prior),"FUTURE_LEAK")
                options.append(dict(age_hours=age,view=view,
                    prefix="".join("S" if x["conclusion"]=="success" else "F" for x in prior),
                    probabilities=probabilities(prior)))
            if len(options)!=3:
                audit.append(dict(id=cid,status="HOLD_INCOMPLETE_ANCHOR_SET"));continue
            # Past reference method feedback is not Native's own learning.
            # It is constructed from actually settled earlier forecasts only.
            settled=[x for x in feedback.get(w["workflow"],[]) if r.stamp(x["known_at"])<=decision]
            means={m:st.mean(x["losses"][m] for x in settled) for m in METHODS} if settled else None
            cases.append(dict(id=cid,workflow=w["workflow"],decision_at=r.iso(decision),
                              horizon_hours=HOURS,options=options,
                              settled_reference_count=len(settled),reference_brier=means))
            y,status=r.target(w,decision,HOURS)
            if y:
                key=(w["workflow"],y["id"])
                if key in seen:status="REPEATED_TARGET_HOLD"
                else:
                    seen.add(key)
                    obs=int(y["conclusion"]=="success")
                    feedback.setdefault(w["workflow"],[]).append(dict(known_at=y["updated_at"],
                        losses={m:(p-obs)**2 for m,p in options[0]["probabilities"].items()}))
            audit.append(dict(id=cid,status=status))
    return dict(schema=SCHEMA+".projection",replay_issued_at=source["replay_issued_at"],
        cases=cases,training_admission=False,authority_delta=0,**({"dirac_r34":True} if dirac else {})),audit

def prepare(out, dirac=False):
    actual=dt.datetime.now(r.UTC)
    windows=[]
    for start,end in (DIRAC_WINDOWS if dirac else WINDOWS):
        r.require(r.day(end)<actual,"NONHISTORICAL_WINDOW")
        for wf in r.WORKFLOWS:windows.append(r.fetch_window(wf,start,end))
    source=r.write(out/"source.json",dict(schema=SCHEMA+".source",**ctx(),
        replay_issued_at=r.iso(actual),windows=windows,
        scope=DIRAC_SCOPE if dirac else "DISJOINT_R1_DATE_WINDOWS_CURRENT_PLATFORM_READBACK"))
    projection,audit=project(source)
    r.write(out/"projection.json",projection)
    print("CHOICE_PREPARED",len(projection["cases"]),sum(len(w["rows"]) for w in windows),flush=True)

def prompts(case,stage,anchor_index=None):
    if stage=="anchor":
        names=[f"{v['age_hours']}h {v['prefix']}" for v in case["options"]]
        start="S=success F=failure. Choose history to predict next CI: "
    else:
        opt=case["options"][anchor_index]
        names=[f"{name}={opt['probabilities'][m]:.2f}" for name,m in zip(("all","last3","last"),METHODS)]
        if case["reference_brier"] is not None:
            names=[f"{x}/{case['reference_brier'][m]:.2f}" for x,m in zip(names,METHODS)]
            start=f"History {opt['prefix']}. Choose method p/past loss: "
        else:start=f"History {opt['prefix']}. Choose method p: "
    out=[]
    for k in range(3):
        order=[(j+k)%3 for j in range(3)]
        prompt=start+" ".join(f"{LABELS[j]}={names[i]}" for j,i in enumerate(order))+". Answer:"
        out.append((order,prompt))
    return out

def selection(scores):
    # scores are already mapped to semantic alternatives, not label positions.
    r.require(len(scores)==3 and all(len(row)==3 and all(math.isfinite(x) for x in row) for row in scores),"SCORES")
    means=[st.mean(row[i] for row in scores) for i in range(3)]
    rank=sorted(range(3),key=lambda i:(means[i],i))
    votes=[min(range(3),key=lambda i:(row[i],i)) for row in scores]
    gap=means[rank[1]]-means[rank[0]]
    choice=rank[0] if votes.count(rank[0])>=2 and gap>=MARGIN else None
    return dict(index=choice,forced_index=rank[0],margin=gap,votes=votes,mean_nll=means)

def invoke(case,stage,model,anchor_index=None):
    from janus_model.model import ByteTokenizer
    from janus_model.decision import continuation_avg_nll
    scores=[];hashes=[]
    for order,prompt in prompts(case,stage,anchor_index):
        r.require(len(ByteTokenizer.encode(prompt,bos=True))+1<=model.config.context_length,"PROMPT_RESERVE")
        r.require(all(len(ByteTokenizer.encode(x,eos=False))==1 for x in LABELS),"ONE_TOKEN_LABEL")
        row=[0.]*3
        for label,i in zip(LABELS,order):row[i]=continuation_avg_nll(model,prompt,label)
        scores.append(row);hashes.append(r.sha(prompt.encode()))
    return dict(selection(scores),scores=scores,prompt_sha256=hashes)

def dirac_identity(model):
    from janus_model.checkpoint_admission import preflight, PROMOTED, PROMOTED_STATE
    from janus_model.extensions import native_portable as portable
    r.require(not model.training and all(p.grad is None for p in model.parameters()),"DIRAC_INFERENCE_ONLY")
    config=model.config.to_dict()
    tree,raw=portable.pack(model.state_dict())
    return t.seal(dict(schema=tc.DIRAC_SCHEMA+".identity",
        checkpoint_sha256=preflight(PROMOTED,expected_sha256=PARENT),
        state_file_sha256=r.sha(PROMOTED_STATE.read_bytes()),tensor_sha256=t.digest(
            {"tree":tree,"raw_sha256":r.sha(raw)}),config_sha256=t.digest(config),
        shape=dict(n_layer=config["n_layers"],n_head=config["n_heads"],
                   n_embd=config["d_model"],block_size=config["context_length"]),
        gradient_updates=0,training_admission=False))

CALIBRATION_ORIGIN="HOST_FIXED_24H_CALIBRATION"

def calibration_case(cases):
    # Fixed before reading model outputs; choose first case with genuinely distinct
    # historical evidence from the current cutoff, not by observed score.
    return next((c for c in cases if c["options"][2]["view"]["known_events_sha256"]
        !=c["options"][0]["view"]["known_events_sha256"]),None)

def probe_dirac_negative(outbound, initial, method):
    # Mutate actual receipt contracts only; never create empirical observations.
    bad_parent=t.seal({**{k:v for k,v in initial.items() if k!="sha256"},
        "tensor_sha256":t.digest({"invalid_return_to":initial["tensor_sha256"]})})
    bad_open=t.seal({**{k:v for k,v in outbound.items() if k!="sha256"},"parity":0})
    bad_authority=t.seal({**{k:v for k,v in outbound.items() if k!="sha256"},
        "promotion_authority":True})
    refused=[]
    for label,leg,after in (("changed_parent",outbound,bad_parent),
            ("invalid_open_parity",bad_open,initial),("authority_escalation",bad_authority,initial)):
        try:tc.dirac_return(leg,initial,after,method)
        except ValueError:refused.append(label)
        else:raise ValueError("DIRAC_CONTRACT_BYPASS_"+label)
    return sorted(refused)

def native(inp,out):
    p=r.load(inp)
    r.require(p["schema"]==SCHEMA+".projection","PROJECTION_SCHEMA")
    result=dict(schema=SCHEMA+".native",**ctx(),projection_sha256=p["sha256"],
        checkpoint_sha256=None,model_forward_calls=0,gradient_updates=0,
        status="NO_CASES_HOLD",rows=[])
    dirac=p.get("dirac_r34") is True
    if dirac: result["dirac_r34"]={"initial_identity":None,"final_identity":None,"history_tip":None,"calibration":None}
    if p["cases"]:
        import torch
        from janus_model.checkpoint_admission import preflight,PROMOTED
        from janus_model.train_registry import load_checkpoint
        ck=preflight(PROMOTED,expected_sha256=PARENT)
        model,_=load_checkpoint(PROMOTED,expected_sha256=PARENT)
        torch.set_num_threads(1);model.eval()
        if dirac:
            initial=dirac_identity(model); tip=initial["sha256"]
            result["dirac_r34"]["initial_identity"]=initial
        for c in p["cases"]:
            r.require(set(c)=={"id","workflow","decision_at","horizon_hours","options","settled_reference_count","reference_brier"},"CASE_FIELDS")
            r.require(len(c["options"])==3,"ANCHOR_COUNT")
            for age,opt in zip(AGES,c["options"]):
                r.require(opt["age_hours"]==age and t.verified(opt["view"]) and
                    r.stamp(opt["view"]["as_of"])==r.stamp(c["decision_at"])-dt.timedelta(hours=age)
                    and 3<=len(opt["prefix"])<=12 and set(opt["prefix"])<=set("SF"),"ANCHOR_VIEW")
            a=invoke(c,"anchor",model)
            result["model_forward_calls"]+=9
            # If Native cannot make a stable selection, refrain from executing a
            # method. No externally chosen anchor is presented as a Native choice.
            m=None; route=None
            if a["index"] is not None:
                if dirac:
                    before=dirac_identity(model)
                    r.require(before==initial,"DIRAC_PRE_BRANCH_IDENTITY")
                    outbound=tc.dirac_begin(before,c["options"][a["index"]]["view"],
                        case_id=c["id"],choice=a,previous=tip)
                m=invoke(c,"method",model,a["index"])
                result["model_forward_calls"]+=9
                if dirac:
                    after=dirac_identity(model)
                    returned=tc.dirac_return(outbound,before,after,m)
                    route=dict(outbound=outbound,returned=returned,after_identity=after)
                    tip=returned["sha256"]
            result["rows"].append(dict(id=c["id"],anchor=a,method=m,
                **({"dirac_route":route} if dirac else {})))
        if dirac:
            # One bounded, host-chosen control on actual data, never counted as
            # an autonomous selection or included in the predictive score.
            case=calibration_case(p["cases"])
            if case is not None:
                before=dirac_identity(model)
                r.require(before==initial,"DIRAC_CALIBRATION_PARENT")
                outbound=tc.dirac_begin(before,case["options"][2]["view"],case_id=case["id"],
                    choice={"index":2,"policy":CALIBRATION_ORIGIN},previous=initial["sha256"],origin=CALIBRATION_ORIGIN)
                method=invoke(case,"method",model,2); result["model_forward_calls"]+=9
                after=dirac_identity(model)
                returned=tc.dirac_return(outbound,before,after,method)
                result["dirac_r34"]["calibration"]=dict(case_id=case["id"],outbound=outbound,
                    method=method,after_identity=after,returned=returned)
            final=dirac_identity(model)
            r.require(final==initial,"DIRAC_FINAL_IDENTITY")
            result["dirac_r34"].update(final_identity=final,history_tip=tip)
        r.require(preflight(PROMOTED,expected_sha256=PARENT)==ck,"CHECKPOINT_MUTATED")
        result.update(checkpoint_sha256=ck,status="FROZEN_NATIVE_CHOICES_MEASURED_REVIEW_HOLD")
    r.write(out/"native.json",result)

def verify_call(c,stage,witness,index=None):
    r.require(witness["prompt_sha256"]==[r.sha(p.encode()) for _,p in prompts(c,stage,index)],"PROMPT_BINDING")
    r.require(all(witness[k]==v for k,v in selection(witness["scores"]).items()),"CHOICE_BINDING")

def evaluate(src,proj,nat,out):
    source,p,n=map(r.load,(src,proj,nat))
    q,audit=project(source)
    r.require(t.seal(q)==p and n["projection_sha256"]==p["sha256"],"PROJECTION_BINDING")
    for x in (source,n):
        for k in ("run_id","run_attempt","checkout_sha","code_sha256","r2_code_sha256"):
            r.require(x[k]==ctx()[k],"RUN_BINDING")
    rows={x["id"]:x for x in n["rows"]}
    r.require(len(rows)==len(n["rows"]) and set(rows)=={x["id"] for x in p["cases"]},"NATIVE_CASES")
    r.require(not rows or n["checkpoint_sha256"]==PARENT,"PARENT")
    calls=0;scored=[];seen=set();anchor_choices={str(a):0 for a in AGES};method_choices={m:0 for m in METHODS}
    complete=0;stable_anchors=0;changed_prefix=0
    dirac=p.get("dirac_r34") is True
    routes=[]; anchors=set(); initial=None; tip=None; refused=set(); calibration_summary=None
    if dirac:
        identity=n["dirac_r34"]; initial=identity["initial_identity"]
        if rows:
            tip=tc._dirac_identity(initial)
            r.require(initial["checkpoint_sha256"]==PARENT and identity["final_identity"]==initial,"DIRAC_PARENT_BINDING")
        else:r.require(identity==dict(initial_identity=None,final_identity=None,history_tip=None,calibration=None),"DIRAC_EMPTY_BINDING")
    for c in p["cases"]:
        w=rows[c["id"]];a=w["anchor"];m=w["method"]
        verify_call(c,"anchor",a);calls+=9
        idx=a["index"]
        if idx is None:r.require(m is None,"ABSTAIN_METHOD")
        else:
            stable_anchors+=1;anchor_choices[str(AGES[idx])]+=1
            changed_prefix+=int(c["options"][idx]["prefix"]!=c["options"][0]["prefix"])
            verify_call(c,"method",m,idx);calls+=9
        if dirac:
            route=w["dirac_route"]
            if idx is None:r.require(route is None,"DIRAC_ABSTENTION")
            else:
                anchor=c["options"][idx]["view"]
                outbound=tc.dirac_begin(initial,anchor,case_id=c["id"],choice=a,previous=tip)
                returned=tc.dirac_return(outbound,initial,route["after_identity"],m)
                r.require(route["outbound"]==outbound and route["returned"]==returned,"DIRAC_ROUTE_BINDING")
                if not refused:refused.update(probe_dirac_negative(outbound,initial,m))
                tip=returned["sha256"]; routes.append(tip); anchors.add(anchor["sha256"])
        chosen=None
        if m is not None and m["index"] is not None:
            method=METHODS[m["index"]];method_choices[method]+=1;complete+=1
            chosen=c["options"][idx]["probabilities"][method]
        decision=r.stamp(c["decision_at"])
        matches=[x for x in source["windows"] if x["workflow"]==c["workflow"] and r.day(x["start"])<=decision<r.day(x["end"])]
        r.require(len(matches)==1,"SOURCE_WINDOW")
        y,status=r.target(matches[0],decision,HOURS)
        if not y or (c["workflow"],y["id"]) in seen:continue
        seen.add((c["workflow"],y["id"]))
        obs=int(y["conclusion"]=="success")
        base=c["options"][0]["probabilities"]["r37"]
        scored.append(dict(baseline=(base-obs)**2,neutral=(.5-obs)**2,
            policy=((chosen if chosen is not None else base)-obs)**2,
            native=(chosen-obs)**2 if chosen is not None else None,
            outcome=obs,age=AGES[idx] if chosen is not None else None,
            feedback=c["settled_reference_count"],decision=c["decision_at"]))
    if dirac:
        case=calibration_case(p["cases"]); calibration=n["dirac_r34"]["calibration"]
        if case is None:r.require(calibration is None,"DIRAC_NO_CALIBRATION_CASE")
        else:
            r.require(calibration["case_id"]==case["id"],"DIRAC_CALIBRATION_CASE")
            verify_call(case,"method",calibration["method"],2); calls+=9
            outbound=tc.dirac_begin(initial,case["options"][2]["view"],case_id=case["id"],
                choice={"index":2,"policy":CALIBRATION_ORIGIN},previous=initial["sha256"],origin=CALIBRATION_ORIGIN)
            returned=tc.dirac_return(outbound,initial,calibration["after_identity"],calibration["method"])
            r.require(calibration["outbound"]==outbound and calibration["returned"]==returned,"DIRAC_CALIBRATION_BINDING")
            calibration_summary=dict(status="ACTUAL_HOST_CONTROL_RETURN_OBSERVED",case_id=case["id"],
                selection_origin=CALIBRATION_ORIGIN,anchor_sha256=case["options"][2]["view"]["sha256"],
                anchor_age_hours=24,outbound_sha256=outbound["sha256"],return_sha256=returned["sha256"],
                parent_identity_sha256=initial["sha256"],winding=returned["winding"],parity=returned["parity"],
                native_autonomous_selection=False,native_forward_calls=9,
                negative_contract_probes_refused=probe_dirac_negative(outbound,initial,calibration["method"]))
    r.require(calls==n["model_forward_calls"] and n["gradient_updates"]==0,"FORWARD_ACCOUNTING")
    paired=[x for x in scored if x["native"] is not None]
    def mean(rows,k):return st.mean(x[k] for x in rows) if rows else None
    hold={}
    for a in audit:hold[a["status"]]=hold.get(a["status"],0)+1
    dirac_summary={}
    if dirac:
        r.require(tip==n["dirac_r34"]["history_tip"] and len(routes)==stable_anchors
            and len(routes)==len(set(routes)),"DIRAC_HISTORY_ACCOUNTING")
        dirac_summary={"dirac_r34":t.seal(dict(schema=tc.DIRAC_SCHEMA+".result",
            status="REAL_ANCHOR_RETURN_OBSERVED_REVIEW_HOLD" if routes else "HOLD_NO_STABLE_NATIVE_ANCHOR",
            source_scope=DIRAC_SCOPE,source_sha256=source["sha256"],native_sha256=n["sha256"],
            identity_sha256=initial["sha256"] if initial else None,
            parent_checkpoint_sha256=PARENT if initial else None,
            logical_routes=len(routes),distinct_temporal_anchors=len(anchors),
            distinct_history_roots=len(set(routes)),closed_parity_zero=len(routes),
            source_windows_disjoint_r1_r2=True,independent_training_exclusion=False,
            history_tip=tip,negative_contract_probes_refused=sorted(refused),
            separate_host_calibration=calibration_summary,gradient_updates=0,synthetic_rows=0,
            architecture_changes=0,legacy_risk_measured=False,
            training_admission=False,promotion_authority=False,authority_delta=0,
            limitations=["Logical traversal, not physical spin or time travel.",
                "Identity equality verifies read-only return, not heredity or superior prediction.",
                "Fresh platform history, lifetime corpus exclusion not established.",
                "Legacy MI/gap risk predicate recovered; no real shape mutation attempted."]))}
    result=r.write(out/"result.json",dict(schema=SCHEMA+".result",**ctx(),**dirac_summary,
        status="REAL_NATIVE_ANCHOR_METHOD_CHOICE_REVIEW_HOLD",synthetic_rows=0,
        source_sha256=source["sha256"],projection_sha256=p["sha256"],native_sha256=n["sha256"],
        source_count=sum(len(x["rows"]) for x in source["windows"]),
        source_windows=[{k:v for k,v in x.items() if k!="rows"}|{"rows_count":len(x["rows"])} for x in source["windows"]],
        projection_cases=len(p["cases"]),unique_scored_targets=len(scored),hold_counts=hold,
        native_checkpoint_sha256=n["checkpoint_sha256"],native_forward_calls=calls,gradient_updates=0,
        stable_anchor_choices=stable_anchors,anchor_choices=anchor_choices,changed_prefix_choices=changed_prefix,
        completed_native_routes=complete,method_choices=method_choices,paired_native_cases=len(paired),
        feedback_available_cases=sum(x["settled_reference_count"]>0 for x in p["cases"]),
        baseline_all_brier=mean(scored,"baseline"),policy_with_explicit_fallback_brier=mean(scored,"policy"),
        neutral_all_brier=mean(scored,"neutral"),paired_baseline_brier=mean(paired,"baseline"),
        paired_native_route_brier=mean(paired,"native"),actual_positive_count=sum(x["outcome"] for x in scored),
        oldest_scored_decision=min((x["decision"] for x in scored),default=None),
        target_horizon_hours=HOURS,targets_exported=False,independent_maat=False,
        learning_admitted=False,identity_scope="ONE_FROZEN_NATIVE_CHECKPOINT_INTERNAL_TACHYON_ORGAN",
        limitations=["Current model weights, retrospective history; no independent historical checkpoint or forecast.",
            "Source outcome updated_at is an availability proxy, not a contemporaneous attestation.",
            "Reference feedback from earlier settled cases, not Native policy weight learning.",
            "Window and policy design predeclared in code; no claim of independent holdout relative to Native training.",
            "Host applies only bounded choices from Native loss ranking; no autonomous outer-loop authority.",
            "Abstentions use R37 only in separately labelled whole-policy metric; no win/admission inferred."]))
    from tools.tachyon_experience_bridge_r1 import propose_anchor
    proposal=propose_anchor(result)
    r.write(out/"experience-proposal.json",{k:v for k,v in proposal.items() if k!="sha256"})
    print("CHOICE_RESULT",result["projection_cases"],result["completed_native_routes"],result["unique_scored_targets"],flush=True)

if __name__=="__main__":
    stage=sys.argv[1]
    if stage=="prepare":prepare(Path(sys.argv[2]))
    elif stage=="prepare-dirac":prepare(Path(sys.argv[2]),dirac=True)
    elif stage=="native":native(Path(sys.argv[2]),Path(sys.argv[3]))
    elif stage=="evaluate":evaluate(*(Path(v) for v in sys.argv[2:6]))
    else:raise ValueError("STAGE")
