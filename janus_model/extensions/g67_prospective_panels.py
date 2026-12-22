"""G67 prospective MAAT panel planning: no scores, no candidate selection.
Caller must independently re-read immutable source receipts before supplying
normalized records. This module cannot verify outcomes or award an exam PASS.
"""
from __future__ import annotations

import re
from collections import Counter
from datetime import datetime

from janus_model.extensions import generation67_proof as protocol

SCHEMA="janus.maat.g67.prospective_panel_selection.r1"
MAX_ROWS=20000
MAX_SEARCH_STATES=200000
HEX64=re.compile(r"[0-9a-f]{64}")
HEX40=re.compile(r"[0-9a-f]{40}")
WORKFLOW=re.compile(r"\.github/workflows/[A-Za-z0-9_.-]{1,120}\.ya?ml")
FIELDS={"repository","workflow","run","attempt","head","root","task","feature_sha256",
        "target","created_at","source_receipt_sha256"}


def need(ok,why):
    if not ok:raise ValueError(why)


def utc(value):
    stamp=datetime.fromisoformat(value.replace("Z","+00:00"))
    need(stamp.tzinfo is not None,"G67_PANEL_TIMEZONE")
    return stamp


def validate(row,repository):
    # Strict shape excludes any model predictions, losses, ranks or scores.
    need(type(row) is dict and set(row)==FIELDS,"G67_PANEL_SOURCE_SHAPE")
    need(row["repository"]==repository and WORKFLOW.fullmatch(row["workflow"])
         and type(row["run"]) is int and row["run"]>0 and type(row["attempt"]) is int and row["attempt"]==1
         and HEX40.fullmatch(row["head"]) and row["target"] in ("success","failure")
         and all(HEX64.fullmatch(row[k]) for k in ("root","task","feature_sha256","source_receipt_sha256")),
         "G67_PANEL_SOURCE_ID")
    ident={k:row[k] for k in ("repository","workflow","run","attempt","head")}
    need(protocol.sha(ident)==row["root"],"G67_PANEL_ROOT")
    utc(row["created_at"])
    return row


def validate_receipt_consistency(rows):
    """A normalized record is not proof of a source receipt, but conflicting
    identities or timestamps can never describe one immutable receipt.
    Fail closed before the prospective cutoff or panel selection is applied.
    """
    roots={}
    runs={}
    receipts={}
    tasks={}
    for row in rows:
        root=row["root"]
        stamp=utc(row["created_at"])
        source=(row["source_receipt_sha256"],stamp)
        need(roots.setdefault(root,source)==source,"G67_PANEL_CONFLICTING_ROOT_RECEIPT")
        run=(row["repository"],row["run"],row["attempt"])
        need(runs.setdefault(run,root)==root,"G67_PANEL_CONFLICTING_RUN_IDENTITY")
        receipt=row["source_receipt_sha256"]
        need(receipts.setdefault(receipt,root)==root,"G67_PANEL_RECEIPT_REUSED_FOR_OTHER_ROOT")
        task=(root,row["feature_sha256"],row["target"],source)
        need(tasks.setdefault(row["task"],task)==task,"G67_PANEL_CONFLICTING_TASK_RECORD")
    # The caller must still independently verify raw immutable evidence.


def keys(row):
    return (("root",row["root"]),("task",row["task"]),("feature",row["feature_sha256"]),
            ("head",row["repository"],row["head"]))


def family(row):
    return (row["repository"],row["workflow"])


def order(row):
    return (utc(row["created_at"]),row["repository"],row["run"],row["task"],row["root"])


class SearchBound(Exception):
    pass


def choose(rows,quota,min_families):
    """Deterministic lexicographic earliest feasible combination.

    Never use model results. If the bounded search cannot establish the
    earliest feasible panel, HOLD rather than skipping ahead or weakening it.
    """
    rows=sorted(rows,key=order)
    remaining={c:[0]*(len(rows)+1) for c in quota}
    for i in range(len(rows)-1,-1,-1):
        for label in quota:remaining[label][i]=remaining[label][i+1]+int(rows[i]["target"]==label)
    visited=0
    def search(start,left,occupied,families,current):
        nonlocal visited
        if not sum(left.values()):
            return current if len(families)>=min_families else None
        if any(remaining[label][start]<count for label,count in left.items()):
            return None
        for i in range(start,len(rows)):
            visited+=1
            if visited>MAX_SEARCH_STATES:raise SearchBound
            row=rows[i];label=row["target"]
            if not left[label] or occupied.intersection(keys(row)):continue
            next_left={**left,label:left[label]-1}
            found=search(i+1,next_left,occupied.union(keys(row)),families|{family(row)},current+[row])
            if found is not None:return found
        return None
    try:
        selected=search(0,quota,set(),set(),[])
    except SearchBound:
        return None,"HOLD_EARLIEST_FEASIBLE_SEARCH_BOUND",visited
    return selected,("PANEL_SELECTED_UNSCORED" if selected else "HOLD_NO_FEASIBLE_BALANCED_DISJOINT_PANEL"),visited


def plan(*,contract,candidate_sha256,candidate_published_at,observations,training,validation,spent):
    """Plan exactly 6 acquisition + 6 application groups per frozen protocol.

    Source verification, publication binding, freezing, scoring and independent
    attestation remain separate duties. In particular, this result is not
    sufficient to accept a candidate or identify the first eligible one.
    """
    need(HEX64.fullmatch(candidate_sha256 or "") and candidate_sha256!=contract["baseline"]["checkpoint_sha256"],
         "G67_PANEL_CANDIDATE")
    cut=utc(candidate_published_at)
    repository=contract["baseline"]["repository"]
    need(all(type(x) is list and len(x)<=MAX_ROWS for x in (observations,training,validation,spent)),
         "G67_PANEL_INPUT_BOUND")
    need(training and validation,"G67_PANEL_TRAIN_VALIDATION_PROVENANCE_MISSING")
    exclusions=training+validation+spent
    for row in observations+exclusions:validate(row,repository)
    validate_receipt_consistency(observations+exclusions)
    # A candidate whose fit and validation sources overlap cannot establish
    # independent validation. Keep every existing prospective exclusion.
    train_keys={v for row in training for v in keys(row)}
    validation_keys={v for row in validation for v in keys(row)}
    need(not train_keys.intersection(validation_keys),"G67_PANEL_TRAIN_VALIDATION_OVERLAP")
    forbidden={v for row in exclusions for v in keys(row)}
    seen={}
    feature_labels={}
    for row in observations:
        if row["task"] in seen:
            need(seen[row["task"]]==row,"G67_PANEL_CONFLICTING_TASK_RECORD")
            continue
        seen[row["task"]]=row
        feature_labels.setdefault(row["feature_sha256"],set()).add(row["target"])
    candidates=[row for row in seen.values()
                if utc(row["created_at"])>cut and not forbidden.intersection(keys(row))
                and len(feature_labels[row["feature_sha256"]])==1]
    p=contract["prospective_data"]
    for phase in ("acquisition","application"):
        need(p[phase]["groups"]==6 and p[phase]["success"]==p[phase]["failure"]==3
             and p[phase]["minimum_workflow_families"]==2,"G67_PANEL_FROZEN_QUOTA")
    need(p["application"]["workflow_families_not_used_in_acquisition_or_candidate_training"] is True
         and p["new_after_candidate_publication"] is True and p["freeze_panel_before_scoring"] is True,
         "G67_PANEL_FROZEN_SCOPE")
    acq,a_status,a_states=choose(candidates,{"success":3,"failure":3},2)
    app=None;b_status="HOLD_ACQUISITION_PANEL_UNAVAILABLE";b_states=0;application_count=0
    if acq is not None:
        blocked=forbidden|{v for row in acq for v in keys(row)}
        blocked_families={family(row) for row in training+acq}
        available=[row for row in candidates if family(row) not in blocked_families and not blocked.intersection(keys(row))]
        application_count=len(available)
        app,b_status,b_states=choose(available,{"success":3,"failure":3},2)
    report={"schema":SCHEMA,"protocol_git_blob":protocol.PROTOCOL_BLOB,
            "candidate_sha256":candidate_sha256,"candidate_publication_utc":cut.isoformat(),
            "status":"PANELS_SELECTED_UNSCORED__INDEPENDENT_EXECUTION_REQUIRED" if acq and app else "HOLD_PROSPECTIVE_PANELS",
            "acquisition":{"status":a_status,"rows":acq or [],"search_states":a_states},
            "application":{"status":b_status,"rows":app or [],"search_states":b_states},
            "eligible_observations":len(candidates),"application_eligible_observations":application_count,
            "conflicting_features":sum(len(v)>1 for v in feature_labels.values()),
            "source_verification_required":True,"freeze_before_scoring_required":True,
            "training_admitted":False,"independent_exam":False,"production_authority":False,"gs_delta":0}
    report["sha256"]=protocol.sha(report)
    return report


def verified_observations(contract):
    """Read the existing intake's committed raw receipts, not caller labels.

    The frozen operational representation uses the native workflow/job/step
    encoder. Metadata, outcome and IDs stay outside the model input. Each
    returned record has the exact source/task hash needed by plan().
    This is a source adapter, not independent exam execution.
    """
    from pathlib import Path
    from tools import conductor_closed_learning as lane
    from tools import conductor_live_experience_intake_r1 as intake
    from tools import conductor_live_experience_train_r1 as native

    root=intake.ROOT/"candidates"
    paths=native.git("ls-tree","-r","--name-only","-z","HEAD","--",str(root))
    repository=contract["baseline"]["repository"]
    context=contract["baseline"]["configuration"]["context_length"]
    records=[]
    for raw in paths.split(b"\x00"):
        if not raw:
            continue
        path=Path(raw.decode("utf-8"))
        if path.parent!=root or path.suffix!=".json":
            continue
        obj=lane.published(path)
        intake.validate_candidate(obj,path.stem)
        ident=obj["identity"]
        if ident["repository"]!=repository or ident["attempt"]!=1:
            continue
        for task in obj["tasks"]:
            raw_input=task["input"]
            ids=native.feature(ident["workflow"],raw_input["job"],raw_input["step"],context)
            if ids is None:
                continue
            row={**ident,"root":obj["root"],"task":task["task_id"],
                 "feature_sha256":protocol.sha(ids),"target":task["observed_target"],
                 "created_at":obj["run_metadata"]["created_at"],
                 "source_receipt_sha256":obj["sha256"]}
            records.append(validate(row,repository))
            need(len(records)<=MAX_ROWS,"G67_PANEL_SOURCE_BOUND")
    validate_receipt_consistency(records)
    return records


def paired_panel_metrics(panel, parent_outputs, candidate_outputs):
    """Frozen acquisition/application metrics, not a MAAT attestation.

    A future independent consumer must reexecute both checkpoints on the
    frozen source-bound panel, then supply exact paired outputs. No model
    outputs are considered during panel construction.
    """
    import math
    expected=[(row["root"],row["task"],row["feature_sha256"],row["target"]) for row in panel]
    need(len(expected)==len(set(expected))==6
         and all(sum(row[3]==label for row in expected)==3 for label in ("success","failure")),
         "G67_METRIC_PANEL_BALANCE")
    def checked(outputs):
        need(type(outputs) is list and len(outputs)==len(expected),"G67_METRIC_OUTPUT_COUNT")
        for row,ident in zip(outputs,expected,strict=True):
            need(set(row)=={"root","task","feature_sha256","target","prediction","nll"}
                 and tuple(row[k] for k in ("root","task","feature_sha256","target"))==ident
                 and row["prediction"] in ("success","failure")
                 and type(row["nll"]) in (int,float) and math.isfinite(row["nll"]) and row["nll"]>=0,
                 "G67_METRIC_OUTPUT_BIND")
        return [row["prediction"]==row["target"] for row in outputs],math.fsum(row["nll"] for row in outputs)/len(outputs)
    p,a=checked(parent_outputs)
    c,b=checked(candidate_outputs)
    need(a>0,"G67_METRIC_PARENT_LOSS")
    new=sum(not x and y for x,y in zip(p,c,strict=True))
    lost=sum(x and not y for x,y in zip(p,c,strict=True))
    classes={label:sum(ok and row[3]==label for ok,row in zip(c,expected,strict=True))
             for label in ("success","failure")}
    gain=(a-b)/a
    return {"new_correct":new,"previously_correct_lost":lost,"candidate_correct_by_class":classes,
            "parent_mean_nll":a,"candidate_mean_nll":b,"mean_nll_relative_gain":gain,
            "criteria_met":bool(new>=1 and lost==0 and all(classes.values()) and gain>=.0005),
            "independent_exam":False,"production_authority":False}
