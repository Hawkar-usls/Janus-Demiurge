"""COUNTERFORECAST R1: new, chronological real Actions readback, research only.
No production dispatch, no weights, no simulation. This is retrospective,
not a prospective operational experiment. R13 reveal replication is separate.
"""
import base64
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
import types
from tools import tachyon_temporal_anchor_r1 as anchor
from tools.essence_v36_juxtapose_exact import search_mode
from tools.future_observer_r1 import write_new
from janus_model.extensions import temporal_address as t, tachyon_causal_memory as tc
from janus_model.extensions.tachyon_memory_value import organic_workflow_baseline_r37 as baseline

REPO="Hawkar-usls/Janus-Demiurge"
START="2026-12-26"
FIT="2026-12-27T00:00:00Z"
END="2026-12-29T22:00:00"
WORKFLOWS=anchor.WORKFLOWS
ROOT=Path(os.environ["RUNNER_TEMP"])/"counterforecast-r1"
ROOSTERS=("559118577bef4cc3c828181ea9761efb5578d670",
          "research/roosters/temporal_behavior_intelligence.py",
          "2aeeac48a0d1af219def9aa808e5b8694f85f42f")
AURA=("50669f8ac382a315961ccbe84719ecc56bb97c0b",
      "tools/aura_akinator_markov_cortex.py",
      "bcc7f982bc8e24ba852a9562f4d9bbfedefb6f40")
METHODS=("frozen","rolling","short")
def require(ok,why):
    if not ok: raise ValueError(why)
def pinned_module(name, spec):
    ref,path,blob=spec
    endpoint=f"repos/{REPO}/contents/{path}?ref={ref}"
    obj=json.loads(subprocess.check_output(["gh","api","--method","GET",endpoint],timeout=30))
    raw=base64.b64decode(obj["content"])
    require(obj["sha"]==blob and hashlib.sha1(b"blob %d\0"%len(raw)+raw).hexdigest()==blob,"PINNED_SOURCE")
    # Load exact inspected owner-authored draft module without merging it.
    mod=types.ModuleType(name);mod.__file__=path;sys.modules[name]=mod
    exec(compile(raw,path,"exec"),mod.__dict__)
    return mod
def write(name,obj):
    write_new(ROOT/(name+".json"),t.seal(obj))
def read(name):
    obj=json.loads((ROOT/(name+".json")).read_bytes())
    require(t.verified(obj),"RECEIPT_SEAL")
    return obj
def fetch():
    return [anchor.fetch_window(wf,START,END) for wf in WORKFLOWS]
def avail(rows,asof):
    return [r for r in rows if anchor.eligible(r) and anchor.stamp(r["updated_at"])<=asof
            and anchor.stamp(r["created_at"])<=asof]
def prob(rows):
    return baseline(rows)["p_workflow_success"]
def chron_order(rows):
    return sorted(rows,key=lambda r:(anchor.stamp(r["updated_at"]),r["id"]))
def context_gap(roosters,rows,target,wf,asof):
    # Only starts already observed and outcomes whose conservative availability
    # precedes decision time; target label is never in ROOSTERS input.
    prefix=[]
    for r in rows:
        if r["id"]!=target["id"] and anchor.stamp(r["created_at"])>asof:continue
        known=r["id"]!=target["id"] and anchor.eligible(r) and anchor.stamp(r["updated_at"])<=asof
        prefix.append({"id":r["id"],"name":wf,"head_sha":r["head_sha"],"created_at":r["created_at"],
                       "html_url":f"https://github.com/{REPO}/actions/runs/{r['id']}",
                       "status":r["status"] if known else None,"conclusion":r["conclusion"] if known else None})
    packet={"workflow_runs":prefix}
    evidence=roosters.analyze(packet,t.digest(packet))
    require(not evidence["rejected"] and evidence["r8_admission"]=="HOLD" and
            evidence["model_training"] is False and evidence["juxtapose_activation"] is False,"ROOSTERS_BOUNDARY")
    entries=evidence["observations"]; row=next(x for x in entries if x["run_id"]==str(target["id"]))
    prior=[x["seconds_since_previous_start"] for x in entries if x["run_id"]!=str(target["id"])
           and x["seconds_since_previous_start"] is not None and x["seconds_since_previous_start"]>0][-8:]
    gap=row["seconds_since_previous_start"]; centre=median(prior) if len(prior)>=4 else None
    shift=bool(centre and gap is not None and (gap<centre/2 or gap>centre*2))
    return {"gap_seconds":gap,"prior_gap_median":centre,"timing_shift":shift,"roosters_sha256":t.digest(evidence)}

def projection(windows,issued):
    roosters=pinned_module("counterforecast_roosters",ROOSTERS)
    aura=pinned_module("counterforecast_aura",AURA)
    mode=search_mode(0.,0)
    require(mode=="COLD_JUXTAPOSE_FULL","JUXTAPOSE_MODE")
    records=[]; holds=[]
    for w in windows:
        wf=w["workflow"]
        if w["status"]!="READBACK_COMPLETE_API_SCOPE":
            holds.append({"workflow":wf,"reason":w["status"]});continue
        rows=w["rows"]
        frozen_history=chron_order(avail(rows,anchor.stamp(FIT)-dt.timedelta(seconds=1)))[-12:]
        if len(frozen_history)<3:
            holds.append({"workflow":wf,"reason":"FROZEN_SUPPORT","n":len(frozen_history)});continue
        frozen=prob(frozen_history); feedback=[]
        for target in rows:
            if anchor.stamp(target["created_at"])<anchor.stamp(FIT):continue
            asof=anchor.stamp(target["created_at"])-dt.timedelta(seconds=1)
            known=chron_order(avail(rows,asof))
            if len(known)<3:
                holds.append({"workflow":wf,"target_id":target["id"],"reason":"PREFIX_SUPPORT"});continue
            history=[anchor.event(r,wf) for r in known]
            clock=tc.freeze_temporal_anchor(history,as_of=anchor.iso(asof),
                replay_issued_at=issued,horizon_seconds=1)
            permitted=set(clock["known_event_ids"])
            require(permitted=={str(r["id"]) for r in known} and str(target["id"]) not in permitted,"TEMPORAL_LEAK")
            gap=context_gap(roosters,rows,target,wf,asof)
            probs={"frozen":frozen,"rolling":prob(known[-12:]),"short":prob(known[-3:])}
            # All forecasts evaluated; no WARM/HOT search authority.
            settled=[x for x in feedback if x["known_at"]<=asof][-12:]
            losses={k:mean([(x["p"][k]-x["y"])**2 for x in settled]) for k in METHODS} if settled else {}
            rate_shift=abs(probs["short"]-frozen)>=.20
            stale=gap["timing_shift"] or rate_shift
            chosen="frozen"; reason="KEEP_FROZEN"; advice=None
            if stale and len(settled)>=6:
                best=min(METHODS,key=lambda k:(losses[k],METHODS.index(k)))
                if best!="frozen" and losses[best]+.01<=losses["frozen"]:
                    # AURA information-gain advisor uses the actual estimated
                    # likelihoods; equal prior is a fixed research choice.
                    advice=aura.propose((.5,.5),[aura.Question("observe_next_outcome",
                                              (probs["frozen"],probs[best]))],budget=0)
                    require(not advice["training_authorized"] and not advice["generation_promotion_authorized"]
                            and not advice["evidence_authority"],"AURA_AUTHORITY")
                    if advice["selected"] is not None:
                        chosen=best;reason="STALE_RECOMPUTE_ADVISORY"
                    else:reason="HOLD_NO_INFORMATION_GAIN"
                else:reason="HOLD_NO_PRIOR_GAIN"
            elif stale:reason="HOLD_SETTLED_SUPPORT"
            record={"workflow":wf,"target_id":target["id"],"target_created_at":target["created_at"],
                "source_head_sha":target["head_sha"],"decision_as_of":anchor.iso(asof),
                "anchor":clock,"frozen_history_ids":[r["id"] for r in frozen_history],
                "recent_history_ids":[r["id"] for r in known[-12:]],
                "settled_feedback_ids":[x["id"] for x in settled],"previous_brier":losses,
                "probabilities":probs,"roosters":gap,"rate_shift":rate_shift,
                "stale_signal":stale,"choice":chosen,"reason":reason,"aura_advice":advice,
                "juxtapose_mode":mode,"p_selected":probs[chosen],"training_admission":False}
            records.append(record)
            # Label only becomes admissible to a later target after updated_at.
            # Never score this target inside its own forecast.
            if anchor.eligible(target):
                feedback.append({"id":target["id"],"known_at":anchor.stamp(target["updated_at"]),
                                 "y":int(target["conclusion"]=="success"),"p":probs})
    return {"records":records,"holds":holds,"mode":"RETROSPECTIVE_AS_OF_ONLY",
            "training_admission":False,"promotion_authority":False,"authority_delta":0}
def prepare():
    issued=anchor.iso(dt.datetime.now(anchor.UTC))
    require(anchor.day(END)<anchor.stamp(issued),"WINDOW_NOT_CLOSED")
    windows=fetch()
    write("source",{"schema":"janus.counterforecast.r1.source","windows":windows,"issued":issued,
                    "source":"GITHUB_ACTIONS_PLATFORM_API_READBACK","training_admission":False})
    project=projection(windows,issued)
    write("projection",{"schema":"janus.counterforecast.r1.projection","issued":issued,**project})
    print("COUNTERFORECAST_PROJECTION",len(project["records"]),len(project["holds"]))
def evaluate():
    source=read("source");p=read("projection");fresh=fetch()
    # Full independent platform re-fetch of the fixed completed date window.
    require(len(fresh)==len(source["windows"]),"SOURCE_WINDOW_COUNT")
    for a,b in zip(source["windows"],fresh):
        require(a["workflow"]==b["workflow"] and a["status"]==b["status"] and
                a["rows"]==b["rows"] and a["reported_count"]==b["reported_count"],"SOURCE_READBACK_CHANGED")
    replay=projection(fresh,source["issued"])
    require(replay["records"]==p["records"] and replay["holds"]==p["holds"],"PROJECTION_REPLAY_MISMATCH")
    labels={(w["workflow"],r["id"]):r for w in fresh for r in w["rows"]}
    scored=[];not_scorable=[]
    for row in replay["records"]:
        actual=labels[(row["workflow"],row["target_id"])]
        if not anchor.eligible(actual):
            not_scorable.append({"workflow":row["workflow"],"target_id":row["target_id"],
                                 "conclusion":actual["conclusion"]});continue
        y=int(actual["conclusion"]=="success")
        scored.append({"workflow":row["workflow"],"target_id":row["target_id"],
                       "actual":y,"actual_available_at":actual["updated_at"],
                       "stale_signal":row["stale_signal"],"choice":row["choice"],
                       "losses":{**{k:(p-y)**2 for k,p in row["probabilities"].items()},
                                 "adaptive":(row["p_selected"]-y)**2}})
    values={k:mean(x["losses"][k] for x in scored) if scored else None for k in (*METHODS,"adaptive")}
    changes=[x for x in scored if x["choice"]!="frozen"]
    status=("HOLD_SUPPORT" if len(scored)<20 or len(changes)<6 else
            "SHADOW_GAIN_OBSERVED_NOT_ADMITTED" if values["adaptive"]<min(values[k] for k in METHODS)
            else "NO_INCREMENTAL_GAIN")
    result={"schema":"janus.counterforecast.r1.result","status":status,
            "scope":"real closed historical readback; no prospective operational or Native claim",
            "source_sha256":source["sha256"],"projection_sha256":p["sha256"],
            "fixed_window":[START,FIT,END],"source_readback_complete":True,
            "n_forecasts":len(replay["records"]),"n_scored":len(scored),
            "n_stale":sum(x["stale_signal"] for x in scored),"n_recomputed":len(changes),
            "scores":values,"scored":scored,"not_scorable":not_scorable,"holds":replay["holds"],
            "roosters_source":list(ROOSTERS),"aura_cortex_source":list(AURA),
            "juxtapose_scope":"COLD search policy and alternative enumeration only, not a SAT solver execution",
            "future_observer_scope":"sealed forecast/readback protocol; separate R13 disclosure experiment",
            "training_admission":False,"promotion_authority":False,"authority_delta":0,
            "survive":"UNCHANGED_NOT_RUN","maat":"UNCHANGED_NOT_RUN"}
    write("result",result)
    print("COUNTERFORECAST_RESULT",json.dumps(result,sort_keys=True))
if __name__=="__main__":
    ROOT.mkdir(parents=True,exist_ok=True)
    {"prepare":prepare,"evaluate":evaluate}[sys.argv[1]]()
