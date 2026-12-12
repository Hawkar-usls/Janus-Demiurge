"""R13C real workflow outcome intake inside the existing CONDUCTOR.
No synthetic faults, arbitrary code execution, cross-repo write or training admission.
"""
import hashlib,json,os,re,subprocess,sys
from pathlib import Path
from tools.beacon_external_receiver import seal,check,sha
from tools.conductor_organism_observation import gh_read,observe_runs
from tools.key_external_ai_egress import prepare_engineering_advice
from restored.metric_trend_forecaster import MetricTrendForecaster
OUT=Path("demiurge/conductor/state/RUBICON_ORGANIC_FAILURE_R13C.json")
PAIR=(
("Hawkar-usls/Janus-AGAPE",48568981462,48616434502,"7a2ecab03c6933276a313b9f2ccbf71012da4bf41b3ed7a1c56148a5799f6e56"),
("Hawkar-usls/Simptomat",None,48616454809,"b7341386a3fa86560ef806e1e3ac55fa155ce423"),
)
WORKFLOW=".github/workflows/agape-simptomat-tether.yml"
def req(v,msg):
    if not v:raise ValueError(msg)
def meta(repo,rid):
    d=gh_read(f"repos/{repo}/actions/runs/{rid}")
    req(isinstance(d,dict) and d.get("id")==rid and d.get("head_repository",{}).get("full_name")==repo,"RUN_BIND")
    return d
def failures(repo,rid,attempt=None):
    suffix=f"/attempts/{attempt}/jobs?per_page=50" if type(attempt) is int and attempt>0 else "/jobs?per_page=50"
    d=gh_read(f"repos/{repo}/actions/runs/{rid}"+suffix)
    if not isinstance(d,dict) or not isinstance(d.get("jobs"),list):return {"state":"UNKNOWN","steps":[]}
    return {"state":"OBSERVED","run_attempt":attempt if type(attempt) is int and attempt>0 else None,"steps":[{"job_id":j["id"],"job":j["name"],"step":s["name"]} for j in d["jobs"] if j.get("conclusion")=="failure" for s in j.get("steps",[]) if s.get("conclusion")=="failure"][:12]}
def repair_receipt():
    rows=[]
    for repo,before,after,head in PAIR:
        d=meta(repo,after)
        req(d.get("head_sha")==head and d.get("head_branch")=="main" and d.get("path")==WORKFLOW and d.get("status")=="completed" and d.get("conclusion")=="success","REPAIR_AFTER")
        b=None
        if before is not None:
            b=meta(repo,before)
            req(b.get("head_branch")=="main" and b.get("path")==WORKFLOW and b.get("conclusion")=="failure","REPAIR_BEFORE")
        rows.append({"repository":repo,"before_run":before,"after_run":after,"after_head":head,"before_conclusion":b.get("conclusion") if b else None,"after_conclusion":"success","before_failed_steps":failures(repo,before) if before else None})
    return {"status":"OPERATOR_ASSISTED_REAL_REPAIR_RUNS_REVERIFIED","rows":rows,"cause":"HISTORIC_UNAUTHENTICATED_GITHUB_API_RATE_LIMIT","mechanism":"SCOPED_AUTHENTICATED_READ_NO_REDIRECT_NO_RETRY","autonomous_repair":False,"independent_snap":False,"weight_training":False,"source_pair_payload_sha256":"f029e8d6d57b53154482b11e3dde6b082884fbf6f1df2fbc7f3770b6a80b9c72","payload_basis":"OPERATOR_OBSERVED_MATCHING_JOB_LOGS_NOT_REDOWNLOADED"}
def oei_r11(obs, repair, cases, previous, run_id):
    """Read-only synthesis of original evidence; no repair or causal admission."""
    r={"schema":"janus.oei.causal_observation.r11.v1","run_id":run_id,
       "manifest_sha":obs["manifest_sha"],"observation_sha256":sha(obs),
       "parent_oei_sha256":None,"parent_run_id":None,"parent_status":"UNKNOWN_NO_PRIOR_OEI",
       "maat":{"status":"UNKNOWN_SOURCE"},"delivery":{"status":"UNKNOWN_SOURCE"},
       "agape_simptomat":repair,"tachyon":{"status":"TREND_ONLY_NOT_CALIBRATED",
           "cases":[{"id":x["id"],"run_id":x["run_id"],"forecast":x["forecast"]} for x in cases]},
       "hypotheses":{"intrinsic_degradation":"UNKNOWN","environment_to_organ":"UNKNOWN",
                     "organ_to_environment":"UNKNOWN"},
       "causal_claim":"NOT_ESTABLISHED","training_admission":False,"repair_authorized":False,
       "authority_delta":0,"gs_delta":0}
    try:
        if previous is not None:
            check(previous)
            if previous["schema"]=="janus.oei.causal_observation.r11.v1" and previous["run_id"]!=run_id and previous["manifest_sha"]==r["manifest_sha"]:
                r.update(parent_oei_sha256=previous["sha256"],parent_run_id=previous["run_id"],
                         parent_status="PRIOR_RECEIPT_CONSUMED_NOT_CAUSAL_PROOF")
            else:
                r["parent_status"]="HOLD_PARENT_SCOPE_OR_REPLAY"
    except (ValueError,KeyError,TypeError,AttributeError):
        r["parent_status"]="HOLD_INVALID_PARENT"
    try:
        raw=Path("janus_model/receipts/training-48743048736.json").read_bytes()
        blob=hashlib.sha1(b"blob "+str(len(raw)).encode()+bytes([0])+raw).hexdigest()
        req(blob=="effc5748834a832fe48be8728d45d6e81897bda9","MAAT_BLOB")
        m=json.loads(raw)
        req(m["schema"]=="janus.model.training_receipt.v2" and m["status"]=="REJECTED","MAAT_SCOPE")
        r["maat"]={"status":"HISTORICAL_REGRESSION_OBSERVED_CAUSE_UNKNOWN",
                   "source_run":48743048736,"source_blob":blob,
                   "adaptive_delta":m["candidate_eval_loss"]-m["incumbent_eval_loss"],
                   "anchor_delta":m["candidate_anchor_eval_loss"]-m["incumbent_anchor_eval_loss"],
                   "new_training":False}
    except (OSError,ValueError,KeyError,TypeError,AttributeError):
        pass
    try:
        route=obs["resource_routing_r36b4"];check(route)
        req(route["schema"]=="janus.key.r36b4.routing_observation.v1","OEI_ROUTE")
        r["delivery"]={"status":route["status"],"source_sha256":route["sha256"],
                       "events":route["events"],"usefulness":"UNKNOWN","contamination":"UNKNOWN"}
    except (ValueError,KeyError,TypeError,AttributeError):
        pass
    return seal(r)

def inherited_failure_memory(previous, manifest_sha, run_id):
    """Only consume a distinct, verified prior ledger from the same manifest."""
    if not previous:
        return {}
    check(previous)
    if (previous.get("schema")!="janus.rubicon.organic_failure.r13c.v1"
            or previous.get("manifest_sha")!=manifest_sha
            or previous.get("run_id")==run_id):
        return {}
    return {(x["repository"].lower(),x["workflow"]):x
            for x in previous.get("selected",[])}


def inherited_priority(item, memory):
    prior=memory.get((item["repository"].lower(),item["workflow"]))
    recurrence=prior is not None and prior["run_id"]!=item["run_id"]
    # New events first, recurring routes before other new events.
    return (not item["new_to_ledger"],not recurrence,item["repository"],item["workflow"],item["id"])


def inherited_diagnostic(item, memory):
    prior=memory.get((item["repository"].lower(),item["workflow"]))
    attempt=item.get("run_attempt")
    if (prior is not None and type(attempt) is int and attempt>0
            and prior.get("run_attempt")==attempt and prior["run_id"]==item["run_id"]
            and prior["head"]==item["head"] and prior["id"]==item["id"]
            and prior.get("job_observation",{}).get("state")=="OBSERVED"
            and prior["job_observation"].get("run_attempt")==attempt
            and prior["job_observation"].get("steps")):
        return prior["job_observation"],"REUSED_EXACT_ATTEMPT_DIAGNOSTIC"
    return None,"FRESH_READ_REQUIRED"


def oei_r12_followup(memory, organs, selected, parent, run_id, manifest_sha):
    outcomes=[]
    for (repo,path),prior in sorted(memory.items()):
        rows=[]
        for organ in organs.values():
            if (organ.get("repository") or "").lower()!=repo:
                continue
            for row in organ.get("observation",{}).get("runs",[]):
                if (row.get("path")==path and row.get("head_branch")=="main"
                        and row.get("status")=="completed"
                        and row.get("conclusion") in ("success","failure")):
                    rows.append(row)
        anchor=next((x for x in rows if x["id"]==prior["run_id"] and x.get("head_sha")==prior["head"]),None)
        stamp=prior.get("created_at") or (anchor or {}).get("created_at")
        later={x["id"]:x for x in rows if stamp and x.get("created_at")
               and x["created_at"]>stamp and x["id"]!=prior["run_id"]}
        successor=min(later.values(),key=lambda x:(x["created_at"],x["id"])) if later else None
        outcomes.append({"prior_failure_id":prior["id"],"repository":prior["repository"],
                         "workflow":path,"prior_run":prior["run_id"],
                         "successor_run":successor["id"] if successor else None,
                         "successor_head":successor.get("head_sha") if successor else None,
                         "outcome":("SUCCESS_OBSERVED" if successor["conclusion"]=="success" else "FAILURE_RECURRED")
                                   if successor else "UNKNOWN_NO_DISTINCT_SUCCESSOR",
                         "causal_prevention":"NOT_ESTABLISHED"})
    return seal({"schema":"janus.oei.heritable_environmental_immunity.r12.v1",
                 "run_id":run_id,"manifest_sha":manifest_sha,
                 "parent_ledger_sha256":parent if memory else None,
                 "prior_routes_used":len(memory),"followups":outcomes,
                 "reused_diagnostic_reads":sum(x.get("diagnostic_source")=="REUSED_EXACT_ATTEMPT_DIAGNOSTIC" for x in selected),
                 "recurrence_priority_count":sum(x.get("inherited_route_recurrence") is True for x in selected),
                 "status":"INHERITED_DIAGNOSTIC_POLICY_APPLIED" if memory else "HOLD_NO_COMPARABLE_PARENT",
                 "prevention_proven":False,"nimb_ack":None,"training_admission":False,
                 "authority_delta":0,"gs_delta":0})


def oei_time(value):
    from datetime import datetime
    try:
        t=datetime.fromisoformat(value.replace("Z","+00:00"))
        return t if t.tzinfo is not None else None
    except (ValueError,TypeError,AttributeError):
        return None


def oei_r13(obs, organs, selected, old, run_id):
    """Prospective bounded comparator; success after advice is not prevention."""
    from datetime import datetime, timezone, timedelta
    manifest=obs["manifest_sha"]
    issued=datetime.now(timezone.utc)
    asof=oei_time(obs.get("observed_at"))
    previous=(old or {}).get("oei_r13")
    pending=[]; resolved=[]; parent=None
    totals={"issued":0,"scored":0,"censored":0,"brier_base_sum":0.0,"brier_recent_sum":0.0}
    if previous:
        check(previous)
        if previous.get("run_id")==run_id and previous.get("manifest_sha")==manifest:
            return previous
        if previous["schema"]=="janus.oei.anticipatory.r13.v1" and previous["manifest_sha"]==manifest and previous["run_id"]!=run_id:
            parent=previous["sha256"]
            pending=list(previous["pending"])
            totals=dict(previous["totals"])
    # Deduplicate aliases; conflicting copies do not supply a usable outcome.
    histories={}; conflicts=set()
    for organ in organs.values():
        repo=(organ.get("repository") or "").lower()
        observation=organ.get("observation",{})
        if not repo or observation.get("state")!="RUN_HISTORY_OBSERVED":
            continue
        bucket=histories.setdefault(repo,{})
        for row in observation.get("runs",[]):
            rid=row.get("id")
            if type(rid) is not int or rid<=0:
                continue
            if rid in bucket and bucket[rid]!=row:
                conflicts.add(repo)
            bucket[rid]=row
    def rows_for(repo):
        return list(histories.get(repo,{}).values()) if repo not in conflicts else []
    # Git commit time is a conservative local durability marker, not independent
    # publication-time attestation. Missing marker prevents scoring.
    durable=None
    if parent:
        try:
            durable=oei_time(subprocess.check_output(
                ["git","log","-1","--format=%cI","--",str(OUT)],
                text=True,timeout=10).strip())
        except (OSError,subprocess.SubprocessError):
            pass
    keep=[]
    for original in pending:
        pred=dict(original)
        start=oei_time(pred["issued_at"]); deadline=oei_time(pred["deadline"])
        if "durable_after" not in pred and durable and start and durable>=start:
            pred["durable_after"]=durable.isoformat()
        durable_after=oei_time(pred.get("durable_after"))
        repo=pred["repository"].lower(); rows=rows_for(repo)
        times=[oei_time(x.get("created_at")) for x in rows]
        covered=bool(asof and start and times and all(t is not None for t in times) and min(times)<=start)
        candidates=[x for x in rows if covered and x.get("path")==pred["workflow"] and x.get("head_branch")=="main"
                    and start<oei_time(x.get("created_at"))<=min(asof,deadline)]
        nxt=min(candidates,key=lambda x:(oei_time(x["created_at"]),x["id"])) if candidates else None
        if nxt and (not durable_after or oei_time(nxt["created_at"])<=durable_after):
            totals["censored"]+=1
            resolved.append({"forecast":pred,"outcome":"UNKNOWN_OUTCOME_BEFORE_VERIFIED_LEDGER_COMMIT","run_id":nxt["id"]})
        elif nxt and nxt.get("status")=="completed" and oei_time(nxt.get("updated_at")) and oei_time(nxt["updated_at"])<=asof:
            outcome=nxt.get("conclusion")
            if outcome in ("success","failure") and type(nxt.get("run_attempt")) is int and nxt["run_attempt"]==1:
                y=int(outcome=="failure")
                a=(pred["p_base"]-y)**2; b=(pred["p_recent"]-y)**2
                totals["scored"]+=1; totals["brier_base_sum"]+=a; totals["brier_recent_sum"]+=b
                resolved.append({"forecast":pred,"outcome":outcome,"run_id":nxt["id"],"head":nxt.get("head_sha"),"attempt":1,
                                 "brier_base":a,"brier_recent":b,"prevention":"NOT_ESTABLISHED"})
            else:
                totals["censored"]+=1
                resolved.append({"forecast":pred,"outcome":"UNKNOWN_NONBINARY_OR_RETRY","run_id":nxt["id"]})
        elif asof and deadline and asof>=deadline:
            totals["censored"]+=1
            resolved.append({"forecast":pred,"outcome":"UNKNOWN_EXPIRED_OR_WINDOW_GAP"})
        else:
            keep.append(pred)
    existing={(x["repository"].lower(),x["workflow"]) for x in keep}
    for item in selected:
        repo=item["repository"].lower(); path=item["workflow"]
        if (repo,path) in existing or len(keep)>=8 or not asof or asof>issued:
            continue
        rows=[x for x in rows_for(repo) if x.get("path")==path and x.get("head_branch")=="main"
              and x.get("status")=="completed" and x.get("conclusion") in ("success","failure")
              and x.get("run_attempt")==1 and oei_time(x.get("created_at")) and oei_time(x.get("updated_at"))
              and oei_time(x["created_at"])<=oei_time(x["updated_at"])<=asof]
        rows.sort(key=lambda x:(oei_time(x["created_at"]),x["id"]))
        if len(rows)<2:
            continue
        ys=[int(x["conclusion"]=="failure") for x in rows]
        weights=[2**(-(len(ys)-1-i)/3) for i in range(len(ys))]
        recent=(1+sum(w*y for w,y in zip(weights,ys)))/(2+sum(weights))
        base=(1+sum(ys))/(2+len(ys))
        pred={"repository":item["repository"],"workflow":path,"issued_at":issued.isoformat(),
              "deadline":(issued+timedelta(hours=24)).isoformat(),"source_observation_sha256":sha(obs),
              "source_runs":[{"id":x["id"],"head":x.get("head_sha"),"conclusion":x["conclusion"]} for x in rows],
              "p_base":base,"p_recent":recent,"issuer_run":run_id,"policy":"BETA1_RECENCY_H3_V1"}
        pred["id"]=sha(pred)
        # A bounded read-only preflight, not a repair or dispatch.
        if recent>=0.6:
            from urllib.parse import quote
            name=path.rsplit("/",1)[-1]
            wf=gh_read(f"repos/{item['repository']}/actions/workflows/"+quote(name,safe=""))
            pred["preflight"]={"status":("ACTIVE_METADATA_ONLY" if wf.get("state")=="active" else "HOLD_WORKFLOW_NOT_ACTIVE")
                if isinstance(wf,dict) and wf.get("path")==path else "UNKNOWN_WORKFLOW_METADATA",
                "repair_authorized":False}
        else:
            pred["preflight"]={"status":"NOT_SELECTED_BELOW_THRESHOLD","repair_authorized":False}
        keep.append(pred); existing.add((repo,path)); totals["issued"]+=1
    n=totals["scored"]
    return seal({"schema":"janus.oei.anticipatory.r13.v1","run_id":run_id,"manifest_sha":manifest,
                 "parent_sha256":parent,"contract_commit":"4e3643182215a497a854a549ca0c53dc69c7afc2",
                 "pending":keep,"resolved_this_cycle":resolved,"totals":totals,
                 "brier_base":totals["brier_base_sum"]/n if n else None,
                 "brier_recent":totals["brier_recent_sum"]/n if n else None,
                 "freeze_scope":"PRIOR_GIT_LEDGER_COMMIT_TIME_NOT_INDEPENDENT_PUBLICATION_ATTESTATION",
                 "prevention_proven":False,"nimb_ack":None,"training_admission":False,
                 "authority_delta":0,"gs_delta":0})


def oei_r13a_exam(anticipation, old):
    """Track three distinct ledger generations; never equate forecast with prevention."""
    check(anticipation)
    run_id=anticipation["run_id"]
    previous=(old or {}).get("oei_r13")
    previous_exam=(old or {}).get("oei_r13a")
    history=[]
    if previous:
        check(previous)
    if previous_exam:
        check(previous_exam)
    if (previous and previous_exam and previous_exam["schema"]=="janus.oei.prospective_exam.r13a.v1"
            and previous_exam["manifest_sha"]==anticipation["manifest_sha"]
            and previous_exam["anticipation_sha256"]==previous["sha256"]
            and previous["run_id"]!=run_id
            and anticipation["parent_sha256"]==previous["sha256"]):
        history=[dict(x) for x in previous_exam["history"][-2:]]
        # Migrate only from the exact sealed immediate parent, never invent older evidence.
        if history and history[-1]["anticipation_sha256"]==previous["sha256"]:
            history[-1]["pending_ids"]=[x["id"] for x in previous["pending"]]
            history[-1]["durable_pending_ids"]=[x["id"] for x in previous["pending"] if x.get("durable_after")]
    elif (previous and not previous_exam
          and previous.get("schema")=="janus.oei.anticipatory.r13.v1"
          and previous["manifest_sha"]==anticipation["manifest_sha"]
          and previous["run_id"]!=run_id
          and anticipation["parent_sha256"]==previous["sha256"]
          and (old or {}).get("run_id")==previous["run_id"]):
        # Bootstrap the first actually persisted forecast, not a fabricated exam receipt.
        history=[{"run_id":previous["run_id"],"anticipation_sha256":previous["sha256"],
                  "parent_sha256":previous["parent_sha256"],
                  "issued_ids":[x["id"] for x in previous["pending"] if x["issuer_run"]==previous["run_id"]],
                  "scored_ids":[x["forecast"]["id"] for x in previous["resolved_this_cycle"]
                                if x.get("outcome") in ("success","failure")
                                and "brier_base" in x and "brier_recent" in x],
                  "pending_ids":[x["id"] for x in previous["pending"]],
                  "durable_pending_ids":[x["id"] for x in previous["pending"] if x.get("durable_after")],
                  "totals":previous["totals"],"origin":"PERSISTED_PRE_EXAM_LEDGER"}]
    if previous_exam and previous_exam.get("run_id")==run_id:
        return previous_exam
    issued=[x["id"] for x in anticipation["pending"] if x["issuer_run"]==run_id]
    scored=[x["forecast"]["id"] for x in anticipation["resolved_this_cycle"]
            if x.get("outcome") in ("success","failure") and "brier_base" in x and "brier_recent" in x]
    current={"run_id":run_id,"anticipation_sha256":anticipation["sha256"],
             "parent_sha256":anticipation["parent_sha256"],"issued_ids":issued,
             "scored_ids":scored,"pending_ids":[x["id"] for x in anticipation["pending"]],
             "durable_pending_ids":[x["id"] for x in anticipation["pending"] if x.get("durable_after")],
             "totals":anticipation["totals"]}
    history.append(current)
    matched=[]
    if len(history)==3:
        first,second,third=history
        if (len({x["run_id"] for x in history})==3
                and second["parent_sha256"]==first["anticipation_sha256"]
                and third["parent_sha256"]==second["anticipation_sha256"]
                and third["totals"]["scored"]>=second["totals"]["scored"]>first["totals"]["scored"]):
            # A forecast can remain pending for many generations. An exact
            # durable pending receipt is a valid antecedent, not a fresh forecast.
            antecedents=set(first["issued_ids"])|set(first.get("durable_pending_ids",[]))
            matched=sorted(antecedents & set(second["scored_ids"]))
    return seal({"schema":"janus.oei.prospective_exam.r13a.v1",
                 "manifest_sha":anticipation["manifest_sha"],"run_id":run_id,
                 "anticipation_sha256":anticipation["sha256"],"history":history,
                 "linked_ledger_generations":len(history),"matched_forecast_ids":matched,
                 "status":"THREE_LEDGER_GENERATIONS_WITH_MATCHED_FORECAST"
                          if matched else "HOLD_PROSPECTIVE_EVIDENCE_INCOMPLETE",
                 "full_conductor_cycles_attested":False,"independent_publication_attested":False,
                 "preventive_intervention_attested":False,"prevention_proven":False,
                 "nimb_ack":None,"training_admission":False,"authority_delta":0,"gs_delta":0})


def oei_r14a_compare(selected, memory, run_id, read_failure):
    """Bounded exact-attempt verification; engineering metric, not causal GS."""
    eligible=[]
    for item in selected:
        cached,source=inherited_diagnostic(item,memory)
        if source=="REUSED_EXACT_ATTEMPT_DIAGNOSTIC":
            eligible.append((item,cached))
    eligible.sort(key=lambda pair:pair[0]["id"])
    audit=None
    reads=0
    if eligible:
        item,cached=eligible[int(run_id)%len(eligible)]
        fresh=read_failure(item["repository"],item["run_id"],item["run_attempt"])
        reads=1
        def normal(value):
            if (not isinstance(value,dict) or value.get("state")!="OBSERVED"
                    or value.get("run_attempt")!=item["run_attempt"]):
                return None
            steps=value.get("steps")
            if not isinstance(steps,list) or not steps:
                return None
            return sorted(json.dumps(x,sort_keys=True) for x in steps)
        a,b=normal(cached),normal(fresh)
        status="UNKNOWN" if a is None or b is None else ("MATCH" if a==b else "MISMATCH")
        audit={"id":item["id"],"repository":item["repository"],"run_id":item["run_id"],
               "attempt":item["run_attempt"],"head":item["head"],"status":status,
               "cached_sha256":sha(cached),"fresh_sha256":sha(fresh)}
        # Use the fresh observation, including an UNKNOWN, rather than passing
        # stale diagnostic evidence to downstream planning.
        item["job_observation"]=fresh
        item["diagnostic_source"]="FRESH_VERIFICATION_"+status
    return audit,reads


def oei_r14b_custody(old, capacity, manifest, run_id):
    """Candidate evidence custody in RUBICON, not native NIMB or training admission."""
    check(capacity)
    previous=(old or {}).get("oei_r14b")
    candidates=[]; parent=None
    if previous:
        check(previous)
        req(previous["schema"]=="janus.oei.heritable_antifragility.r14b.v1","OEI_CUSTODY_SCHEMA")
        if previous["manifest_sha"]==manifest:
            if previous["run_id"]==run_id:
                return previous
            parent=previous["sha256"]; candidates=list(previous["candidates"])
    retained=len(candidates)
    known={x["id"] for x in candidates}
    admitted=[]; rejected=0
    # Preserve the previous live measurement even when this is the first R1.4B cycle.
    sources=[]
    if old and old.get("oei_r14a") and old.get("manifest_sha")==manifest:
        check(old)
        sources.append((old["oei_r14a"],old["sha256"]))
    sources.append((capacity,None))
    for source,ledger_hash in sources:
        check(source)
        audit=source.get("paired_verification")
        if not audit or audit.get("status")!="MATCH" or audit.get("cached_sha256")!=audit.get("fresh_sha256"):
            continue
        evidence={k:audit[k] for k in ("repository","run_id","attempt","head","fresh_sha256")}
        identity=sha(evidence)
        if identity in known:
            continue
        if len(candidates)>=64:
            rejected+=1; continue
        candidate=seal({"id":identity,"evidence":evidence,"diagnostic_id":audit["id"],
                        "source_measurement_sha256":source["sha256"],
                        "source_cycle":source["run_id"],"source_parent_ledger_sha256":ledger_hash,
                        "scope":"EXACT_ATTEMPT_DIAGNOSTIC_EQUIVALENCE_ONLY",
                        "training_admission":False,"transfer_attested":False})
        candidates.append(candidate); known.add(identity); admitted.append(identity)
    for row in candidates:
        check(row)
        req(row["training_admission"] is False and row["transfer_attested"] is False,"OEI_CANDIDATE_SCOPE")
    return seal({"schema":"janus.oei.heritable_antifragility.r14b.v1","run_id":run_id,
                 "manifest_sha":manifest,"parent_custody_sha256":parent,
                 "contract_commit":"0b87ee65fdf51b5504925843c3767c1b6b665236",
                 "candidates":candidates,"retained_count":retained,"new_candidate_ids":admitted,
                 "capacity_hold_count":rejected,
                 "status":"RUBICON_CANDIDATE_CUSTODY_ONLY",
                 "autodidact":"HOLD_TARGET_LOCAL_TRAINING_ADMISSION",
                 "nimb_ack":None,"tachyon":"HOLD_TYPED_CAUSAL_TRIAL",
                 "maat":"HOLD_NO_ADMITTED_TRAINING",
                 "transfer_attested":False,"training_admission":False,"authority_delta":0,"gs_delta":0})



def eternal_immunity_r1(custody, heredity, old, manifest, run_id):
    """Read-only defensive evidence index, not proof of immunity or repair authority."""
    check(custody)
    check(heredity)
    req(custody["manifest_sha"] == heredity["manifest_sha"] == manifest, "IMMUNITY_MANIFEST")
    req(custody["run_id"] == heredity["run_id"] == run_id, "IMMUNITY_RUN")
    req(custody["training_admission"] is False and heredity["training_admission"] is False,
        "IMMUNITY_ADMISSION")
    previous = (old or {}).get("eternal_immunity_r1")
    parent = None
    if previous:
        check(previous)
        if previous["manifest_sha"] == manifest:
            parent = previous["sha256"] if previous["run_id"] != run_id else previous.get("parent_sha256")
    candidates = []
    for row in custody["candidates"]:
        check(row)
        req(row["training_admission"] is False and row["transfer_attested"] is False,
            "IMMUNITY_CANDIDATE_SCOPE")
        # Only an existing exact-attempt evidence reference; never a command or patch.
        candidates.append({"id": row["id"], "evidence_sha256": row["sha256"],
                           "scope": row["scope"], "recipient_reverification": "REQUIRED",
                           "transfer_attested": False})
    req(len(candidates) <= 64 and len({x["id"] for x in candidates}) == len(candidates),
        "IMMUNITY_CANDIDATE_BOUND")
    followups = heredity["followups"]
    outcomes = {k: sum(x["outcome"] == k for x in followups) for k in
                ("SUCCESS_OBSERVED", "FAILURE_RECURRED", "UNKNOWN_NO_DISTINCT_SUCCESSOR")}
    req(sum(outcomes.values()) == len(followups), "IMMUNITY_UNKNOWN_OUTCOME")
    # AIFC's own sealed snapshot is a separate observation, never an agent-protection count.
    aifc = {"status": "HOLD_NO_VALID_SAME_MEMBERSHIP_SNAPSHOT"}
    try:
        from tools.aifc_causal_homeostasis_r15 import unseal, strict
        p = Path("demiurge/conductor/state/AIFC_CAUSAL_HOMEOSTASIS_R15.json")
        req(not p.is_symlink() and p.stat().st_size <= 1024 * 1024, "IMMUNITY_AIFC_BOUND")
        source = strict(p.read_bytes())
        unseal(source)
        req(source["schema"] == "janus.causal_homeostasis.state.v1"
            and source["membership_commit"] == manifest and source["authority"] is False
            and source["learning_authorized"] is False, "IMMUNITY_AIFC_SCOPE")
        aifc = {"status": "SEALED_SAME_MEMBERSHIP_HISTORICAL_SNAPSHOT",
                "source_sha256": source["sha256"], "source_run": source["run"],
                "observed_at": source["observed_at"], "member_count": source["member_count"],
                "approved_replica_member_count": source["approved_replica_member_count"]}
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        pass
    return seal({"schema": "janus.oei.eternal_immunity.r1.v1", "run_id": run_id,
                 "manifest_sha": manifest, "parent_sha256": parent,
                 "custody_sha256": custody["sha256"], "heredity_sha256": heredity["sha256"],
                 "candidate_count": len(candidates), "candidate_references": candidates,
                 "route_followup_counts": outcomes, "aifc": aifc,
                 "secondary_failure_attribution": None, "damage_reproduction": None,
                 "verified_agent_protection_fraction": None, "recipient_ack_count": 0,
                 "prevention_proven": False, "training_admission": False,
                 "repair_authorized": False, "dispatch_authorized": False,
                 "authority_delta": 0, "gs_delta": 0,
                 "status": "HOLD_RECIPIENT_REVERIFICATION_AND_CAUSAL_EVIDENCE_REQUIRED"})



def triage_r1(cases, selected, heredity, anticipation, old, manifest, run_id, observed_at):
    """TRIAGE/DAWN: rank real observed incidents, retain uncertainty and ancestry.
    This is a diagnostic queue, not autonomous patching or calibrated repair value.
    No new network requests; no change to existing intake/KEY fairness budget.
    """
    import math
    check(heredity);check(anticipation)
    req(heredity["manifest_sha"]==anticipation["manifest_sha"]==manifest and heredity["run_id"]==anticipation["run_id"]==run_id,"TRIAGE_SCOPE")
    previous=(old or {}).get("triage_r1")
    parent=None;history=[]
    if previous:
        check(previous)
        req(previous["schema"]=="janus.triage.recovery.r1.v1","TRIAGE_PARENT_SCHEMA")
        if previous["manifest_sha"]==manifest:
            if previous["run_id"]==run_id:return previous
            parent=previous["sha256"]
            history=list(previous["history"])
    now=oei_time(observed_at)
    diagnosed={x["id"]:x for x in selected}
    forecasts={(x["repository"].lower(),x["workflow"]):x for x in anticipation["pending"]}
    # A follow-up is merely a later workflow observation, not proof of repair.
    follow={x["prior_failure_id"]:x for x in heredity["followups"]}
    queue=[]
    for x in cases:
        rid=x["id"];d=diagnosed.get(rid);key=(x["repository"].lower(),x["workflow"])
        t=oei_time(x.get("created_at"))
        age=(now-t).total_seconds() if now and t and now>=t else None
        job=(d or {}).get("job_observation",{})
        exact=(job.get("state")=="OBSERVED" and type(x.get("run_attempt")) is int and x["run_attempt"]>0 and job.get("run_attempt")==x["run_attempt"] and bool(job.get("steps")))
        rec=(d or {}).get("inherited_route_recurrence")
        prediction=forecasts.get(key)
        p=None
        if prediction and type(prediction.get("p_recent")) in (float,int) and math.isfinite(prediction["p_recent"]) and 0<=prediction["p_recent"]<=1:
            p={"p_recent":prediction["p_recent"],"forecast_id":prediction["id"],"calibration":"NOT_VALIDATED_FOR_REPAIR_OR_HAZARD","scored_total":anticipation["totals"]["scored"]}
        # Observed failure is not equivalent to loss of organ capability.
        # No values for W, P(repair), prevented loss, or repair cost are invented.
        route="REVIEW_EXACT_DIAGNOSTIC" if exact else "ACQUIRE_OR_REVERIFY_EVIDENCE"
        queue.append({"id":rid,"repository":x["repository"],"workflow":x["workflow"],"organ":x["organ"],"source_run":x["run_id"],"source_head":x["head"],"source_attempt":x.get("run_attempt"),"age_seconds":age,"age_basis":"RUN_CREATED_AT_TO_OBSERVATION_NOT_DOWNTIME","new_to_intake":x["new_to_ledger"],"recurrence":rec,"diagnostic_status":"EXACT_ATTEMPT_STEPS_OBSERVED" if exact else "UNKNOWN_OR_NOT_SELECTED","diagnostic_sha256":sha(job) if exact else None,"forecast":p,"action_class":route,"functional_damage":None,"criticality":None,"repair_probability":None,"preventable_loss":None,"repair_cost":None,"fish_price":None,"mathematical_priority":None,"repair_authorized":False,"training_admission":False,"followup":follow.get(rid)})
    # Explicit, provisional ordering: new evidence first, then recurrence,
    # then age. No uncalibrated forecast enters ranking. Never treats UNKNOWN
    # as a healthy organ, and does not change the original selection budget.
    queue.sort(key=lambda x:(not x["new_to_intake"],x["recurrence"] is not True,x["age_seconds"] is None,-(x["age_seconds"] or 0),x["repository"],x["workflow"],x["id"]))
    req(len({x["id"] for x in queue})==len(queue),"TRIAGE_DUPLICATE")
    for i,x in enumerate(queue,1):x["diagnostic_rank"]=i
    observations=[]
    for x in heredity["followups"]:
        observations.append({"prior_failure_id":x["prior_failure_id"],"repository":x["repository"],"workflow":x["workflow"],"prior_run":x["prior_run"],"successor_run":x["successor_run"],"successor_head":x["successor_head"],"outcome":x["outcome"],"functional_recovery":None,"causal_prevention":"NOT_ESTABLISHED"})
    event={"run_id":run_id,"parent_sha256":parent,"source_heredity_sha256":heredity["sha256"],"source_forecast_sha256":anticipation["sha256"],"queue_sha256":sha(queue),"queue_count":len(queue),"first_candidate":queue[0]["id"] if queue else None,"followups":observations}
    history=(history+[event])[-16:]
    return seal({"schema":"janus.triage.recovery.r1.v1","run_id":run_id,"manifest_sha":manifest,"parent_sha256":parent,"status":"DIAGNOSTIC_QUEUE_OBSERVED" if queue else "HOLD_NO_OBSERVED_FAILURES_IN_COVERAGE","queue":queue,"source_cases":len(cases),"selected_diagnostics":len(selected),"exact_diagnostics":sum(x["diagnostic_status"]=="EXACT_ATTEMPT_STEPS_OBSERVED" for x in queue),"unknown_diagnostics":sum(x["diagnostic_status"]!="EXACT_ATTEMPT_STEPS_OBSERVED" for x in queue),"mathematical_priority_count":0,"followups":observations,"history":history,"ranking_policy":"NEW_TO_INTAKE_THEN_CONFIRMED_RECURRENCE_THEN_OBSERVED_RUN_AGE","decision_scope":"advisory only; original diagnostic and KEY budget unchanged","native_organs":{"RUBICON":"EXISTING_LIVE_INTAKE","TACHYON":"EXISTING_OEI_FORECAST_READ_ONLY","AGAPE_SIMPTOMAT":"EXISTING_TETHER_EVIDENCE_NOT_NEW_CALL","MonkeyPatcher":"HOLD_TARGET_ADMISSION","FISH":"HOLD_COMPARABLE_REPAIR_COST_NOT_MEASURED","NIMB_ROWAN":"HOLD_INDEPENDENT_CUSTODY_ACK","EGO_MAAT":"HOLD_FUNCTIONAL_EXAM"},"additional_network_reads":0,"provider_calls":0,"autonomous_repairs":0,"new_gradient_updates":0,"repair_authorized":False,"training_admission":False,"production_authority":False,"authority_delta":0,"gs_delta":0})

def main():
    req(os.environ.get("GITHUB_REPOSITORY")=="Hawkar-usls/Janus-Demiurge" and os.environ.get("GITHUB_REF")=="refs/heads/main","MAIN_ONLY")
    obs=json.loads(Path(sys.argv[1]).read_bytes())
    req(obs["schema"]=="janus.demiurge.conductor_organism_observation.v2" and obs["authority_delta"]==0 and obs["dispatch_count"]==0 and obs["member_count"]==len(obs["organs"]),"OBSERVATION")
    prev=None;known=set();prior_oei=None;old=None
    if OUT.is_file():
        old=json.loads(OUT.read_bytes());check(old);req(old["schema"]=="janus.rubicon.organic_failure.r13c.v1","PREVIOUS")
        prev=old["sha256"];known=set(old["seen_failure_ids"]);prior_oei=old.get("oei_r11")
    memory=inherited_failure_memory(old,obs["manifest_sha"],os.environ["GITHUB_RUN_ID"])
    cases=[];dedup=set();covered=set()
    organs=dict(obs["organs"])
    organs["simptomat_explicit_pair"]={"repository":"Hawkar-usls/Simptomat","observation":observe_runs("Hawkar-usls/Simptomat",gh_read)}
    for organ,row in sorted(organs.items()):
        repo=row.get("repository")
        if not isinstance(repo,str) or not re.fullmatch(r"Hawkar-usls/[A-Za-z0-9_.-]+",repo):continue
        observed=row.get("observation",{})
        if observed.get("state")!="RUN_HISTORY_OBSERVED":continue
        covered.add(repo)
        groups={}
        for r in observed.get("runs",[]):
            if r.get("head_branch")!="main" or r.get("status")!="completed" or r.get("conclusion") not in ("success","failure"):continue
            path=r.get("path")
            if not isinstance(path,str) or not path.startswith(".github/workflows/"):continue
            groups.setdefault(path,[]).append(r)
        for path,series in sorted(groups.items()):
            series.sort(key=lambda r:(r.get("created_at") or "",r["id"]))
            last=series[-1]
            if last["conclusion"]!="failure":continue
            ident=sha({"repo":repo,"id":last["id"],"head":last["head_sha"]})
            if ident in dedup:continue
            dedup.add(ident)
            f=MetricTrendForecaster()
            for r in series:
                forecast=f.step(float(r["conclusion"]=="success"),0.0)
            cases.append({"id":ident,"organ":organ,"repository":repo,"workflow":path,"run_id":last["id"],"head":last["head_sha"],"run_attempt":last.get("run_attempt"),"created_at":last.get("created_at"),"new_to_ledger":ident not in known,"forecast":forecast,"forecast_scope":"TREND_NOT_CALIBRATED_FAILURE_PROBABILITY","status":"FAILURE_OBSERVED_CAUSE_UNVERIFIED"})
    cases.sort(key=lambda x:inherited_priority(x,memory))
    selected=cases[:4]
    for item in selected:
        prior=memory.get((item["repository"].lower(),item["workflow"]))
        item["inherited_route_recurrence"]=prior is not None and prior["run_id"]!=item["run_id"]
        diagnostic,source=inherited_diagnostic(item,memory)
        item["diagnostic_source"]=source
        item["job_observation"]=diagnostic if diagnostic is not None else failures(item["repository"],item["run_id"],item.get("run_attempt"))
    audit,verification_reads=oei_r14a_compare(selected,memory,os.environ["GITHUB_RUN_ID"],failures)
    for item in selected:
        item["key_plan"]=prepare_engineering_advice("RUBICON","r13c-"+item["id"][:20],{"repository":item["repository"],"workflow":item["workflow"],"run":item["run_id"],"head":item["head"],"job_observation":item["job_observation"]})
        req(item["key_plan"]["execution_authority"] is False and item["key_plan"]["provider_calls"]==0,"KEY")
    try:repair=repair_receipt()
    except (ValueError,KeyError,TypeError):repair={"status":"HOLD_REAL_REPAIR_METADATA_UNAVAILABLE","autonomous_repair":False}
    ids=sorted(known|{x["id"] for x in selected})
    req(len(ids)<=4096,"LEDGER_BOUND")
    oei=oei_r11(obs,repair,selected,prior_oei,os.environ["GITHUB_RUN_ID"])
    heredity=oei_r12_followup(memory,organs,selected,prev,os.environ["GITHUB_RUN_ID"],obs["manifest_sha"])
    anticipation=oei_r13(obs,organs,selected,old,os.environ["GITHUB_RUN_ID"])
    exam=oei_r13a_exam(anticipation,old)
    fresh_reads=sum(x.get("diagnostic_source")!="REUSED_EXACT_ATTEMPT_DIAGNOSTIC" for x in selected)
    capacity=seal({"schema":"janus.oei.antifragility.r14a.v1","run_id":os.environ["GITHUB_RUN_ID"],
                   "parent_ledger_sha256":prev,"contract_commit":"8d80bb9aa8cf907c78062b996eb67511ba805f05",
                   "selected_count":len(selected),"baseline_defined_reads":len(selected),
                   "fresh_diagnostic_invocations":fresh_reads,"verification_invocations":verification_reads,
                   "avoided_diagnostic_invocations":len(selected)-fresh_reads,
                   "net_avoidance_fraction":(len(selected)-fresh_reads)/len(selected) if selected else None,
                   "paired_verification":audit,"scope":"DIAGNOSTIC_HELPER_INVOCATIONS_NOT_NETWORK_REQUESTS_OR_LATENCY",
                   "status":"ENGINEERING_MEASUREMENT_ONLY","causal_antifragility_proven":False,
                   "training_admission":False,"nimb_ack":None,"gs_delta":0,"authority_delta":0})
    custody=oei_r14b_custody(old,capacity,obs["manifest_sha"],os.environ["GITHUB_RUN_ID"])
    immunity=eternal_immunity_r1(custody,heredity,old,obs["manifest_sha"],os.environ["GITHUB_RUN_ID"])
    check(immunity)
    triage=triage_r1(cases,selected,heredity,anticipation,old,obs["manifest_sha"],os.environ["GITHUB_RUN_ID"],obs.get("observed_at"))
    check(triage)
    print("TRIAGE_R1",json.dumps({k:triage[k] for k in ("status","sha256","queue","exact_diagnostics","unknown_diagnostics","mathematical_priority_count","parent_sha256")},sort_keys=True),flush=True)
    r=seal({"triage_r1":triage,"eternal_immunity_r1":immunity,"oei_r14b":custody,"oei_r14a":capacity,"oei_r13a":exam,"oei_r13":anticipation,"oei_r12":heredity,"oei_r11":oei,"schema":"janus.rubicon.organic_failure.r13c.v1","status":"REAL_FAILURE_INTAKE_READY","run_id":os.environ["GITHUB_RUN_ID"],"parent_observation":prev,"manifest_sha":obs["manifest_sha"],"observed_repositories":len(covered),"record_count":len(cases),"selected_count":len(selected),"new_failure_count":sum(x["new_to_ledger"] for x in selected),"selected":selected,"seen_failure_ids":ids,"real_repair":repair,"source_attempt_count":len(selected),"provider_calls":0,"production_authority":False,"training_eligible_count":0,"native_weight_training":False,"gs_delta":0,"organs":{"BEETLE":"HOLD_NATIVE_INTAKE_INTERFACE_NOT_BOUND","SIMPTOMAT":"REAL_TETHER_RUN_OBSERVED","TACHYON":"RESTORED_METRIC_TREND_FORECASTER","RUBICON":"ACTUAL_KEY_PROPOSAL_ROUTE","MonkeyPatcher":"HOLD_NEW_TARGET_NOT_ADMITTED","AGAPE":"REAL_TETHER_RUN_OBSERVED","AUTODIDACT":"HOLD_NO_TARGET_LOCAL_NATIVE_TRAINING_ADMISSION"}})
    OUT.parent.mkdir(parents=True,exist_ok=True);tmp=OUT.with_suffix(".tmp");tmp.write_text(json.dumps(r,sort_keys=True)+"\n");tmp.replace(OUT)
    print("RUBICON_R13C",json.dumps({k:v for k,v in r.items() if k not in ("selected","seen_failure_ids")},sort_keys=True))
if __name__=="__main__":main()
