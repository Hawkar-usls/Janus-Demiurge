"""TACHYON R1.4E memory-value feature contract.
Storage/transport integrity is not causal utility. No score without real paired
evidence and a separately validated predictive model. No retention authority.
"""
import math
import re
from janus_model.extensions import temporal_address as t

SCHEMA = "janus.tachyon.memory_value.features.r14e.v1"
FEATURES = ("log_archive_bytes", "steps", "observed_parameter_fraction",
            "unknown_preclip_fraction", "mean_small_gradient_fraction",
            "mean_preclip_norm", "max_preclip_norm")
HEX = re.compile(r"[0-9a-f]{64}")


def _number(x, low=0.0, high=None):
    if type(x) not in (float, int) or not math.isfinite(x) or x < low or (
            high is not None and x > high):
        raise ValueError("MEMORY_VALUE_NUMBER")
    return float(x)


def features(archive, archive_bytes):
    # This is only a structural feature extractor. The caller must replay
    # the original NIMB remote ACK and source receipts before admission.
    if (not isinstance(archive, dict) or not t.verified(archive)
            or archive.get("schema") != "janus.nimb.maat.gradient_memory.v1"
            or type(archive.get("authority_delta")) is not int
            or archive["authority_delta"] != 0
            or archive.get("training_authority") is not False
            or archive.get("promotion_authority") is not False
            or type(archive_bytes) is not int or not 0 < archive_bytes <= 1024 * 1024):
        raise ValueError("MEMORY_VALUE_ARCHIVE")
    steps = archive.get("steps")
    rows = archive.get("rows")
    if type(steps) is not int or not 1 <= steps <= 512 or not isinstance(rows, list) or len(rows) != 2*steps:
        raise ValueError("MEMORY_VALUE_COVERAGE")
    identity = archive.get("training_identity_sha256")
    if not isinstance(identity, str) or not HEX.fullmatch(identity):
        raise ValueError("MEMORY_VALUE_IDENTITY")
    unknown = total = observed = 0
    small, norms = [], []
    for i in range(steps):
        pre, terminal = rows[2*i:2*i+2]
        for row, slot in ((pre, "preclip"), (terminal, "terminal")):
            if (not isinstance(row, dict) or not t.verified(row)
                    or row.get("schema") != "janus.maat.gradient_receipt.r14b.v1"
                    or row.get("ordinal") != i+1 or row.get("slot") != slot
                    or row.get("run_id") != archive.get("run")
                    or row.get("run_attempt") != archive.get("attempt")
                    or row.get("source_sha") != archive.get("source_sha")
                    or row.get("training_identity_sha256") != identity):
                raise ValueError("MEMORY_VALUE_ROW_BINDING")
        if terminal.get("status") != "STEP_COMPLETED":
            raise ValueError("MEMORY_VALUE_TERMINAL")
        norms.append(_number(terminal["preclip_norm"]))
        if pre.get("status") == "UNKNOWN_OBSERVER_ERROR":
            unknown += 1
            continue
        params = pre.get("parameters")
        if pre.get("status") != "OBSERVATION_ONLY" or not isinstance(params, list) or not 0 < len(params) <= 256:
            raise ValueError("MEMORY_VALUE_PARAMETERS")
        names = set()
        for p in params:
            name = p["name"]
            if not isinstance(name, str) or not name or name in names:
                raise ValueError("MEMORY_VALUE_PARAMETER_ID")
            names.add(name)
            total += 1
            state = p.get("state")
            if state == "OBSERVED":
                _number(p["rms"])
                small.append(_number(p["small_fraction"], high=1.0))
                observed += 1
            elif state not in ("FROZEN", "MISSING", "UNKNOWN_EMPTY_OR_NONFINITE", "UNKNOWN_NONFINITE_DERIVED"):
                raise ValueError("MEMORY_VALUE_PARAMETER_STATE")
    if archive.get("unknown_preclip_count") != unknown:
        raise ValueError("MEMORY_VALUE_UNKNOWN_COUNT")
    # Missing values are explicit, never filled with optimistic zeros.
    vector = [math.log1p(archive_bytes), float(steps),
              observed/total if total else None, unknown/steps,
              sum(small)/len(small) if small else None,
              sum(norms)/len(norms), max(norms)]
    return t.seal({"schema": SCHEMA, "archive_sha256": archive["sha256"],
                   "training_identity_sha256": identity, "feature_names": list(FEATURES),
                   "features": vector, "archive_bytes": archive_bytes,
                   "scope": "STRUCTURAL_FEATURES_NOT_CAUSAL_UTILITY",
                   "authority_delta": 0})


def memory_value_status(archive, archive_bytes):
    row = features(archive, archive_bytes)
    return {"status": "HOLD_NO_ATTESTED_PAIRED_MEMORY_UTILITY_MODEL",
            "feature_receipt": row, "expected_utility": None,
            "value_per_byte": None, "delete_authority": False,
            "training_authority": False, "promotion_authority": False}


# Separate feature/target domain: no legacy encoder defaults or legacy pickle.
EPISTEMIC_FEATURES_R19 = ("demand", "input_bytes", "compute_ns",
                          "reuse_ns", "setup_ns", "source_read_ns")


def epistemic_value_status_r19(plan, demand, source_read_ns):
    """Read-only typed feature receipt and analytical baseline, not an MLP fit.
    Source reads are measured common input costs, not counterfactual acquisition
    costs. No causal label or neural forecast is invented.
    """
    if (not isinstance(plan, dict) or not t.verified(plan)
            or plan.get("schema") != "janus.tachyon.utility.r18.plan.v1"
            or plan.get("scope") != "LOCAL_CONTROLLED_REUSE_ALREADY_ACQUIRED_INPUT"
            or plan.get("authority_delta") != 0 or plan.get("training_admission") is not False):
        raise ValueError("EPISTEMIC_PLAN")
    t.sha(plan["group"])
    if type(demand) is not int or not 1 <= demand <= 8192:
        raise ValueError("EPISTEMIC_DEMAND")
    size = plan["input_bytes"]
    if type(size) is not int or not 0 < size <= 262144:
        raise ValueError("EPISTEMIC_INPUT")
    cal = plan["calibration"]
    vals = [cal[k] for k in ("compute_ns", "reuse_ns", "setup_ns")]
    if any(type(v) is not int or not 0 <= v <= 10**12 for v in vals):
        raise ValueError("EPISTEMIC_COST")
    if source_read_ns is not None and (type(source_read_ns) is not int
                                     or not 0 <= source_read_ns <= 10**12):
        raise ValueError("EPISTEMIC_SOURCE_COST")
    compute, reuse, setup = vals
    return t.seal({"schema": "janus.tachyon.epistemic_value.features.r19.v1",
                   "plan_sha256": plan["sha256"], "group": plan["group"],
                   "feature_names": list(EPISTEMIC_FEATURES_R19),
                   "features": [demand, size, compute, reuse, setup, source_read_ns],
                   "analytic_local_utility_ns": demand*compute - setup - demand*reuse,
                   "source_cost_scope": "OBSERVED_SHARED_INPUT_COST_NOT_COUNTERFACTUAL",
                   "full_acquisition_utility_ns": None, "neural_prediction": None,
                   "status": "HOLD_NO_ADMITTED_CAUSAL_UTILITY_MODEL",
                   "training_admission": False, "authority_delta": 0, "gs_delta": 0})


def profitability_r23(analytic_route_ns, neural_route_ns=None, inference_ns=None,
                      lifecycle_ns=None, horizon=None):
    """Exact accounting only. Route costs include acquisition, verification and
    application, excluding separately charged inference and lifecycle costs.
    Lifecycle includes training, calibration, evaluation and distribution.
    A hypothetical horizon is not observed demand. Never grants admission.
    """
    values=(analytic_route_ns, neural_route_ns, inference_ns, lifecycle_ns)
    for value in values:
        if value is not None and (type(value) is not int or not 0<=value<=10**15):
            raise ValueError("PROFITABILITY_COST")
    if horizon is not None and (type(horizon) is not int or not 1<=horizon<=10**9):
        raise ValueError("PROFITABILITY_HORIZON")
    marginal=None
    break_even=None
    net=None
    if all(x is not None for x in values[:3]):
        marginal=analytic_route_ns-neural_route_ns-inference_ns
        if lifecycle_ns is not None and marginal>0:
            break_even=lifecycle_ns//marginal+1
        if lifecycle_ns is not None and horizon is not None:
            net=horizon*marginal-lifecycle_ns
    return t.seal({"schema":"janus.tachyon.profitability.r23.v1",
        "analytic_route_ns":analytic_route_ns,"neural_route_ns":neural_route_ns,
        "incremental_inference_ns":inference_ns,"lifecycle_ns":lifecycle_ns,
        "assumed_horizon":horizon,"marginal_gain_ns":marginal,
        "minimum_positive_horizon":break_even,"net_horizon_gain_ns":net,
        "status":"HOLD_MISSING_COSTS_OR_HORIZON" if net is None else
                 ("POSITIVE_ACCOUNTING_ONLY" if net>0 else "NONPOSITIVE_ACCOUNTING_ONLY"),
        "independent_exam":False,"training_admission":False,
        "production_authority":False,"gs_delta":0})


def local_profitability_ceiling_r23(cohort):
    """Upper bound on saved route time on these observed two-arm pairs only.
    An oracle selecting the faster measured arm is not a deployable predictor.
    Repeated demand scenarios are not independent training samples.
    """
    from tools.beacon_external_receiver import check
    check(cohort)
    if (cohort.get("schema")!="janus.tachyon.utility.r18.cohort.v1"
            or cohort.get("training_admission") is not False
            or cohort.get("authority_delta")!=0):
        raise ValueError("PROFITABILITY_COHORT")
    rows=[]
    groups=set()
    for group in cohort["groups"]:
        if group.get("status")!="LOCAL_PAIRED_COST_CANDIDATE":
            continue
        check(group)
        check(group["plan"])
        if (group["group"] in groups or group["group"]!=group["plan"]["group"]
                or group["plan"]["scope"]!="LOCAL_CONTROLLED_REUSE_ALREADY_ACQUIRED_INPUT"):
            raise ValueError("PROFITABILITY_GROUP")
        groups.add(group["group"])
        plans={p["demand"]:p["baseline_choice"] for p in group["plan"]["plans"]}
        seen=set()
        for row in group["observations"]:
            n=row["demand"]
            choice=row["baseline_choice"]
            a,b=(row["cost"][k]["wall_ns"] for k in ("compute","reuse"))
            if (n in seen or choice not in ("compute","reuse") or plans.get(n)!=choice
                    or row["output_parity"] is not True
                    or any(type(v) is not int or not 0<=v<=10**15 for v in (a,b))
                    or row["delta_wall_ns"]!=a-b):
                raise ValueError("PROFITABILITY_PAIR")
            seen.add(n)
            chosen=a if choice=="compute" else b
            rows.append({"group":group["group"],"demand":n,"analytic_cost_ns":chosen,
                         "observed_oracle_cost_ns":min(a,b),"oracle_saving_ceiling_ns":chosen-min(a,b)})
        if seen!=set(plans):
            raise ValueError("PROFITABILITY_INCOMPLETE")
    total=sum(r["oracle_saving_ceiling_ns"] for r in rows)
    return t.seal({"schema":"janus.tachyon.profitability.local_ceiling.r23.v1",
        "source_cohort_sha256":cohort["sha256"],"rows":rows,"pair_count":len(rows),
        "distinct_groups":len(groups),"total_oracle_saving_ceiling_ns":total if rows else None,
        "mean_ceiling_ns":total/len(rows) if rows else None,
        "candidate_costs":None,"net_neural_gain_ns":None,
        "scope":"OBSERVED_LOCAL_TWO_ARM_ORACLE_CEILING_NOT_GENERALIZATION",
        "status":"HOLD_NO_MEASURED_NEURAL_POLICY",
        "training_admission":False,"production_authority":False,"gs_delta":0})


def vascular_transport_observation_r27(receipt):
    """Transport observation, never scientific utility or independent admission.
    Keep unknown and failed attempts distinct; observed bytes are post-outcome.
    """
    from tools.beacon_external_receiver import check
    check(receipt)
    p=receipt["plan"];check(p)
    if (receipt.get("schema")!="janus.physarius.cognitive_economy.r25.result.v1"
            or p.get("schema")!="janus.physarius.cognitive_economy.r25.plan.v1"
            or p.get("scope")!="ONE_PUBLIC_PINNED_DOCUMENT_READ_ONLY"
            or receipt.get("training_admission") is not False
            or receipt.get("authority_delta")!=0 or p.get("authority_delta")!=0
            or receipt.get("independent_exam") is not False
            or p.get("arms") not in (["API","PHYSARIUS"],["PHYSARIUS","API"])
            or set(receipt["arms"])!={"API","PHYSARIUS"}):
        raise ValueError("VASCULAR_SCOPE")
    for k in ("commit","blob","native_module_commit","native_module_blob","head"):
        if not isinstance(p[k],str) or not re.fullmatch(r"[a-f0-9]{40}",p[k]):
            raise ValueError("VASCULAR_PIN")
    if (type(p["max_output_bytes"]) is not int or not 0<p["max_output_bytes"]<=65536
            or not isinstance(p["run"],str) or not p["run"].isdigit()):
        raise ValueError("VASCULAR_BOUNDS")
    rows=[]
    for name in p["arms"]:
        a=receipt["arms"][name]
        elapsed=a["elapsed_ns"]
        if type(elapsed) is not int or not 0<=elapsed<=10**12 or a["status"] not in ("VERIFIED","HOLD"):
            raise ValueError("VASCULAR_ATTEMPT")
        verified=a["status"]=="VERIFIED"
        if verified:
            t.sha(a["sha256"])
            if type(a["document_bytes"]) is not int or not 0<a["document_bytes"]<=p["max_output_bytes"]:
                raise ValueError("VASCULAR_DOCUMENT_SIZE")
            if name=="PHYSARIUS":
                r=a["native_receipt"]
                if (r.get("schema")!="janus.physarius.git_selective_pull_receipt.v1"
                        or r.get("repo")!=p["repository"] or r.get("path")!=p["path"]
                        or r.get("requested_ref")!=p["commit"] or r.get("resolved_commit_sha")!=p["commit"]
                        or r.get("git_blob_sha")!=p["blob"] or r.get("content_sha256")!=a["sha256"]
                        or r.get("bytes")!=a["document_bytes"] or r.get("source_mutation_authority") is not False
                        or r.get("status")!="BOUND_BLOB_PULL_OK"):
                    raise ValueError("VASCULAR_RECEIPT_BINDING")
        rows.append({"route":name,"status":"VERIFIED" if verified else "UNKNOWN",
                     "elapsed_ns":elapsed,"document_bytes":a["document_bytes"] if verified else None,
                     "content_sha256":a["sha256"] if verified else None,"transport_bytes":None})
    a,b=receipt["arms"]["API"],receipt["arms"]["PHYSARIUS"]
    parity=(a["status"]==b["status"]=="VERIFIED" and a["sha256"]==b["sha256"]
            and a["document_bytes"]==b["document_bytes"])
    if parity and (receipt.get("output_parity") is not True
                   or receipt.get("delta_wall_ns")!=a["elapsed_ns"]-b["elapsed_ns"]):
        raise ValueError("VASCULAR_PAIR_BINDING")
    if not parity and (receipt.get("output_parity") is True or receipt.get("delta_wall_ns") is not None):
        raise ValueError("VASCULAR_FALSE_PARITY")
    return t.seal({"schema":"janus.tachyon.vascular_transport.r27.observation.v1",
        "source_receipt_sha256":receipt["sha256"],"source_plan_sha256":p["sha256"],
        "source_identity":{"repository":p["repository"],"commit":p["commit"],"path":p["path"],"blob":p["blob"]},
        "run":p["run"],"head":p["head"],"attempts":rows,"verified_output_parity":parity,
        "observed_api_minus_physarius_ns":a["elapsed_ns"]-b["elapsed_ns"] if parity else None,
        "knowledge_utility_label":None,"availability_probability":None,
        "preacquisition_size_feature":None,"neural_prediction":None,
        "status":"TRANSPORT_COST_CANDIDATE" if parity else "HOLD_UNMATCHED_TRANSPORT",
        "scope":"MEASURED_TRANSPORT_ONLY_EXCLUDES_NATIVE_MODULE_CHECKOUT",
        "roots_native_ack":None,"nimb_ack":None,"independent_exam":False,
        "training_admission":False,"authority_delta":0,"gs_delta":0})


def vascular_forecast_r28(plan, prior_receipts):
    """Pre-acquisition historical baseline, never a fitted neural model.
    Caller must restore independently pinned prior receipts before freezing
    this plan; a self-hash or smaller GitHub run ID is not proof of custody.
    Use only the exact source identity and same native module version.
    """
    from tools.beacon_external_receiver import check
    check(plan)
    if (plan.get("schema")!="janus.physarius.cognitive_economy.r25.plan.v1"
            or plan.get("scope")!="ONE_PUBLIC_PINNED_DOCUMENT_READ_ONLY"
            or plan.get("authority_delta")!=0
            or plan.get("arms") not in (["API","PHYSARIUS"],["PHYSARIUS","API"])
            or not isinstance(plan.get("run"),str) or not plan["run"].isdigit()
            or len(plan["run"])>20
            or type(plan.get("max_output_bytes")) is not int
            or not 0<plan["max_output_bytes"]<=65536):
        raise ValueError("VASCULAR_FORECAST_PLAN")
    for key in ("head","commit","blob","native_module_commit","native_module_blob"):
        if not isinstance(plan.get(key),str) or not re.fullmatch(r"[a-f0-9]{40}",plan[key]):
            raise ValueError("VASCULAR_FORECAST_PIN")
    keys=("repository","commit","path","blob","native_module_commit",
          "native_module_blob","max_output_bytes")
    if not isinstance(prior_receipts,list) or len(prior_receipts)>64:
        raise ValueError("VASCULAR_FORECAST_HISTORY_BOUND")
    history=[];seen=set();seen_runs=set();sizes=set()
    for raw in prior_receipts:
        observation=vascular_transport_observation_r27(raw)
        old=raw["plan"]
        if int(old["run"])>=int(plan["run"]):
            raise ValueError("VASCULAR_FORECAST_NONPRIOR")
        if raw["sha256"] in seen:
            raise ValueError("VASCULAR_FORECAST_REPLAY")
        seen.add(raw["sha256"])
        if any(old[k]!=plan[k] for k in keys):
            continue
        if old["run"] in seen_runs:
            raise ValueError("VASCULAR_FORECAST_DUPLICATE_RUN")
        seen_runs.add(old["run"])
        for a in observation["attempts"]:
            if a["status"]=="VERIFIED":
                sizes.add(a["document_bytes"])
        history.append(observation)
    if len(sizes)>1:
        raise ValueError("VASCULAR_FORECAST_SIZE_DRIFT")
    estimates={}
    for route in ("API","PHYSARIUS"):
        attempts=[a for h in history for a in h["attempts"] if a["route"]==route]
        verified=[a["elapsed_ns"] for a in attempts if a["status"]=="VERIFIED"]
        # Include unsuccessful attempt cost, without imputing a failure
        # probability or claiming completion cost for unsuccessful attempts.
        all_costs=sorted(a["elapsed_ns"] for a in attempts)
        mid=len(all_costs)//2
        med=(all_costs[mid]+all_costs[(len(all_costs)-1)//2])//2 if all_costs else None
        estimates[route]={"historical_attempts":len(attempts),
            "verified_attempts":len(verified),"unknown_attempts":len(attempts)-len(verified),
            "historical_total_attempt_ns":sum(all_costs),
            "estimated_attempt_wall_ns":med,
            "availability_probability":None,"expected_complete_delivery_ns":None}
    return t.seal({"schema":"janus.tachyon.vascular_forecast.r28.v1",
        "plan_sha256":plan["sha256"],"run":plan["run"],"head":plan["head"],
        "history_receipts":sorted(h["source_receipt_sha256"] for h in history),
        "historical_document_bytes":next(iter(sizes)) if sizes else None,
        "size_scope":"EXACT_IMMUTABLE_BLOB_HISTORY_NOT_NETWORK_BYTES",
        "routes":estimates,"matched_prior_runs":len(history),
        "status":"HISTORICAL_POINT_BASELINE_UNCALIBRATED" if history else "ABSTAIN_NO_MATCHED_HISTORY",
        "selected_route":None,"neural_prediction":None,"knowledge_utility":None,
        "independent_exam":False,"training_admission":False,"authority_delta":0,"gs_delta":0})


def vascular_forecast_feedback_r28(frozen, receipt):
    """Evaluate a previously frozen baseline; caller must verify freeze
    chronology from independently recorded logs. No training or authority.
    """
    if not isinstance(frozen,dict) or not t.verified(frozen):
        raise ValueError("VASCULAR_FORECAST_SEAL")
    actual=vascular_transport_observation_r27(receipt)
    if (frozen.get("schema")!="janus.tachyon.vascular_forecast.r28.v1"
            or frozen.get("plan_sha256")!=actual["source_plan_sha256"]
            or frozen.get("run")!=actual["run"] or frozen.get("head")!=actual["head"]
            or frozen.get("training_admission") is not False
            or frozen.get("authority_delta")!=0
            or set(frozen["routes"])!={"API","PHYSARIUS"}):
        raise ValueError("VASCULAR_FORECAST_BINDING")
    rows=[]
    for a in actual["attempts"]:
        predicted=frozen["routes"][a["route"]]["estimated_attempt_wall_ns"]
        if predicted is not None and (type(predicted) is not int or not 0<=predicted<=10**12):
            raise ValueError("VASCULAR_FORECAST_PREDICTION")
        rows.append({"route":a["route"],"predicted_attempt_ns":predicted,
            "actual_attempt_ns":a["elapsed_ns"],"actual_status":a["status"],
            "absolute_error_ns":abs(predicted-a["elapsed_ns"]) if predicted is not None else None})
    return t.seal({"schema":"janus.tachyon.vascular_forecast_feedback.r28.v1",
        "forecast_sha256":frozen["sha256"],"observation_sha256":actual["sha256"],
        "rows":rows,"chronology_independently_verified":False,
        "training_admission":False,"independent_exam":False,"authority_delta":0,"gs_delta":0})


# R3.6: independent operational feature domain. Never reuse memory-value or
# legacy outcome weights for this task. Missing measurements remain null.
ORGANIC_FEATURES_R36 = ("observed_active_runs","observed_recent_runs",
                        "observed_recent_successes","observed_recent_failures",
                        "observed_recent_completed","median_completed_wall_seconds")

def organic_observation_r36(audit):
    if (not isinstance(audit,dict) or not t.verified(audit)
            or audit.get("schema")!="janus.organic.execution.audit.r36.v1"
            or audit.get("authority_delta")!=0 or audit.get("training_admission") is not False
            or audit.get("scope")!="PUBLIC_REPOSITORY_METADATA_ONLY"):
        raise ValueError("ORGANIC_AUDIT")
    rows=audit.get("repositories")
    if not isinstance(rows,list) or not 1<=len(rows)<=200:
        raise ValueError("ORGANIC_COVERAGE")
    features_out=[]
    seen=set()
    for row in rows:
        repo=row.get("repository")
        if not isinstance(repo,str) or not re.fullmatch(r"Hawkar-usls/[A-Za-z0-9_.-]+",repo) or repo.lower() in seen:
            raise ValueError("ORGANIC_IDENTITY")
        seen.add(repo.lower())
        if row.get("membership")!="CANONICAL":
            continue
        values=[row.get(k) for k in ORGANIC_FEATURES_R36]
        for i,v in enumerate(values):
            if v is not None:
                _number(v)
                if i<5 and type(v) is not int:raise ValueError("ORGANIC_COUNT")
        features_out.append({"repository":repo,"organ_ids":row.get("organ_ids",[]),
            "features":values,"missing_mask":[v is None for v in values],
            "source_run_ids":row.get("recent_run_ids",[]),"source_head_sha":row.get("head_sha")})
    return t.seal({"schema":"janus.tachyon.organic_observation.features.r36.v1",
        "audit_sha256":audit["sha256"],"observed_utc":audit["observed_utc"],
        "feature_names":list(ORGANIC_FEATURES_R36),"rows":features_out,
        "global_native_training":audit.get("native_training"),
        "scout_observation":audit.get("scout_observation"),
        "prediction":None,"prediction_status":"HOLD_NO_PROSPECTIVE_MATCHED_OUTCOMES",
        "training_admission":False,"production_authority":False,
        "authority_delta":0,"gs_delta":0})


def organic_workflow_baseline_r37(rows):
    """Prospective reference estimator; not a trained neural model."""
    import statistics
    if not isinstance(rows,list) or len(rows)>20:
        raise ValueError("ORGANIC_HISTORY_BOUND")
    ids=set();times=[];good=0
    for row in rows:
        if (type(row.get("id")) is not int or row["id"] in ids
                or row.get("conclusion") not in ("success","failure")):
            raise ValueError("ORGANIC_HISTORY_IDENTITY")
        ids.add(row["id"]);good+=row["conclusion"]=="success"
        if row.get("wall_seconds") is not None:
            times.append(_number(row["wall_seconds"],high=86400))
    n=len(rows)
    return {"p_workflow_success":(good+1)/(n+2) if n>=3 else None,
            "p_workflow_failure":(n-good+1)/(n+2) if n>=3 else None,
            "wall_seconds":statistics.median(times) if len(times)>=3 else None}


def terminal_attention_observation_r40(packet):
    """Accept sealed attention measurements as observations, not policy or learning admission."""
    import datetime as dt
    if (not t.verified(packet) or packet.get("schema")!="janus.terminal.adaptive_attention.r40.v1"
        or packet.get("label_scope")!="WORKFLOW_FAILURE_PROXY_NOT_INTELLECTUAL_VALUE"
        or packet.get("production_admission") is not False or packet.get("authority_delta")!=0
        or packet.get("features")!=["history_failure_probability","last_failure","history_count_scaled","recent_failure_fraction","schedule_event"]):
        raise ValueError("ATTENTION_PACKET")
    def stamp(s):return dt.datetime.fromisoformat(s.replace("Z","+00:00"))
    cutoff=stamp(packet["observed_before_utc"])
    history=packet["source_history"]
    samples=packet["training_samples"]
    if not 0<=len(history)<=2400 or not 0<=len(samples)<=2400:raise ValueError("ATTENTION_BOUND")
    by_id={}
    for h in history:
        k=(h["repo"],h["id"])
        if (k in by_id or not re.fullmatch(r"Hawkar-usls/[A-Za-z0-9_.-]+",h["repo"])
            or type(h["id"]) is not int or h["conclusion"] not in ("success","failure")
            or stamp(h["updated_at"])>=cutoff):raise ValueError("ATTENTION_HISTORY")
        by_id[k]=h
    by_sample={}
    for s in samples:
        k=(s["repo"],s["id"])
        if k in by_sample or k not in by_id:raise ValueError("ATTENTION_REPLAY")
        h=by_id[k]
        if any(s.get(field)!=h.get(field) for field in h):raise ValueError("ATTENTION_SOURCE")
        prior=sorted((x for x in history if x["repo"]==s["repo"] and x["workflow_id"]==s["workflow_id"]
            and x["id"]!=s["id"] and stamp(x["updated_at"])<stamp(s["created_at"])),
            key=lambda x:(x["updated_at"],x["id"]))[-12:]
        n=len(prior)
        if n<3:raise ValueError("ATTENTION_PRIOR")
        yy=[int(x["conclusion"]=="failure") for x in prior]
        p=(sum(yy)+1)/(n+2)
        expected=[p,yy[-1],n/12,sum(yy[-3:])/3,int(s["event"]=="schedule")]
        if (s["x"]!=expected or s["baseline_p"]!=p or s["prior_run_ids"]!=[x["id"] for x in prior]
            or s["y"]!=int(h["conclusion"]=="failure")):raise ValueError("ATTENTION_FEATURES")
        by_sample[k]=s
    fit=packet["fit"];weights=fit.get("weights")
    result=None
    if fit["status"]=="SHADOW_TRAINED":
        if fit.get("production_admission") is not False or not isinstance(weights,list) or len(weights)!=6 or any(type(v) not in (int,float) or not math.isfinite(v) for v in weights):
            raise ValueError("ATTENTION_WEIGHTS")
        c=stamp(fit["cutoff_utc"])
        train=[s for s in samples if stamp(s["updated_at"])<c]
        test=[s for s in samples if stamp(s["created_at"])>=c]
        if (len(train)!=fit["train_n"] or len(test)!=fit["test_n"] or not test or len(train)<30
            or sorted(s["id"] for s in train)!=sorted(fit["train_ids"])
            or sorted(s["id"] for s in test)!=sorted(fit["test_ids"])
            or {s["id"] for s in train}&{s["id"] for s in test}):raise ValueError("ATTENTION_SPLIT")
        def predict(x):
            z=weights[0]+sum(a*b for a,b in zip(x,weights[1:]))
            return 1/(1+math.exp(-max(-35,min(35,z))))
        b=sum((s["baseline_p"]-s["y"])**2 for s in test)/len(test)
        q=sum((predict(s["x"])-s["y"])**2 for s in test)/len(test)
        if not (math.isclose(b,fit["baseline_brier"],abs_tol=1e-12) and math.isclose(q,fit["shadow_brier"],abs_tol=1e-12)):
            raise ValueError("ATTENTION_SCORE")
        result={"train_n":len(train),"test_n":len(test),"test_failures":sum(s["y"] for s in test),
                "baseline_brier":b,"shadow_brier":q,"status":"HISTORICAL_SCORE_RECOMPUTED"}
    return t.seal({"schema":"janus.tachyon.terminal_attention.observation.r40.v1",
        "packet_sha256":packet["sha256"],"registry_run":packet["registry_run"],
        "source_cutoff":packet["observed_before_utc"],"coverage":packet["coverage"],
        "validated_historical_samples":len(samples),"fit_exam":result,
        "native_training":packet.get("native_training"),
        "attention_candidates":packet.get("attention_candidates",[]),
        "mandatory_recent_failures":packet.get("mandatory_recent_failures",[]),
        "feedback_observations":packet.get("feedback",{}).get("rows",[]),
        "historical_feature_recomputation":True,"independent_platform_outcome_attestation":False,
        "training_admission":False,"production_authority":False,"authority_delta":0,"gs_delta":0})
