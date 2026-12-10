"""Real legacy EventBus probation; no production runtime or arbitrary imports."""
import argparse
import hashlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def load(name,path,blob=None):
    p=ROOT/path
    raw=p.read_bytes()
    if blob is not None:
        actual=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
        if actual!=blob: raise ValueError("SOURCE_BLOB_MISMATCH:"+path)
    spec=importlib.util.spec_from_file_location(name,p)
    obj=importlib.util.module_from_spec(spec)
    sys.modules[name]=obj
    spec.loader.exec_module(obj)
    return obj

def recovery_readback(rows, source, candidate, temporal, seed):
    """Read-only original graph functions over measured cases, not a second graph owner."""
    graph_query=load("janus_reviewed_graph_query","restored/memory_graph_query.py","5e4c5fe35d4c8eefa4dd16246740bb89f74e67c6")
    graph_flow=load("janus_reviewed_graph_flow","restored/hrain_graph_flow_projector.py","c045a6529f653fb5801c1887d78328feb521a6ba")
    nexus=load("janus_reviewed_nexus","restored/legacy_nexus_conductor.py","9b60a4bd252954fb3f6bc71c2e2a25519fb96bd2")
    graph={"nodes":[{"id":"event_bus"},{"id":"snapshot_patch"}],
           "edges":[{"source":"event_bus","target":"snapshot_patch","relation":"candidate_for"}]}
    for row in rows:
        node="case_"+str(row["case"])
        graph["nodes"].append({"id":node,"baseline_pass":row["baseline_pass"],
                               "patched_pass":row["patched_pass"],"rollback_exact":row["rollback_exact"]})
        graph["edges"].append({"source":"snapshot_patch","target":node,"relation":"measured_case"})
    graph_digest=temporal.digest(graph)
    paths=[graph_query.shortest_path(graph,"event_bus","case_"+str(row["case"]),max_edges=2) for row in rows]
    assert all(p["path"]==["event_bus","snapshot_patch","case_"+str(row["case"])] for row,p in zip(rows,paths))
    assert not graph_query.shortest_path(graph,"case_0","event_bus")["found"]
    neighborhood=graph_query.related_subgraph(graph,"snapshot_patch",depth=1)
    assert len(neighborhood["nodes"])==len(rows)+2
    # Read-only HRAiN projection of the measured graph; energy is a diagnostic
    # encoding of observed pass/fail, not a learned weight or scientific score.
    nodes={n["id"]:{"energy":float(n.get("patched_pass",True))} for n in graph["nodes"]}
    edges={e["source"]+"->"+e["target"]:{"weight":1.0} for e in graph["edges"]}
    before=temporal.digest({"nodes":nodes,"edges":edges})
    flow=graph_flow.project(nodes=nodes,edges=edges)
    assert flow["status"]=="PROJECTION_ONLY" and not flow["findings"]
    assert flow["authority"]["mutates_graph"] is False
    assert before==temporal.digest({"nodes":nodes,"edges":edges})
    assert graph_digest==temporal.digest(graph)
    # Original restored NEXUS planning API explicitly requires synthetic_only.
    # Use it only for planning, never mislabel it as runtime service execution.
    roster=[{"id":"event_bus","source_sha256":hashlib.sha256(source).hexdigest(),"dependencies":[],"mode":"SERVICE","capabilities":["PURE_COMPUTE"],"reviewed":True,"synthetic_only":True},
            {"id":"snapshot_patch","source_sha256":hashlib.sha256(candidate.encode()).hexdigest(),"dependencies":["event_bus"],"mode":"PLUGIN","capabilities":["PURE_COMPUTE"],"reviewed":True,"synthetic_only":True}]
    plan=nexus.build_plan(roster,intent="snapshot patch")
    assert plan["status"]=="PLAN_ONLY" and plan["order"]==["event_bus","snapshot_patch"]
    invalid=nexus.build_plan([dict(roster[0],dependencies=["snapshot_patch"]),roster[1]])
    assert invalid["status"]=="HOLD" and "DEPENDENCY_CYCLE" in invalid["reasons"]
    # NIMB temporal journal uses measured evidence, without promoting a patch.
    ledger=temporal.Ledger()
    original_checkpoint=hashlib.sha256(source).hexdigest()
    a=ledger.append("GENESIS","baseline_"+str(seed),{"parents":[],"checkpoint_sha256":original_checkpoint,"evidence_sha256":graph_digest,"outcome":"OBSERVED"})
    # The restored checkpoint remains the original source; the candidate was never installed.
    ledger.append("ADVANCE","rollback_"+str(seed),{"parents":[a["id"]],"checkpoint_sha256":original_checkpoint,"evidence_sha256":temporal.digest(rows),"outcome":"OBSERVED"})
    replay=temporal.Ledger(ledger.events)
    assert replay.tip==ledger.tip
    return {"status":"READ_ONLY_RECOVERY_EVIDENCE","graph_sha256":graph_digest,
            "measured_paths":len(paths),"path_receipts":[p["receipt_sha256"] for p in paths],
            "neighborhood_receipt":neighborhood["receipt_sha256"],
            "hrain_projection_sha256":flow["projection_sha256"],"nexus_plan":plan,
            "nexus_runtime_connected":False,"temporal_journal":ledger.events,
            "persistent_memory_write":False,"authority_delta":0}

def bounded_proposal(inputs, observations, source, candidate, patch_id, temporal, outbox, journal):
    """R2.2 adapter: evidence-triggered proposal, not a recovered PatchGenerator.
    Only the already-reviewed EventBus candidate is in scope; no code generation,
    deployment, gate modification, or autonomous runtime execution.
    """
    if len(inputs)!=len(observations):
        raise ValueError("OBSERVATION_COUNT_MISMATCH")
    failures=[{"case":i,"kind":x[2],"observed":seen}
              for i,(x,(ok,seen)) in enumerate(zip(inputs,observations)) if not ok]
    if not failures:
        return {"status":"NO_FAILURE_NO_PROPOSAL","proposal":None}
    if {r["kind"] for r in failures}!={"late"}:
        return {"status":"UNKNOWN_FAILURE_HOLD","proposal":None}
    # The event is derived from measured behavior, not a prefilled verdict.
    event={"type":"record","kind":"EVENT_BUS_DISPATCH_MEMBERSHIP_FAILURE",
           "target":"janus_genesis/event_bus.py:EventBus.emit",
           "target_sha256":hashlib.sha256(source).hexdigest(),
           "failures":failures}
    # JSON normalization before persistence ensures deterministic comparison.
    event=json.loads(json.dumps(event,sort_keys=True))
    first=outbox.append(journal,event,source="monkey_patcher_probation")
    repeat=outbox.append(journal,event,source="monkey_patcher_probation")
    assert first["appended"] and not repeat["appended"]
    assert first["record"]==repeat["record"]
    witness=outbox.verify(journal)
    assert witness["valid"] and witness["records"]==1
    batch=outbox.transport_batch(journal)
    assert batch["event_count"]==1 and batch["events"][0]==first["record"]
    assert outbox.transport_batch(journal,[first["record"]["event_id"]])["event_count"]==0
    # Candidate identity excludes event multiplicity and binds exact source.
    proposal={"target":event["target"],"target_sha256":event["target_sha256"],
              "patch_id":patch_id,"candidate_sha256":hashlib.sha256(candidate.encode()).hexdigest(),
              "kind":"REVIEWED_FIXED_CANDIDATE_REFERENCE"}
    proposal["proposal_id"]=temporal.digest(proposal)
    return {"status":"PROPOSAL_ONLY","proposal":proposal,
            "event":first["record"],"ledger":witness,
            "failure_count":len(failures),"duplicate_event_refused":True,
            "required_external_gates":["EGO","SNAP!","RUBICON","CONDUCTOR"],
            "original_ouroboros_connected":False,"original_patch_generator_connected":False,
            "original_shrine_connected":False,"hrain_outbox_executed":True,
            "production_admission":False,"authority_delta":0}

def experience_exam(monkey, bus, other, patcher, evaluate, source, seed, inputs, baseline, temporal):
    """Three measured exploration rounds, freeze ranking, then held-out evaluation."""
    import random
    import inspect
    trend=load("janus_reviewed_metric_trend","restored/metric_trend_forecaster.py","62e81e319ab4a17bd4d98b873373f20e211a2472")
    assert monkey.select_candidate(trend.MetricTrendForecaster)["status"]=="HOLD"
    original=type(bus).emit
    trial_rows=[]
    # Separate random streams from the original held-out seed; same workloads across arms.
    rng=random.Random(seed+100000)
    for trial in range(3):
        training=[(rng.randint(2,6),rng.randrange(1,100000),kind)
                  for _ in range(12) for kind in ("ordinary","late")]
        base=[evaluate(bus,*x) for x in training]
        for patch_id in sorted(patcher.PROBATION_CANDIDATES):
            with monkey.reviewed_event_patch(bus,source_bytes=source,patch_id=patch_id):
                assert other.emit.__func__ is original
                got=[evaluate(bus,*x) for x in training]
            rolled=[evaluate(bus,*x) for x in training]
            losses=sum(b[0] and not g[0] for b,g in zip(base,got))
            row={"baseline":sum(x[0] for x in base),"candidate":sum(x[0] for x in got),
                 "total":len(training),"losses":losses,
                 "rollback_exact":rolled==base and bus.emit.__func__ is original}
            monkey.record_candidate_trial(patch_id,trial,**row)
            trial_rows.append({"patch_id":patch_id,"trial":trial,**row})
    state=monkey.save_state()
    restored=patcher.MonkeyPatcher(monkey.integrator)
    restored.load_state(state)
    selection=restored.select_candidate(trend.MetricTrendForecaster)
    assert selection==monkey.select_candidate(trend.MetricTrendForecaster)
    assert selection["status"]=="PROPOSAL_ONLY"
    rejected=[r for r in selection["ranking"] if r["patch_id"]==patcher.NEGATIVE_CONTROL]
    assert len(rejected)==1 and not rejected[0]["eligible"]
    assert any(r["losses"]>0 for r in trial_rows if r["patch_id"]==patcher.NEGATIVE_CONTROL)
    frozen=temporal.digest(selection)
    # Held-out measurements must not alter the already-frozen choice or history.
    realized=[]
    for patch_id in sorted(patcher.PROBATION_CANDIDATES):
        with monkey.reviewed_event_patch(bus,source_bytes=source,patch_id=patch_id):
            got=[evaluate(bus,*x) for x in inputs]
        rollback=[evaluate(bus,*x) for x in inputs]==baseline and bus.emit.__func__ is original
        gain=(sum(x[0] for x in got)-sum(x[0] for x in baseline))/len(inputs)
        losses=sum(b[0] and not g[0] for b,g in zip(baseline,got))
        forecast=next(r["forecast_gain"] for r in selection["ranking"] if r["patch_id"]==patch_id)
        realized.append({"patch_id":patch_id,"candidate_sha256":hashlib.sha256(inspect.getsource(patcher.PROBATION_CANDIDATES[patch_id]).encode()).hexdigest(),
                         "correct":sum(x[0] for x in got),"total":len(inputs),"gain":gain,
                         "losses":losses,"rollback_exact":rollback,"absolute_forecast_error":abs(forecast-gain)})
    selected=next(r for r in realized if r["patch_id"]==selection["selected"])
    assert selected["losses"]==0 and selected["rollback_exact"] and selected["gain"]>0
    assert all(r["rollback_exact"] for r in realized)
    assert temporal.digest(selection)==frozen and monkey.save_state()==state
    return {"status":"BOUNDED_EXPERIENCE_SELECTION_PASS","training_trials":trial_rows,
            "frozen_selection":selection,"frozen_selection_sha256":frozen,
            "heldout_results":realized,"selected_result":selected,"history_readback":True,
            "target_blob":patcher.EVENT_BUS_BLOB,"forecast_scope":"RESTORED_METRIC_TREND_FORECASTER",
            "original_tachyon_world_engine_connected":False,"production_admission":False,"authority_delta":0}

def causal_transfer_exam(monkey, patcher, integrator, temporal, seed):
    """Real second component; controlled membership intervention, not production traffic."""
    trend=load("janus_reviewed_metric_trend_r24","restored/metric_trend_forecaster.py","62e81e319ab4a17bd4d98b873373f20e211a2472")
    source=(ROOT/"janus_genesis/module_integrator.py").read_bytes()
    with tempfile.TemporaryDirectory() as empty:
        target=integrator.ModuleIntegrator(root_dir=empty)
        other=integrator.ModuleIntegrator(root_dir=empty)
        receiver=patcher.MonkeyPatcher(target)
        assert receiver.propose_membership_transfer(target_blob=patcher.INTEGRATOR_BLOB,forecaster_factory=trend.MetricTrendForecaster)["status"]=="HOLD_NO_SOURCE_EXPERIENCE"
        # Cold instance, serialized experience only; not a cross-workflow persistence claim.
        checkpoint=Path(empty)/"experience.json"
        checkpoint.write_text(json.dumps(monkey.save_state(),sort_keys=True))
        receiver.load_state(json.loads(checkpoint.read_text()))
        proposal=receiver.propose_membership_transfer(target_blob=patcher.INTEGRATOR_BLOB,forecaster_factory=trend.MetricTrendForecaster)
        assert proposal["status"]=="HYPOTHESIS_ONLY"
        assert receiver.propose_membership_transfer(target_blob="unknown",forecaster_factory=trend.MetricTrendForecaster)["status"]=="HOLD_UNKNOWN_TARGET"
        frozen=temporal.digest(proposal)
        original=type(target).update
        def run(append_member, fault, value):
            target.modules.clear()
            target.module_classes.clear()
            target.module_files.clear()
            target.dependencies.clear()
            target.integration_history.clear()
            seen=[]
            class Late:
                def __init__(self): pass
                def update(self): seen.append(["late",value])
            class First:
                def __init__(self): pass
                def update(self):
                    seen.append(["first",value])
                    if append_member and "Late" not in target.modules:
                        target.register_module_class("Late",Late)
                        target._init_module("Late")
            class Second:
                def __init__(self): pass
                def update(self):
                    seen.append(["second",value])
                    if fault: raise ValueError("controlled callback failure")
            for cls in (First,Second):
                target.register_module_class(cls.__name__,cls)
                target._init_module(cls.__name__)
            initial_size=len(target.modules)
            errors=[]
            for tick in range(2):
                try: target.update()
                except RuntimeError as exc:
                    errors.append([tick,type(exc).__name__])
            expected=[["first",value],["second",value]]*2
            if append_member: expected.append(["late",value])
            fault_count=target.integration_history["Second"]["fail"]
            return {"trace":seen,"errors":errors,"fault_count":fault_count,
                    "features":{"membership_grew":len(target.modules)>initial_size,"initial_even":initial_size%2==0,"payload_even":value%2==0},
                    "correct":seen==expected and not errors and fault_count==(2 if fault else 0)}
        import random
        rng=random.Random(seed+200000)
        cases=[(append_member,fault,rng.randrange(1,100000))
               for _ in range(8) for append_member in (False,True) for fault in (False,True)]
        baseline=[run(*x) for x in cases]
        with receiver.reviewed_integrator_probation(target,source_bytes=source,forecaster_factory=trend.MetricTrendForecaster):
            assert other.update.__func__ is original
            patched=[run(*x) for x in cases]
        rollback=[run(*x) for x in cases]
        assert target.update.__func__ is original and rollback==baseline
        assert all(p["correct"] for p in patched)
        assert all(b["correct"]== (not x[0]) for x,b in zip(cases,baseline))
        assert all(not b["errors"] for x,b in zip(cases,baseline) if not x[0])
        assert all(b["errors"]==[[0,"RuntimeError"]] for x,b in zip(cases,baseline) if x[0])
        assert all(p==b for x,p,b in zip(cases,patched,baseline) if not x[0])
        assert temporal.digest(proposal)==frozen
        # Difference-in-differences on randomized payloads and callback-failure strata.
        groups={}
        for append_member in (False,True):
            indices=[i for i,x in enumerate(cases) if x[0]==append_member]
            groups[str(append_member)]={"total":len(indices),"baseline":sum(baseline[i]["correct"] for i in indices),
                                        "patched":sum(patched[i]["correct"] for i in indices)}
        effect=(groups["True"]["patched"]-groups["True"]["baseline"])/groups["True"]["total"]-(groups["False"]["patched"]-groups["False"]["baseline"])/groups["False"]["total"]
        assert effect==1.0
        return {"status":"ISOLATED_CAUSAL_TRANSFER_PASS","source":"EventBus.emit","target":"ModuleIntegrator.update",
                "proposal":proposal,"proposal_sha256":frozen,"source_experience_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "groups":groups,"conditional_effect":effect,"retention_losses":sum(b["correct"] and not p["correct"] for b,p in zip(baseline,patched)),
                "cases":[{"append":x[0],"fault":x[1],"value":x[2],"baseline":b,"patched":p} for x,b,p in zip(cases,baseline,patched)],
                "rollback_exact":True,"cold_instance_experience_replay":True,
                "cross_workflow_persistence":False,"production_admission":False,"authority_delta":0}

def scientific_prepare(discovery, observations, temporal, root):
    """Bounded question adapter, original resource policy, forecast and causal preregistration."""
    broker=load("janus_reviewed_key_broker_r27","daddy_keymaster/broker.py","b63233af10b23f17bf69aaa4468d0002727fa32c")
    policy=broker.check_policy(broker.load(ROOT/"daddy_keymaster/POLICY.json"))
    assert policy["providers"]["github_actions"]["enabled"] and policy["paid_resources"] is False
    trend=load("janus_reviewed_trend_r27","restored/metric_trend_forecaster.py","62e81e319ab4a17bd4d98b873373f20e211a2472")
    rule=discovery["rule"]
    # A question is a feature assignment on which the leading explanations disagree.
    rival=next(r for r in discovery["ranking"] if r["feature"]!=rule["feature"])
    assignments=[]
    for row in observations:
        x=row["features"]
        primary=x[rule["feature"]]==rule["active"]
        alternative=x[rival["feature"]]==rival["active"]
        if primary!=alternative and x not in assignments:
            assignments.append(x)
    assert assignments
    question={"kind":"DISCRIMINATING_INTERVENTION","primary":rule["feature"],"rival":rival["feature"],
              "disagreement_assignments":assignments,"question":"Does the intervention retain its predicted benefit when the competing feature disagrees?"}
    forecasts={}
    for active in (False,True):
        group=[r for r in observations if (r["features"][rule["feature"]]==rule["active"]) is active]
        forecaster=trend.MetricTrendForecaster()
        prediction=None
        for row in group:
            prediction=forecaster.step(int(row["after"])-int(row["before"]),int(row["before"] and not row["after"]))
        assert prediction["phase"]=="FORECAST"
        forecasts[str(active)]=prediction
    expected={k:v["predicted_score"] for k,v in forecasts.items()}
    checkpoint=temporal.digest(discovery)
    ledger=temporal.Ledger()
    origin=ledger.append("GENESIS","observation",{"parents":[],"checkpoint_sha256":checkpoint,"evidence_sha256":temporal.digest(observations),"outcome":"OBSERVED"})
    future=ledger.append("FORECAST","prospective",{"anchor":origin["id"],"target":"experiment",
                         "predicted_sha256":temporal.digest(expected),"confidence_ppm":0})
    outbox=load("janus_reviewed_outbox_r27","restored/hrain_event_outbox.py","075e9b484392d73ed4084340b0921131d951f711")
    journal=Path(root)/"science.jsonl"
    packet={"type":"record","phase":"PROSPECTIVE","question":question,"expected":expected,"forecast_id":future["id"],"rule_id":rule["rule_id"]}
    a=outbox.append(journal,packet,source="monkey_scientific_cycle")
    assert a["appended"] and not outbox.append(journal,packet,source="monkey_scientific_cycle")["appended"]
    return {"question":question,"expected":expected,"forecasts":forecasts,"ledger":ledger,"origin":origin,
            "future":future,"outbox":outbox,"journal":journal,"preregistration":temporal.digest(packet),
            "policy_sha256":broker.sha(policy)}

def scientific_resolve(prepared, discovery, holdout, validation, temporal):
    """Resolve previously fixed forecast; graph projection and signed-by-hash local evidence only."""
    rule=discovery["rule"]
    actual={}
    for active in (False,True):
        rows=[r for r in holdout if (r["features"][rule["feature"]]==rule["active"]) is active]
        assert rows
        actual[str(active)]=sum(r["observed_effect"] for r in rows)/len(rows)
    ledger=prepared["ledger"]
    observation=ledger.append("ADVANCE","experiment",{"parents":[prepared["origin"]["id"]],
                    "checkpoint_sha256":temporal.digest(discovery),"evidence_sha256":temporal.digest(actual),"outcome":"OBSERVED"})
    resolved=ledger.append("RESOLVE","resolution",{"forecast":prepared["future"]["id"],"observed_state":observation["id"]})
    assert resolved["value"]["status"]=="MATCH" and actual==prepared["expected"]
    # Wrong forecast cannot pass solely because it is sealed.
    negative=temporal.Ledger()
    origin=negative.append("GENESIS","origin",{"parents":[],"checkpoint_sha256":temporal.digest(discovery),"evidence_sha256":temporal.digest({}),"outcome":"OBSERVED"})
    wrong=negative.append("FORECAST","wrong",{"anchor":origin["id"],"target":"actual","predicted_sha256":temporal.digest({"wrong":True}),"confidence_ppm":0})
    result=negative.append("ADVANCE","actual",{"parents":[origin["id"]],"checkpoint_sha256":temporal.digest(discovery),"evidence_sha256":temporal.digest(actual),"outcome":"OBSERVED"})
    miss=negative.append("RESOLVE","miss",{"forecast":wrong["id"],"observed_state":result["id"]})
    assert miss["value"]["status"]=="MISS"
    graph_query=load("janus_reviewed_graph_r27","restored/memory_graph_query.py","5e4c5fe35d4c8eefa4dd16246740bb89f74e67c6")
    graph_flow=load("janus_reviewed_flow_r27","restored/hrain_graph_flow_projector.py","c045a6529f653fb5801c1887d78328feb521a6ba")
    ids=["observation","question","forecast","experiment","validation"]
    graph={"nodes":[{"id":x} for x in ids],"edges":[{"source":a,"target":b,"relation":"evidence_sequence"} for a,b in zip(ids,ids[1:])]}
    path=graph_query.shortest_path(graph,"observation","validation",max_edges=4)
    assert path["path"]==ids and not graph_query.shortest_path(graph,"validation","observation")["found"]
    flow=graph_flow.project(nodes={x:{"energy":1.0} for x in ids},edges={a+"->"+b:{"weight":1.0} for a,b in zip(ids,ids[1:])})
    assert flow["status"]=="PROJECTION_ONLY" and not flow["findings"]
    outbox=prepared["outbox"]
    record=outbox.append(prepared["journal"],{"type":"record","phase":"RESOLUTION","forecast_id":prepared["future"]["id"],"actual":actual,"validation":validation},source="monkey_scientific_cycle")
    witness=outbox.verify(prepared["journal"])
    assert record["appended"] and witness["valid"] and witness["records"]==2
    assert temporal.Ledger(ledger.events).tip==ledger.tip
    return {"status":"LOCAL_SCIENTIFIC_CYCLE_PASS","question":prepared["question"],"forecast":prepared["forecasts"],
            "preregistration_sha256":prepared["preregistration"],"actual":actual,"forecast_result":resolved["value"]["status"],
            "negative_forecast_result":miss["value"]["status"],"nimb_journal":ledger.document(),
            "graph_path":path,"hrain_projection_sha256":flow["projection_sha256"],"outbox":witness,
            "key_policy_sha256":prepared["policy_sha256"],"paid_allowed":False,
            "akinator_adapter_only":True,"autodidact_native_training":False,"rowan_live_reservation":False,
            "original_ouroboros_connected":False,"original_patch_generator_connected":False,"original_shrine_connected":False,
            "ego_snap_aifc_independent_admission":"HOLD","rubicon_conductor_live_integration":False,
            "production_admission":False,"authority_delta":0}

def discovery_exam(patcher, integrator, events, temporal, seed, transfer_fn):
    """Discover on real EventBus, freeze rule before executing held-out transfer."""
    import random
    rng=random.Random(seed+300000)
    with tempfile.TemporaryDirectory() as empty:
        integ=integrator.ModuleIntegrator(root_dir=empty)
        integ.register_module_class("EventBus",events.EventBus,filepath=str(ROOT/"janus_genesis/event_bus.py"))
        integ._init_module("EventBus")
        bus=integ.modules["EventBus"]
        learner=patcher.MonkeyPatcher(integ)
        source=(ROOT/"janus_genesis/event_bus.py").read_bytes()
        def observe(change,count,value):
            bus._subscribers.clear()
            trace=[]
            def newcomer(**p): trace.append(["late",p["value"]])
            def first(**p):
                trace.append([0,p["value"]])
                if change: bus.subscribe("probe",newcomer)
            bus.subscribe("probe",first)
            for i in range(1,count):
                bus.subscribe("probe",lambda i=i,**p:trace.append([i,p["value"]]))
            initial=len(bus._subscribers["probe"])
            bus.emit("probe",value=value)
            features={"membership_grew":len(bus._subscribers["probe"])>initial,
                      "initial_even":initial%2==0,"payload_even":value%2==0}
            return {"features":features,"trace":trace,
                    "correct":trace==[[i,value] for i in range(count)]}
        cases=[(change,count,2*rng.randrange(1,50000)+parity)
               for _ in range(4) for change in (False,True)
               for count in (2,3) for parity in (0,1)]
        before=[observe(*x) for x in cases]
        with learner.reviewed_event_patch(bus,source_bytes=source):
            after=[observe(*x) for x in cases]
        rollback=[observe(*x) for x in cases]
        observations=[{"case":i,"features":b["features"],"before":b["correct"],"after":a["correct"],"rollback_exact":r==b}
                      for i,(b,a,r) in enumerate(zip(before,after,rollback))]
        discovery=learner.discover_causal_rule(observations)
        assert discovery["status"]=="HYPOTHESIS_ONLY"
        frozen=temporal.digest(discovery)
        rule=discovery["rule"]
        assert rule["feature"]=="membership_grew" and rule["active"] is True
        # Confounded duplicate feature must cause abstention, not arbitrary tie-breaking.
        ambiguous=[dict(r,features=dict(r["features"],duplicate=r["features"][rule["feature"]])) for r in observations]
        assert learner.discover_causal_rule(ambiguous)["status"]=="HOLD_AMBIGUOUS_CAUSE"
        healthy=[dict(r,before=True,after=True) for r in observations]
        assert learner.discover_causal_rule(healthy)["status"]=="HOLD_AMBIGUOUS_CAUSE"
        # Rule predicts the *effect of the fixed intervention*, not the target identity.
        scientific=scientific_prepare(discovery,observations,temporal,empty)
        transfer=transfer_fn()
        holdout=[]
        for i,row in enumerate(transfer["cases"]):
            b,p=row["baseline"],row["patched"]
            active=b["features"][rule["feature"]]==rule["active"]
            predicted=rule["predicted_effect_active" if active else "predicted_effect_inactive"]
            actual=int(p["correct"])-int(b["correct"])
            holdout.append({"case":i,"features":b["features"],"predicted_effect":predicted,
                            "observed_effect":actual,"absolute_error":abs(predicted-actual)})
        error=sum(r["absolute_error"] for r in holdout)/len(holdout)
        assert error==0.0 and temporal.digest(discovery)==frozen
        validation={"status":"HELDOUT_RULE_PASS","rule_id":rule["rule_id"],"target":"ModuleIntegrator.update",
                    "cases":len(holdout),"mean_absolute_error":error,"retention_losses":transfer["retention_losses"],
                    "rollback_exact":transfer["rollback_exact"],"heldout_sha256":temporal.digest(holdout)}
        science=scientific_resolve(scientific,discovery,holdout,validation,temporal)
        memory=learner.remember_causal_rule(discovery,validation)
        state=learner.save_state()
        restored=patcher.MonkeyPatcher(integ)
        restored.load_state(json.loads(json.dumps(state)))
        assert restored.save_state()==state
        assert restored.remember_causal_rule(discovery,validation)==memory
        assert len(restored.save_state()["patch_history"]["r26_causal_rules"])==1
        return {"status":"BOUNDED_CAUSAL_DISCOVERY_PASS","training_target":"EventBus.emit",
                "discovery":discovery,"frozen_discovery_sha256":frozen,
                "observations":observations,"heldout":holdout,"validation":validation,
                "causal_memory":state,"r2_7_scientific_cycle":science,"ambiguity_refused":True,"healthy_no_rule":True,
                "feature_space_designer_defined":True,"patch_intervention_designer_defined":True,
                "persistent_new_rule_cross_run":False,"production_admission":False,"authority_delta":0},transfer

def exam(seed=41):
    import random
    import inspect
    patcher=load("janus_reviewed_monkey","janus_genesis/monkey_patcher.py")
    events=load("janus_reviewed_event_bus","janus_genesis/event_bus.py",patcher.EVENT_BUS_BLOB)
    integrator=load("janus_reviewed_integrator","janus_genesis/module_integrator.py","d9418cf1b2ce70e3f9d4dd2c431b9deef67bcd99")
    planner=load("janus_reviewed_planner","restored/module_integration_planner.py","5b851afb9b2f86ee196b3bbba0eeb617f373ce1d")
    auditor=load("janus_reviewed_auditor","restored/module_auditor.py","1522b2824d7cd9e6ffa597c8a1a4c28241b0db0f")
    temporal=load("janus_reviewed_temporal","janus_model/extensions/temporal_address.py")
    source=(ROOT/"janus_genesis/event_bus.py").read_bytes()
    candidate=inspect.getsource(patcher.snapshot_emit)
    plan=planner.plan([{"id":"event_bus","dependencies":[],"source_sha256":hashlib.sha256(source).hexdigest()},
                       {"id":"snapshot_patch","dependencies":["event_bus"],"source_sha256":hashlib.sha256(candidate.encode()).hexdigest()}])
    assert plan["status"]=="PLAN_ONLY" and plan["order"]==["event_bus","snapshot_patch"]
    audit=auditor.audit_source(candidate)
    # A method replacement is not the historical async run(core) module ABI.
    assert audit["status"]=="REJECT" and {x["kind"] for x in audit["findings"]}=={"ABI_MISSING"}
    rng=random.Random(seed)
    cases=[(rng.randint(1,6),rng.randrange(1,100000)) for _ in range(24)]
    rows=[]
    def evaluate(bus,count,value,kind):
        bus._subscribers.clear()
        seen=[]
        if kind=="late":
            def late(**payload): seen.append(("late",payload["value"]))
            def first(**payload):
                seen.append(("first",payload["value"]))
                bus.subscribe("e",late)
            bus.subscribe("e",first)
            bus.emit("e",value=value)
            expected=[("first",value)]
        else:
            for i in range(count):
                bus.subscribe("e",lambda i=i,**p:seen.append((i,p["value"])))
            bus.emit("e",value=value)
            expected=[(i,value) for i in range(count)]
        return seen==expected,seen
    with tempfile.TemporaryDirectory() as empty:
        # No recursive discovery of repository code: original integrator scans an empty dir.
        integ=integrator.ModuleIntegrator(root_dir=empty)
        integ.register_module_class("EventBus",events.EventBus,filepath=str(ROOT/"janus_genesis/event_bus.py"))
        integ._init_module("EventBus")
        bus=integ.modules["EventBus"]
        monkey=patcher.MonkeyPatcher(integ)
        other=events.EventBus()
        original=type(bus).emit
        inputs=[(count,value,kind) for count,value in cases for kind in ("ordinary","late")]
        baseline=[evaluate(bus,*x) for x in inputs]
        outbox=load("janus_reviewed_outbox","restored/hrain_event_outbox.py","075e9b484392d73ed4084340b0921131d951f711")
        journal=Path(empty)/"patch-proposals.jsonl"
        proposal=bounded_proposal(inputs,baseline,source,candidate,patcher.PATCH_ID,temporal,outbox,journal)
        assert proposal["status"]=="PROPOSAL_ONLY" and proposal["failure_count"]==24
        assert proposal["proposal"]["patch_id"]==patcher.PATCH_ID
        # Healthy observations must not emit a second request.
        healthy=[x for x in baseline if x[0]]
        healthy_inputs=[x for x,b in zip(inputs,baseline) if b[0]]
        assert bounded_proposal(healthy_inputs,healthy,source,candidate,patcher.PATCH_ID,temporal,outbox,journal)["status"]=="NO_FAILURE_NO_PROPOSAL"
        # An ordinary dispatch failure is outside this reviewed candidate's scope.
        assert bounded_proposal([inputs[0]],[(False,[])],source,candidate,patcher.PATCH_ID,temporal,outbox,journal)["status"]=="UNKNOWN_FAILURE_HOLD"
        assert outbox.verify(journal)["records"]==1
        with monkey.reviewed_event_patch(bus,source_bytes=source):
            assert bus.emit.__func__ is patcher.snapshot_emit
            assert other.emit.__func__ is original
            patched=[evaluate(bus,*x) for x in inputs]
            try:
                with monkey.reviewed_event_patch(bus,source_bytes=source):
                    raise AssertionError("REENTRANT_PATCH_ADMITTED")
            except ValueError: pass
        assert bus.emit.__func__ is original and "emit" not in vars(bus)
        rolled=[evaluate(bus,*x) for x in inputs]
        try:
            with monkey.reviewed_event_patch(bus,source_bytes=source):
                raise RuntimeError("INJECTED_PROBATION_FAILURE")
        except RuntimeError as exc:
            assert str(exc)=="INJECTED_PROBATION_FAILURE"
        assert bus.emit.__func__ is original and "emit" not in vars(bus)
        for raw in (source+b"\n",):
            try:
                with monkey.reviewed_event_patch(bus,source_bytes=raw):
                    raise AssertionError("MUTATED_SOURCE_ADMITTED")
            except ValueError: pass
        try:
            with monkey.reviewed_event_patch(other,source_bytes=source):
                raise AssertionError("UNREGISTERED_INSTANCE_ADMITTED")
        except ValueError: pass
        for i,(x,base,new,back) in enumerate(zip(inputs,baseline,patched,rolled)):
            rows.append({"case":i,"kind":x[2],"baseline_pass":base[0],"patched_pass":new[0],
                         "rollback_exact":back==base,"retention_loss":base[0] and not new[0]})
        b=sum(x["baseline_pass"] for x in rows); p=sum(x["patched_pass"] for x in rows)
        restored=all(x["rollback_exact"] for x in rows)
        retained=not any(x["retention_loss"] for x in rows)
        accepted=monkey.record_exam(b,p,restored and retained)
        assert b==24 and p==48 and restored and retained and accepted
        experience=experience_exam(monkey,bus,other,patcher,evaluate,source,seed,inputs,baseline,temporal)
        discovery,transfer=discovery_exam(patcher,integrator,events,temporal,seed,
                                         lambda: causal_transfer_exam(monkey,patcher,integrator,temporal,seed))
        mem=monkey.save_state()
        recovered=patcher.MonkeyPatcher(integ)
        recovered.load_state(mem)
        assert recovered.save_state()==mem
    report={"schema":"janus.monkey_patcher.r2.probation.v1","seed":seed,
            "target":"janus_genesis/event_bus.py:EventBus.emit","target_blob":patcher.EVENT_BUS_BLOB,
            "patch_id":patcher.PATCH_ID,"baseline_correct":b,"patched_correct":p,"total":len(rows),
            "rollback_exact":restored,"retention_losses":0,"exception_rollback":True,
            "wrong_source_refused":True,"unregistered_target_refused":True,"reentrancy_refused":True,
            "other_instance_unchanged":True,"history_readback":True,"history":mem,"cases":rows,
            "integration_plan":plan,"legacy_module_audit":audit,
            "status":"ISOLATED_RUNTIME_PATCH_PASS","authority_delta":0,"production_admission":False,
            "gear_score_delta":0,"neural_training":False,"rubicon_live_connected":False,
            "ego_live_connected":False,"snap_live_connected":False,"conductor_live_connected":False,
            "nimb_temporal_seal_used":True}
    report["r2_6_causal_discovery"]=discovery
    report["r2_4_causal_transfer"]=transfer
    report["r2_3_experience_selection"]=experience
    report["r2_2_evidence_triggered_proposal"]=proposal
    report["r2_1_read_only_recovery"]=recovery_readback(rows,source,candidate,temporal,seed)
    return temporal.seal(report)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=41)
    p.add_argument("--compare",type=Path)
    args=p.parse_args()
    report=exam(args.seed)
    if args.compare:
        assert json.loads(args.compare.read_text())==report,"INDEPENDENT_READBACK_MISMATCH"
    essence=load("janus_reviewed_essence","tools/essence_v43_staging_rollback.py","12e8bd4007072e2c448f18b43736aa0738cb75b3")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    essence.immutable_json(args.out,report)
    print(json.dumps({k:report[k] for k in ("status","baseline_correct","patched_correct","total","rollback_exact","retention_losses","sha256")},sort_keys=True))

if __name__=="__main__": main()
