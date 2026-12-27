import copy
import pytest
from tools import conductor_closed_learning as lane
from tools import native_selective_plasticity_r65g as native
from tools import conductor_survive_r8_admit as r8

def fixtures():
    agents=["SCOUT_DEMIHEAD_08","SCOUT_INAIHR_03"]
    flags={"authority":False,"production_promotion":False,"independent_exam":False}
    held=[{"root":str(i),"task":str(i),"target":label}
          for i,label in enumerate(("success","success","failure","failure"))]
    plan=lane.sealed({"schema":"janus.survive.r8.fresh.paired.plan.v1",
        "source_g2":"a"*64,"arms":["FIXED","ADAPTIVE"],
        "method":"FIT_ONLY_PAIRED_SMOOTH_WORST_CLASS_NLL_V1","risk":native.RISK,
        "agents":agents,"held":held,**flags})
    def scores(predictions,nll):
        return {"mean":nll,"per_group":[dict(r,prediction=prediction,nll=nll)
                                      for r,prediction in zip(held,predictions,strict=True)]}
    parent=scores(["failure"]*4,1.)
    control=scores(["failure"]*4,.9)
    candidate=scores(["success","failure","failure","failure"],.8)
    row={"parent_held":parent,"current_held":candidate,"accepted":1,"rejected":5,
        "retention":{"passed":True},"protected_no_harm":True,"local_dual_pass":True,
        "task_acquisition":{"new_correct":1,"lost_held":0,"lost_previous":0,
                            "functional_gain_local":True,"independent_exam":False}}
    fixed=dict(row,current_held=control)
    result={"schema":"janus.survive.r8.fresh.result.v1","source_g2":"a"*64,
            "gs_delta":0,"plan":plan["sha256"],
            "agents":{a:{"FIXED":copy.deepcopy(fixed),"ADAPTIVE":copy.deepcopy(row)} for a in agents},**flags}
    return plan,result

def test_r8_positive_is_research_only():
    plan,result=fixtures()
    report=native.r8_agent_gate(plan,lane.sealed(result),"a"*64)
    assert report["matched_research_admissible"] is True
    assert report["authority"] is report["independent_exam"] is False
    assert report["source_r8_plan"]==plan["sha256"]

def test_r8_negative_retention_or_no_gain_holds():
    plan,result=fixtures()
    result["agents"]["SCOUT_DEMIHEAD_08"]["ADAPTIVE"]["retention"]["passed"]=False
    report=native.r8_agent_gate(plan,lane.sealed(result),"a"*64)
    assert not report["matched_research_admissible"]
    assert "RETENTION_FAILED" in report["blockers"]["SCOUT_DEMIHEAD_08"]

def test_r8_forged_or_mismatched_receipt_rejected():
    plan,result=fixtures()
    sealed=lane.sealed(result)
    sealed["source_g2"]="b"*64
    with pytest.raises(ValueError):
        native.r8_agent_gate(plan,sealed,"a"*64)
    result["plan"]="b"*64
    with pytest.raises(ValueError):
        native.r8_agent_gate(plan,lane.sealed(result),"a"*64)

def test_r8_missing_plan_never_runs(monkeypatch,tmp_path):
    monkeypatch.setattr(r8.r7runner,"scope",lambda role:None)
    monkeypatch.setattr(r8,"committed_plan",lambda *a:None)
    # Use the actual four-element historical tuple expected by mesh dispatch.
    monkeypatch.setattr(r8,"source_context",lambda *a:((None,None,None,None),None,None,None,None,None,tmp_path,None))
    monkeypatch.setattr(r8.r6c,"execute",lambda *a,**kw:pytest.fail("unadmitted training"))
    assert r8.run_committed({}, {}, role="admit") is None


def test_maat_metrics_no_authority_and_no_lost_answers():
    from janus_model.extensions.g67_prospective_panels import paired_panel_metrics
    panel=[{"root":str(i),"task":str(i),"feature_sha256":str(i),
            "target":"success" if i<3 else "failure"} for i in range(6)]
    parent=[dict(row,prediction="failure",nll=1.) for row in panel]
    child=[dict(row,prediction=row["target"],nll=.9) for row in panel]
    result=paired_panel_metrics(panel,parent,child)
    assert result["criteria_met"] and not result["independent_exam"]
    child[-1]["prediction"]="success"
    assert not paired_panel_metrics(panel,parent,child)["criteria_met"]
    child[-1]["task"]="different"
    with pytest.raises(ValueError):
        paired_panel_metrics(panel,parent,child)


def test_old_verbose_task_cannot_be_reused_under_compact_encoding(monkeypatch):
    from tools import conductor_live_experience_intake_r1 as intake
    from tools import conductor_live_experience_train_r1 as trainer
    ident={"repository":"Hawkar-usls/Janus-Demiurge","workflow":".github/workflows/example.yml"}
    job="verify-and-propose"
    step="Source-pinned Rex discovery of one preadmitted pure-code need"
    compact,verbose=r8.g1.encode_feature(ident["workflow"],job,step,trainer,r8.g1.COMPACT_ENCODING)
    assert compact!=verbose and len(compact)<len(verbose)
    obj={"sha256":"sealed-fixture","identity":ident,"tasks":[{"task_id":"task","observed_target":"failure",
                     "input":{"job":job,"step":step}}]}
    row={"root":"root","receipt":"sealed-fixture","task":"task","identity":ident,
         "target":"failure","feature":verbose,"feature_sha256":lane.digest(verbose)}
    monkeypatch.setattr(lane,"published",lambda path:obj)
    monkeypatch.setattr(intake,"validate_candidate",lambda obj,root:None)
    aliases=r8.historical_compact_aliases([row],trainer)
    assert aliases=={lane.digest(compact),lane.digest(verbose)}
    row["receipt"]="wrong"
    with pytest.raises(ValueError):
        r8.historical_compact_aliases([row],trainer)


def test_r8_g66_new_research_runtime_contract():
    # CPU identity fixtures only: no synthetic training data or gradient.
    historical={"torch":"cpu-version","python":"3.11.18","machine":"x86_64",
                "threads":1,"interop_threads":1,"deterministic":True,"mkldnn":False,
                "cpu":{"vendor_id":"GenuineIntel","model name":"historical"}}
    current=copy.deepcopy(historical)
    current["cpu"]={"vendor_id":"AuthenticAMD","model name":"research"}
    proof=native.parent_runtime_binding(historical,current,r8_custody=True)
    assert proof["historical"]==historical and proof["current"]==current
    assert proof["full_fingerprint_match"] is proof["bitwise_replay_claimed"] is False
    assert proof["scope"]=="G66_NEW_RESEARCH_STATE_RESTORE"
    with pytest.raises(ValueError,match="R65G_EXACT_RUNTIME"):
        native.parent_runtime_binding(historical,current,r8_custody=False)
    assert native.parent_runtime_binding(historical,historical,r8_custody=False)["full_fingerprint_match"]

    for key,value in (("torch","other"),("python","3.12"),("machine","arm64"),
                      ("threads",2),("interop_threads",2),("deterministic",False),
                      ("mkldnn",True),("cpu",{})):
        mismatch=copy.deepcopy(current)
        mismatch[key]=value
        with pytest.raises(ValueError,match="R65G_G66_RUNTIME_SEMANTICS"):
            native.parent_runtime_binding(historical,mismatch,r8_custody=True)
    missing=copy.deepcopy(current)
    del missing["deterministic"]
    with pytest.raises(ValueError,match="R65G_G66_RUNTIME_SEMANTICS"):
        native.parent_runtime_binding(historical,missing,r8_custody=True)
