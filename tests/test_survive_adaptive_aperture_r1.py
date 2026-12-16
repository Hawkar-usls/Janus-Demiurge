from tools.survive_adaptive_aperture_r1 import Aperture, advance, proposal, ARMS, MIN_RISK, MAX_RESEARCH_RISK

def event(state, n, **kwargs):
    return advance(state, evidence_id=f"source-bound-receipt-{n:04d}", fresh=True,
                   arm=kwargs.pop("arm", "REPLAY"), acquired=kwargs.pop("acquired", False),
                   retained=kwargs.pop("retained", True),
                   degraded=kwargs.pop("degraded", False))

def test_stagnation_opens_research_only():
    s = Aperture()
    for i in range(12):
        s = event(s, i)
    assert MIN_RISK < s.research_risk <= MAX_RESEARCH_RISK
    p = proposal(s)
    assert p["production_promotion"] is False
    assert p["maat_threshold_unchanged"] == MIN_RISK

def test_degradation_closes_and_acquisition_resets():
    s = Aperture()
    for i in range(8):
        s = event(s, i)
    wider = s.research_risk
    s = event(s, 9, retained=False, degraded=True)
    assert s.research_risk < wider
    s = event(s, 10, acquired=True)
    assert s.stagnation == 0

def test_all_arms_explored():
    s = Aperture()
    visited = []
    for i in range(len(ARMS)):
        arm = proposal(s)["arm"]
        visited.append(arm)
        s = event(s, i, arm=arm)
    assert tuple(visited) == ARMS

def test_nonfresh_no_change():
    s = Aperture()
    assert advance(s, arm="REPLAY", evidence_id="source-bound-receipt-0001",
                   fresh=False, acquired=False, retained=True, degraded=False) == s

def test_journal_rejects_duplicate_receipt():
    from tools.survive_adaptive_aperture_r1 import replay_journal
    import pytest
    e = {"evidence_id": "verified-source-0000001", "ordinal": 0,
         "arm": "REPLAY", "fresh": True, "acquired": False,
         "retained": True, "degraded": False}
    with pytest.raises(ValueError, match="REPLAY"):
        replay_journal([e, {**e, "ordinal": 1}])

def test_shadow_does_not_infer_acquisition():
    from tools.survive_adaptive_aperture_r1 import shadow_from_worker_receipts
    result = shadow_from_worker_receipts([
        {"evidence_id": "verified-source-0000002", "arm": "PARETO",
         "accepted_steps": 6, "proposed_steps": 6}])
    assert result["policy"]["research_risk"] == MIN_RISK
    assert result["mode"] == "SHADOW_UNVERIFIED_OUTCOMES"
    assert result["production_promotion"] is False

def test_adaptive_weights_are_observable_and_normalized():
    from tools.survive_adaptive_aperture_r1 import verified_policy
    journal = []
    for i in range(8):
        journal.append({"evidence_id": f"verified-experiment-{i:05d}",
                        "ordinal": i, "arm": "REPLAY", "fresh": True,
                        "acquired": False, "retained": True, "degraded": False})
    result = verified_policy(journal)
    assert abs(sum(result["weights"].values()) - 1.0) < 1e-12
    assert MIN_RISK < result["research_risk"] <= MAX_RESEARCH_RISK
    assert result["maat_threshold_unchanged"] == MIN_RISK
    assert result["production_promotion"] is False
