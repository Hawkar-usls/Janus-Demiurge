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
