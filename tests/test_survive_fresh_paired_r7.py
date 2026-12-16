import pytest
from tools import survive_fresh_paired_r7 as r7
from tools import conductor_closed_learning as lane

def test_pair_requires_sealed_arms():
    plan={"arms":["FIXED","ADAPTIVE"],"authority":False,
          "production_promotion":False}
    base={"plan":lane.digest(plan),"parent":"same-inherited-state",
          "held_ids":["source-1","source-2"],"sealed_before_held":True,
          "held_nll":1.0,"authority":False,"independent_exam":False}
    result=r7.paired_admission(plan,base,{**base,"held_nll":0.9})
    assert result["adaptive_gain"]==pytest.approx(0.1)
    assert result["production_promotion"] is False
    with pytest.raises(Exception):
        r7.paired_admission(plan,base,{**base,"sealed_before_held":False})
    with pytest.raises(Exception):
        r7.paired_admission(plan,base,{**base,"parent":"different"})

def test_only_two_matched_arms():
    assert r7.ARMS == ("FIXED","ADAPTIVE")
