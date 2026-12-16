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


def test_fit_pairs_are_distinct_balanced_and_deterministic():
    from collections import Counter
    fit=[{"root":f"{label}-{i}","target":label}
         for label in ("success","failure") for i in range(3)]
    pairs=r7.paired_schedule(fit)
    assert pairs==r7.paired_schedule(fit)
    assert len(pairs)==6
    assert len({frozenset(r["root"] for r in pair) for pair in pairs})==6
    assert all({r["target"] for r in pair}=={"success","failure"} for pair in pairs)
    assert Counter(r["root"] for pair in pairs for r in pair)=={r["root"]:2 for r in fit}
    with pytest.raises(Exception):
        r7.paired_schedule(fit[:-1])
