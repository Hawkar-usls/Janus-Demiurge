from tools import conductor_resource_homeostasis_r36b8 as m
from tools.beacon_external_receiver import seal,check
def test_capacity():
    assert m.cache_gate(lambda _:{"active_caches_size_in_bytes":11820544577},m.ROOT)["state"]=="HOLD_CAPACITY"
    x=m.cache_gate(lambda _:None,m.ROOT)
    assert x["state"]=="UNKNOWN" and x["used_bytes"] is None
    assert not m.cache_gate(lambda _:{"active_caches_size_in_bytes":1},m.ROOT)["write_authorized"]
def test_lane_history():
    rows=[{"name":"nimb","status":"completed","conclusion":"skipped"},{"name":"nimb","status":"completed","conclusion":"failure","id":1},{"name":"nimb","status":"completed","conclusion":"success","id":2},{"name":"beetle","status":"completed","conclusion":"success","id":3}]
    r=m.newest_by_workflow(rows)
    assert r["nimb"]["id"]==1 and r["beetle"]["id"]==3
def test_inventory_union(monkeypatch):
    monkeypatch.setattr(m,"get_json",lambda *a:({},None))
    i=seal({"status":"LIVE_CANONICAL_AND_PINNED_HISTORICAL_RECONCILED","manifest_commit":"x","historical":[{"id":"old"}],"canonical":[{"id":"member:test","repository":m.ROOT,"role":"TEST","workflow_observation":"RUN_HISTORY_OBSERVED","runs":[]}]})
    c=seal({"status":"HOLD"})
    r=m.observe(i,c,lambda _:None,{"historical_ids":["new"]});check(r)
    assert r["historical_union"]==["new","old"] and r["missing_from_current_catalog"]==["old"]
    assert r["training_rows"]==r["dispatch_count"]==0 and not r["organs"][0]["execution_authority"]
def test_unknown():
    r=m.observe(seal({"status":"HOLD"}),seal({"status":"HOLD"}))
    assert r["status"]=="HOLD" and r["authority_delta"]==0
