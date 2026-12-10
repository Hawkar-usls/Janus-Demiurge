import json
import pytest
from tools.beacon_external_receiver import seal,check
from tools import conductor_resource_economy_r36b6 as m
def test_cost_model():
    c={"compute":10,"fetch":60,"prewarm_setup":60,"cache_read":1}
    assert m.choose(m.estimate(c,1))=="compute"
    assert m.choose(m.estimate(c,10))=="prewarm"
def test_invalid_cost():
    with pytest.raises(ValueError):m.choose({"compute":-1,"fetch":0,"prewarm":0})
def test_disk_integrity(tmp_path):
    p=tmp_path/"cache.json";r=seal({"source_result_sha256":"x","result":m.baseline()[0]})
    e={"ack":r["sha256"],"event_id":"x"}
    p.write_text(json.dumps(r))
    assert m.disk_read(p,e)==m.summary(m.baseline()[0])
    r["result"]["prime_sum"]=0;p.write_text(json.dumps(r))
    with pytest.raises(ValueError):m.disk_read(p,e)
def test_three_routes(monkeypatch):
    payload=m.baseline()[0]
    a=seal({"source_result_sha256":"x","result":payload})
    e={"delivery":"VERIFIED_HISTORICAL_ACK","event_id":"x","ack":a["sha256"]}
    f=seal({"status":"VERIFIED_HISTORICAL_RESOURCE_FEEDBACK","events":[e]})
    p=seal({"status":"MATCHED_LOCAL_REUSE_OBSERVED","resource_id":"x","receiver_ack":a["sha256"],"downstream_output":m.summary(payload)})
    monkeypatch.setattr(m,"bound_fetch",lambda read,event:a)
    r=m.run(f,p);check(r)
    assert r["status"]=="MEASURED_THREE_ROUTE_ADVISORY"
    assert len(r["rows"])==3 and all(x["outputs_match"] for x in r["rows"])
    assert r["training_rows"]==r["authority_delta"]==0 and r["unique_tasks"]==1
    assert all(x["regret_wall_ns"]>=0 for x in r["rows"])
def test_unknown():
    r=m.run(seal({"status":"HOLD"}),seal({"status":"HOLD"}))
    assert r["status"].startswith("HOLD") and r["training_rows"]==0
