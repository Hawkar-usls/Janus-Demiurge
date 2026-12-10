from tools.beacon_external_receiver import seal,check
from tools import conductor_resource_learning_r36b5 as m

def test_baseline_exact():
    r,ops=m.baseline()
    assert r["prime_count"]==564 and r["prime_sum"]==1070091
    assert r["prime_sha256"]=="fba66ed602bca4268dfa0ea2baf3856c76fe746280604c9527b3cbcf97c00872"
    assert ops>0

def fixture(monkeypatch,mutate=False):
    p,_=m.baseline()
    r=seal({"payload":p})
    a=seal({"source_result_sha256":r["sha256"],"result":dict(p)})
    if mutate:a=seal({"source_result_sha256":r["sha256"],"result":dict(p,prime_sum=0)})
    monkeypatch.setattr(m,"source",lambda read,spec:r if spec==m.SOURCES[0] else a)
    return seal({"status":"VERIFIED_HISTORICAL_RESOURCE_FEEDBACK","events":[{"delivery":"VERIFIED_HISTORICAL_ACK","receiver":m.SOURCES[2][0],"event_id":r["sha256"],"ack":a["sha256"]}]})
def test_pair_replay_stable_identity(monkeypatch):
    f=fixture(monkeypatch);a=m.evaluate(f);b=m.evaluate(f)
    check(a);assert a["status"]=="MATCHED_LOCAL_REUSE_OBSERVED"
    assert a["observation_id"]==b["observation_id"]
    assert a["paired_observations"]==1 and a["training_rows"]==0
    assert a["cold_divisibility_checks"]>a["warm_divisibility_checks"]==0
    assert not a["net_end_to_end_gain_proven"]
def test_tamper_hold(monkeypatch):
    a=m.evaluate(fixture(monkeypatch,True))
    assert a["status"].startswith("HOLD") and a["training_rows"]==0
def test_unknown_not_label():
    a=m.evaluate(seal({"status":"HOLD","events":[]}))
    assert a["paired_observations"]==0 and a["training_rows"]==0
