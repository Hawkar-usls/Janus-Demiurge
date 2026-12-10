import base64,json,hashlib
from tools import conductor_resource_adaptive_r36b7 as m
from tools.beacon_external_receiver import check,seal
from tools.conductor_resource_learning_r36b5 import baseline,summary
def test_sieve_parity():
    assert m.sieve_summary()==summary(baseline()[0])
def test_unknown_inventory():
    r=m.inventory({},lambda _:None);check(r)
    assert r["status"].startswith("HOLD") and r["authority_delta"]==0
def test_reconcile(monkeypatch):
    man={"members":{"test":{"repo":"Hawkar-usls/test","role":"TEST","class":"CORE"},"private":{"class":"PRIVATE_GATED"}}}
    p={"historical_ids":["module:TEST","repo:hawkar-usls/test"]}
    def data(read,repo,path,ref,expected=None):return (man,"h") if repo=="Hawkar-usls/Janus" else (p,"p")
    monkeypatch.setattr(m,"get_json",data)
    obs={"manifest_sha":"abc","manifest_sha256":"h","organs":{"test":{"observation":{"state":"RUN_HISTORY_OBSERVED"}},"private":{"observation":{"state":"PRIVATE_OR_UNBOUND_HOLD"}}},"enrollment":{"entries":[{"repository":"Hawkar-usls/test","organ_key":"test"},{"repository":"Hawkar-usls/new","organ_key":None}],"public_repositories_observed":2,"inventory_complete":True}}
    r=m.inventory(obs);check(r)
    assert r["canonical_count"]==2 and r["observed_canonical"]==1 and r["historical_count"]==2
    assert r["new_public_candidates"]==["Hawkar-usls/new"]
    assert all(x["execution_authority"] is False for x in r["canonical"]+r["historical"])
    assert not r["coverage_complete"]
def test_crossover_hold():
    r=m.crossover({},seal({"status":"HOLD"}));check(r)
    assert r["training_rows"]==0 and r["status"].startswith("HOLD")
