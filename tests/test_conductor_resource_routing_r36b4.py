import base64,json
from tools import conductor_resource_routing_r36b4 as m
from tools.beacon_external_receiver import seal,check

def fixture():
    r=seal(dict(schema="janus.key.r36b.result.v1",run="48614679017",claim_sha256="x",payload={"prime_count":564},paid_budget=0,provider_calls=0,production=False))
    c=seal(dict(schema="janus.key.r36b.claim.v1",run="48614679017",paid_budget=0,production=False))
    r=seal(dict(check(r),claim_sha256=c["sha256"]))
    a=seal(dict(schema="janus.graf.key.r36b2.receiver_ack.v1",source_run=r["run"],source_commit=m.OLD,source_result_sha256=r["sha256"],target_repository=m.TARGET,result=r["payload"],paid_budget=0,provider_calls=0,production=False))
    k=seal(dict(schema="janus.key.r36b3.claim.v1",run="48619327866",slot="slot",paid_budget=0,production=False))
    n=seal(dict(schema="janus.key.r36b3.result.v1",producer_run=k["run"],slot=k["slot"],claim_sha256=k["sha256"],paid_budget=0,provider_calls=0,production=False))
    specs=[];data={}
    for (repo,commit,path,_),v in zip(m.SOURCES,[r,c,a,n,k]):
        raw=json.dumps(v).encode();h=m.blob(raw)
        specs.append((repo,commit,path,h))
        data[f"repos/{repo}/contents/{path}?ref={commit}"]={"encoding":"base64","sha":h,"content":base64.b64encode(raw).decode()}
    for repo,rid in m.RUNS:
        data[f"repos/{repo}/actions/runs/{rid}"]={"id":rid,"status":"completed","conclusion":"success","run_attempt":1}
    return specs,data
def observed(monkeypatch,edit=None):
    specs,d=fixture();monkeypatch.setattr(m,"SOURCES",specs)
    if edit:edit(d)
    return m.observe({"members":{"public":{"repo":m.TARGET},"private":{"repo":"private","class":"PRIVATE_GATED"}}},{"public_repositories_observed":1},d.get)
def test_bound_receipts_not_training_labels(monkeypatch):
    x=observed(monkeypatch);check(x)
    assert x["status"]=="VERIFIED_HISTORICAL_RESOURCE_FEEDBACK"
    assert x["unique_resource_tasks"]==2 and x["delivered_tasks"]==1
    assert len(x["verified_runs"])==5 and len(x["events"])==2
    assert x["usefulness_labels"]==x["training_rows"]==x["dispatch_count"]==0
    assert x["forecast"] is None and x["production"] is False
    assert all(not a["execution_authority"] for a in x["routes"])
    assert next(a for a in x["routes"] if a["organ"]=="private")["repository"] is None
def test_missing_source(monkeypatch):
    x=observed(monkeypatch,lambda d:d.pop(next(iter(d))))
    assert x["status"].startswith("HOLD") and x["events"]==[]
def test_bad_blob(monkeypatch):
    x=observed(monkeypatch,lambda d:d[next(iter(d))].update(content="e30="))
    assert x["status"].startswith("HOLD")
def test_bad_run(monkeypatch):
    x=observed(monkeypatch,lambda d:d[f"repos/{m.ROOT}/actions/runs/48619521481"].update(conclusion="failure"))
    assert x["status"].startswith("HOLD") and x["training_rows"]==0
def test_replay_attempt(monkeypatch):
    x=observed(monkeypatch,lambda d:d[f"repos/{m.TARGET}/actions/runs/48616234649"].update(run_attempt=2))
    assert x["status"].startswith("HOLD")
