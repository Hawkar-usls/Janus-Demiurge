"""Contract tests only; live observations are produced by the existing workflow."""
from tools.conductor_organic_synchronization_r27 import temporal, generations, exchange, pinned_file
import base64
import hashlib
import json
import pytest


def row(i,a,b,**kw):
    return dict({"id":i,"head_branch":"main","status":"completed","run_attempt":1,
                 "run_started_at":"2026-12-11T"+a+"Z","updated_at":"2026-12-11T"+b+"Z"},**kw)


def report():
    def organ(rows):
        return {"observation":{"state":"RUN_HISTORY_OBSERVED","runs":rows}}
    return {"observed_at":"2026-12-11T08:00:00Z","manifest_sha":"a"*40,
            "organs":{"a":organ([row(1,"07:00:00","07:02:00"),row(2,"07:00:01","07:01:30")]),
                      "b":organ([row(3,"07:01:00","07:03:00")]),
                      "c":organ([row(4,"07:02:00","07:04:00")]),
                      "d":organ([row(5,"07:01:00","07:03:00",run_attempt=2)]),
                      "e":{"observation":{"state":"PRIVATE_OR_UNBOUND_HOLD"}}}}


def test_overlap_counts_organs_not_workflows_and_half_open_intervals():
    r=temporal(report())
    assert r["peak_observed_workflow_overlap"]==2
    assert r["peak_members"]==["a","b"]
    assert r["unknown_members"]==["d","e"]
    assert r["native_simultaneous_compute"] is None


def test_unknown_time_and_generation_never_promoted():
    r=report()
    r["organs"]["b"]["observation"]["runs"][0]["run_started_at"]=None
    assert "b" in temporal(r)["unknown_members"]
    assert generations(r)["matching_recent_node_receipts"]==0
    assert generations(r,{"schema":"janus.conductor.homeostasis.v2.6","manifest_sha":"b"*40,
        "nodes":{"a":{"status":"RECENT_VERIFIED_NODE_OBSERVATION"}}})["matching_recent_node_receipts"]==0


def test_receipt_blob_mismatch_and_missing_exchange():
    raw=b'{}'
    obj={"encoding":"base64","path":"x","content":base64.b64encode(raw).decode(),"sha":"0"*40}
    with pytest.raises(ValueError):
        pinned_file(lambda _:obj,"repo","x","a"*40)
    assert exchange(lambda _:None)["status"]=="HOLD_MISSING_OR_INCONSISTENT_EVIDENCE"
    assert exchange(lambda _:None)["processing_cursor"] is None
