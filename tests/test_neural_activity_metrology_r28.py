"""Metrology contract fixtures; not evidence of real neural activity."""
import pytest
from janus_model.extensions.neural_activity import SCHEMA, seal
from tools.neural_activity_metrology_r28 import measure

def row(i,a,b,pid):
    r={"schema":SCHEMA,"run_id":"1","attempt":"1","source_sha":"a"*40,
       "operation":"TRAIN_STEP","state_reference_sha256":"b"*64,"ordinal":i,
       "process_id":pid,"start_utc_ns":a*10**9,"end_utc_ns":b*10**9,
       "elapsed_monotonic_ns":(b-a)*10**9,"process_cpu_ns":(b-a)*10**9,
       "clock_cross_runner_verified":False,"authority_delta":0}
    return dict(r,sha256=seal(r))

def test_union_and_gaps_not_cpu_or_cross_runner_proof():
    r=measure([row(1,2,4,10),row(2,3,5,11)],10**9,6*10**9)
    assert r["observed_operation_envelope_seconds"]==3
    assert r["observed_envelope_fraction"]==.6
    assert r["measured_process_cpu_seconds"]==4
    assert r["peak_overlapping_process_envelopes"]==2
    assert r["longest_unobserved_seconds"]==1
    assert r["exact_neural_duty_cycle"] is None
    assert r["cross_runner_neural_concurrency"] is None

def test_replay_and_tamper():
    x=row(1,2,3,10)
    for rows in ([x,x],[dict(x,process_cpu_ns=999)]):
        with pytest.raises(ValueError):
            measure(rows,10**9,6*10**9)

def test_missing_activity_is_unknown_not_idle():
    r=measure([],10**9,6*10**9)
    assert r["receipt_count"]==0
    assert r["longest_unobserved_seconds"]==5
    assert r["exact_neural_duty_cycle"] is None
    assert r["state_continuity_across_runs"]=="UNKNOWN"
