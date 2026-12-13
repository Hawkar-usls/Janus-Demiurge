"""Regression controls for historical custody; not real historical evidence."""
import base64
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
from restored import monkey_patcher_r2_reviewed as reviewed

# Exercise the actual legacy facade in the lightweight probation environment.
# Importing the Genesis package root initializes the unrelated numerical runtime.
facade = Path(__file__).resolve().parents[1] / "janus_genesis" / "monkey_patcher.py"
spec = importlib.util.spec_from_file_location("janus_genesis.monkey_patcher", facade)
legacy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)

def test_original_abi_history_is_loaded_but_not_ranked(tmp_path, monkeypatch):
    path=tmp_path/"patch_history.json"
    raw=b'{"cache_results_old":{"attempts":10,"successes":10,"total_improvement":3}}\n'
    path.write_bytes(raw)
    monkeypatch.setattr(legacy,"PATCH_HISTORY_FILE",str(path))
    m=legacy.MonkeyPatcher(None,None,None)
    assert isinstance(m,reviewed.MonkeyPatcher)
    assert m.legacy_history_status=="QUARANTINED_NOT_ADMITTED"
    state=m.save_state()
    h=hashlib.sha256(raw).hexdigest()
    assert base64.b64decode(state["legacy_custody"]["records"][h]["raw_b64"])==raw
    assert m.patch_history=={} and dict(m.patch_scores)=={}
    assert all(p.apply(None) is False and p.revert(None) is False for p in m.available_patches)
    assert m.patch_module(None) is False
    assert path.read_bytes()==raw

def test_roundtrip_and_unattested_state_quarantine(tmp_path,monkeypatch):
    monkeypatch.setattr(legacy,"PATCH_HISTORY_FILE",str(tmp_path/"absent.json"))
    m=legacy.MonkeyPatcher(None)
    m.load_state({"patch_history":{"r23_candidate_trials":{"injected":[{}]}},
                  "patch_scores":{"injected":1}})
    assert m.patch_history=={} and not m.patch_scores
    state=m.save_state()
    n=legacy.MonkeyPatcher(None)
    n.load_state(state)
    assert n.save_state()==state
    assert n.select_candidate(lambda: pytest.fail("UNVERIFIED_HISTORY_USED"))["status"]=="HOLD"

def test_tampered_evidence_fails_atomically(tmp_path,monkeypatch):
    monkeypatch.setattr(legacy,"PATCH_HISTORY_FILE",str(tmp_path/"absent.json"))
    m=legacy.MonkeyPatcher(None)
    m.load_state({"patch_history":{"old":1}})
    state=m.save_state()
    key=next(iter(state["legacy_custody"]["records"]))
    state["legacy_custody"]["records"][key]["raw_b64"]="e30="
    before=m.save_state()
    with pytest.raises(ValueError):
        m.load_state(state)
    assert m.save_state()==before

@pytest.mark.parametrize("raw",[b'{"duplicate":1,"duplicate":2}',b'{"x":NaN}',b'not-json'])
def test_corrupt_history_is_never_overwritten(tmp_path,monkeypatch,raw):
    path=tmp_path/"patch_history.json"
    path.write_bytes(raw)
    monkeypatch.setattr(legacy,"PATCH_HISTORY_FILE",str(path))
    m=legacy.MonkeyPatcher(None)
    assert m.legacy_history_status=="HOLD_INVALID_OR_UNREADABLE"
    assert not m.legacy_evidence and path.read_bytes()==raw
