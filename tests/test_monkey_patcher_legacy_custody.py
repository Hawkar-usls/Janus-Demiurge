"""Regression controls for historical custody; not real historical evidence."""
import base64
import hashlib
import json
import pytest
from janus_genesis import monkey_patcher as legacy
from restored import monkey_patcher_r2_reviewed as reviewed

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


def test_isolated_legacy_import_preserves_public_genesis_abi():
    import subprocess
    import sys
    result = subprocess.run(
        [sys.executable, "-c",
         "import sys, janus_genesis as g; "
         "from janus_genesis import monkey_patcher; "
         "assert 'janus_genesis.world' not in sys.modules; "
         "assert 'JanusWorld' in g.__all__ and 'JanusWorld' in dir(g); "
         "from janus_genesis import EventBus; "
         "from janus_genesis.event_bus import EventBus as Original; "
         "assert EventBus is Original"],
        capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
