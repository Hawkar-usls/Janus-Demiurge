from __future__ import annotations

import copy
import json
import pathlib

import pytest

from tools.demiurge_conductor import (
    admitted_buttons,
    classify_phase,
    select_with_scorer,
    validate_policy,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
POLICY = json.loads((ROOT / "demiurge/JANUS_CONDUCTOR_POLICY.json").read_text(encoding="utf-8"))
STARTUP_POLICY = copy.deepcopy(POLICY)
# Legacy fixture tests isolate generic phase behavior from production blob pins.
POLICY.pop("startup_sequence", None)
POLICY.pop("workflow_blob_pins", None)
POLICY["min_steps_before_complete"] = 2
LAUNCHER = json.loads((ROOT / "demiurge/DEMIURGE_LAUNCHER_POLICY.json").read_text(encoding="utf-8"))


def active_inventory(*names: str):
    return [{"path": f".github/workflows/{name}", "name": name, "state": "active"} for name in names]


def test_policy_authority_ceiling_is_fail_closed():
    validate_policy(POLICY)
    bad = copy.deepcopy(POLICY)
    bad["authority"]["conductor_bypasses_nexus"] = True
    with pytest.raises(RuntimeError, match="AUTHORITY_FIREWALL"):
        validate_policy(bad)


def test_self_and_full_launcher_are_never_admitted_buttons(tmp_path):
    wf = tmp_path / "workflows"
    wf.mkdir()
    (wf / "janus-demiurge-conductor.yml").write_text("name: C\non:\n  workflow_dispatch:\n", encoding="utf-8")
    (wf / "janus-demiurge-full-launcher.yml").write_text("name: L\non:\n  workflow_dispatch:\n", encoding="utf-8")
    (wf / "janus-native-model.yml").write_text("name: N\non:\n  workflow_dispatch:\n", encoding="utf-8")
    rows = admitted_buttons(
        POLICY, LAUNCHER, wf,
        active_inventory("janus-demiurge-conductor.yml", "janus-demiurge-full-launcher.yml", "janus-native-model.yml"),
        "START", set(), 0,
    )
    names = {r["workflow"] for r in rows}
    assert "janus-native-model.yml" in names
    assert "janus-demiurge-conductor.yml" not in names
    assert "janus-demiurge-full-launcher.yml" not in names


def test_phase_graph_restricts_buttons(tmp_path):
    wf = tmp_path / "workflows"
    wf.mkdir()
    files = {
        "janus-research-spine.yml": "Research",
        "janus-native-model.yml": "Native",
        "janus-rex-need-discovery.yml": "Rex Needs",
        "demiurge-spiral-contract.yml": "Spiral",
        "janus-outcome-learning.yml": "Outcome",
    }
    for name, title in files.items():
        (wf / name).write_text(f"name: {title}\non:\n  workflow_dispatch:\n", encoding="utf-8")
    active = active_inventory(*files)
    start = admitted_buttons(POLICY, LAUNCHER, wf, active, "START", set(), 0)
    assert {r["phase"] for r in start} <= {"SENSE", "THINK"}
    build = admitted_buttons(POLICY, LAUNCHER, wf, active, "CHALLENGE", set(), 1)
    assert {r["phase"] for r in build} <= {"THINK", "BUILD", "VERIFY"}
    remember = admitted_buttons(POLICY, LAUNCHER, wf, active, "REMEMBER", set(), 2)
    assert len(remember) == 1 and remember[0]["kind"] == "COMPLETE"


def test_native_selector_only_selects_admitted_candidate_and_penalizes_recent_failure():
    candidates = [
        {"kind": "WORKFLOW", "workflow": "a.yml", "name": "A", "phase": "THINK", "score_text": "A"},
        {"kind": "WORKFLOW", "workflow": "b.yml", "name": "B", "phase": "BUILD", "score_text": "B"},
    ]
    scores = {"A": 1.00, "B": 1.03}
    chosen, table = select_with_scorer(
        "PROMPT", candidates, lambda _p, c: scores[c],
        current_phase="CHALLENGE",
        history=[{"workflow": "a.yml", "conclusion": "failure"}],
        policy=POLICY,
    )
    assert chosen["workflow"] == "b.yml"
    by_name = {row["workflow"]: row for row in table}
    assert by_name["a.yml"]["policy_penalty_nll"] >= POLICY["native_choice"]["failure_penalty_nll"]


def test_repeat_workflow_refused_within_cycle(tmp_path):
    wf = tmp_path / "workflows"
    wf.mkdir()
    (wf / "janus-native-model.yml").write_text("name: Native\non:\n  workflow_dispatch:\n", encoding="utf-8")
    rows = admitted_buttons(
        POLICY, LAUNCHER, wf, active_inventory("janus-native-model.yml"),
        "START", {"janus-native-model.yml"}, 0,
    )
    assert rows == []


def test_known_phase_overrides_are_stable():
    assert classify_phase("janus-research-spine.yml", POLICY) == "SENSE"
    assert classify_phase("janus-native-model.yml", POLICY) == "THINK"
    assert classify_phase("janus-rex-need-discovery.yml", POLICY) == "BUILD"
    assert classify_phase("janus-rex-nexus.yml", POLICY) == "VERIFY"
    assert classify_phase("janus-outcome-learning.yml", POLICY) == "REMEMBER"


def test_authority_law_and_budget_are_present():
    assert POLICY["max_steps_per_cycle"] <= 6
    assert POLICY["authority"]["authority_delta"] == 0
    assert POLICY["authority"]["conductor_grants_code_admission"] is False
    assert POLICY["authority"]["conductor_grants_lifecycle"] is False
    assert "NO_SELF_DISPATCH" in POLICY["firewall"]
    assert "NO_FULL_LAUNCHER_RECURSION" in POLICY["firewall"]


def test_key_observer_targeted_inventory_when_bulk_omits_it(tmp_path, monkeypatch):
    import subprocess
    from tools.demiurge_conductor import key_observer_inventory
    wf = tmp_path / "workflows"
    wf.mkdir()
    name = "key-r21-periodic-observer.yml"
    (wf / name).write_text("name: KEY\non:\n  workflow_dispatch:\n")
    bulk = active_inventory(*[f"dummy-{i}.yml" for i in range(200)])
    def fake(cmd, **kw):
        assert cmd == ["gh", "api", "repos/Hawkar-usls/Janus-Demiurge/actions/workflows/"+name]
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"path":".github/workflows/"+name,"state":"active","name":"KEY"}), "")
    monkeypatch.setattr(subprocess,"run",fake)
    rows, evidence = key_observer_inventory("Hawkar-usls/Janus-Demiurge",bulk)
    assert evidence == {"bulk_count":200,"key_in_bulk":False,"targeted_lookup":True,"state":"active"}
    assert name in {r["workflow"] for r in admitted_buttons(POLICY,LAUNCHER,wf,rows,"START",set(),0)}

def test_key_observer_never_recovers_disabled_or_wrong_path(monkeypatch):
    import subprocess
    from tools.demiurge_conductor import key_observer_inventory
    for obj in ({"path":".github/workflows/key-r21-periodic-observer.yml","state":"disabled_manually"},{"path":"unexpected","state":"active"}):
        monkeypatch.setattr(subprocess,"run",lambda cmd, **kw: subprocess.CompletedProcess(cmd,0,json.dumps(obj),""))
        rows,evidence=key_observer_inventory("Hawkar-usls/Janus-Demiurge",[])
        assert rows==[] and evidence["state"]=="NOT_ACTIVE_OR_INVALID"


def test_r2_observation_preserves_private_and_unproven_states():
    import base64
    from tools.conductor_organism_observation import collect, ROOT, MANIFEST
    sha = "a" * 40
    manifest = {"schema": "janus.organism.v1", "canonical_repository": ROOT,
                "version": "test", "members": {
                    "gateway": {"repo": ROOT, "class": "CORE"},
                    "skin": {"repo": None, "class": "PRIVATE_GATED"}}}
    calls = []
    def read(endpoint):
        calls.append(endpoint)
        if endpoint == f"repos/{ROOT}/commits/main":
            return {"sha": sha}
        if endpoint == f"repos/{ROOT}/contents/{MANIFEST}?ref={sha}":
            return {"encoding": "base64", "content": base64.encodebytes(json.dumps(manifest).encode()).decode()}
        if endpoint == f"repos/{ROOT}/actions/runs?per_page=10":
            return {"workflow_runs": [{"id": 42, "status": "completed", "conclusion": "success"}]}
        return None
    report = collect(read)
    assert report["member_count"] == 2 and report["observed_member_count"] == 1
    assert report["organs"]["skin"]["observation"]["state"] == "PRIVATE_OR_UNBOUND_HOLD"
    assert report["organs"]["gateway"]["organ_liveness"] == "UNKNOWN"
    assert report["organism_status"] == "HOLD"
    assert report["dispatch_count"] == report["authority_delta"] == 0
    assert report["resource_policy"]["free_quota_verified"] is False
    assert not any("None" in c for c in calls)


def test_r2_observation_requires_exact_manifest_head():
    from tools.conductor_organism_observation import read_manifest
    with pytest.raises(ValueError, match="CANONICAL_HEAD_UNKNOWN"):
        read_manifest(lambda _: {"sha": "main"})


def test_r2_targeted_workflow_cannot_promote_disabled_surface():
    from tools.conductor_organism_observation import observe_runs
    row = observe_runs("Hawkar-usls/Janus", lambda _: {
        "path": ".github/workflows/x.yml", "id": 1, "state": "disabled_manually"}, "x.yml")
    assert row["state"] == "WORKFLOW_NOT_ACTIVE"


def test_r2_proposed_dependencies_are_acyclic_not_dataflow_edges():
    from graphlib import TopologicalSorter
    from tools.conductor_organism_observation import DEPENDENCIES
    order = list(TopologicalSorter(DEPENDENCIES).static_order())
    assert order[0] == "activator"
    assert order.index("key") < order.index("spawnch")
    assert order.index("nexus") < order.index("conductor")


def test_r21_workflow_lifecycle_is_not_organ_liveness():
    from tools.conductor_organism_observation import lifecycle_observation
    result = lifecycle_observation({"state": "RUN_HISTORY_OBSERVED", "runs": [
        {"id": 1, "status": "in_progress", "head_sha": "a"*40},
        {"id": 2, "status": "queued"},
        {"id": 3, "status": "completed", "conclusion": "success"},
        {"id": 4, "status": "completed", "conclusion": "failure"},
    ]})
    assert [x["workflow_state"] for x in result["workflow_observations"]] == [
        "RUNNING", "STARTING", "COMPLETED_SUCCESS", "COMPLETED_NON_SUCCESS"]
    assert result["organ_state"] == "HOLD"
    assert result["connection"] == result["learning"] == result["persistence"] == "UNKNOWN"
    assert lifecycle_observation({"state": "OBSERVATION_UNKNOWN"})["workflow_state"] == "UNKNOWN"


def test_r23_enrollment_detects_missing_nodes_without_automatic_install():
    from tools.conductor_organism_observation import discover_enrollment
    names = ["Janus_Cinema", "janus-lapis", "new_repository", "fork"]
    manifest = {"members": {
        "cinema": {"repo": "Hawkar-usls/Janus_Cinema", "class": "CORE"},
        "lapis": {"repo": "Hawkar-usls/janus-lapis", "class": "CORE"}}}
    def read(endpoint):
        if endpoint.startswith("users/"):
            return [{"full_name": "Hawkar-usls/" + name, "private": False,
                     "archived": False, "fork": name == "fork"} for name in names]
        if "Janus_Cinema/" in endpoint:
            return [{"name": "nimb-cache-local-r2.yml"}]
        if "janus-lapis/" in endpoint:
            return None
        raise AssertionError(endpoint)
    result = discover_enrollment(manifest, read)
    states = {x["repository"].split("/")[-1]: x["state"] for x in result["entries"]}
    assert states == {"Janus_Cinema": "PROPOSE_NODE_PR", "janus-lapis": "UNKNOWN_WORKFLOW_INVENTORY",
                      "new_repository": "HOLD_NOT_IN_BASE_MANIFEST", "fork": "HOLD_ARCHIVE_OR_FORK"}
    assert result["inventory_complete"] and not result["automatic_install"]
    assert all(not x["install_authorized"] for x in result["entries"])


def test_r25_review_queue_bounds_and_deduplicates():
    import base64
    from tools.conductor_growth_r24 import compile_review_queue, TEMPLATE_PIN
    raw = ("schedule: '37 */6 * * *'\nuses: Hawkar-usls/Janus-Demiurge/.github/workflows/conductor-repository-node-r23.yml@" + TEMPLATE_PIN + "\n").encode()
    rows = [{"repository": "Hawkar-usls/node"+str(i),
             "proposal_id": format(i, "064x"), "target_sha": "a"*40,
             "target_path": ".github/workflows/conductor-repository-node.yml",
             "manifest_sha": "b"*40, "membership_sha256": "c"*64,
             "status": "RUBICON_PROPOSAL_PENDING_NEXUS_ADMISSION"} for i in range(6)]
    def read(endpoint):
        if "/contents/" in endpoint:
            return {"encoding":"base64","content":base64.encodebytes(raw).decode()}
        if "/node0/" in endpoint:
            return [{"head":{"ref":"research/conductor-r25-node"}}]
        if "/node1/" in endpoint:
            return None
        return []
    report = compile_review_queue(rows+rows, read)
    assert len(report["packages"]) == 3
    assert len(report["skipped"]) == 3
    assert not report["automatic_install"]
    assert all(not x["automatic_execution"] and not x["nexus_admitted"] for x in report["packages"])
    assert {x["reason"] for x in report["skipped"]} == {
        "CONDUCTOR_REVIEW_ALREADY_OPEN", "PR_INVENTORY_UNKNOWN", "CYCLE_BUDGET_DEFERRED"}


def test_r26_generation_reconciliation_rejects_stale_and_failed():
    from datetime import datetime, timezone
    from tools.conductor_homeostasis_r26 import reconcile_generation
    r={"run_id":"123","run_attempt":"1","manifest_sha":"a"*40,
       "observed_run_completed_at":"2026-12-09T12:00:00Z"}
    latest={"id":123,"run_attempt":1,"status":"completed","conclusion":"success"}
    now=datetime(2026,12,9,13,tzinfo=timezone.utc)
    assert reconcile_generation(r,"a"*40,latest,now)=="RECENT_VERIFIED_NODE_OBSERVATION"
    assert reconcile_generation(r,"a"*40,None,now)=="HOLD_LATEST_RUN_UNKNOWN"
    assert reconcile_generation(r,"a"*40,{**latest,"conclusion":"failure"},now)=="RECOVERY_PROPOSAL_REQUIRED"
    assert reconcile_generation(r,"a"*40,{**latest,"id":124},now)=="HOLD_NEW_GENERATION_UNVERIFIED"
    assert reconcile_generation(r,"b"*40,latest,now)=="HOLD_MANIFEST_GENERATION_DRIFT"
    assert reconcile_generation(r,"a"*40,latest,now.replace(hour=21))=="HOLD_STALE_WITNESS"

def test_r26_cache_headroom_does_not_grant_compute():
    from tools.conductor_homeostasis_r26 import quota_state, CAP
    assert quota_state(None)["headroom_bytes"] is None
    assert quota_state({"active_caches_size_in_bytes":True})["status"]=="UNKNOWN"
    assert quota_state({"active_caches_size_in_bytes":CAP+1})["headroom_bytes"]==0
    assert quota_state({"active_caches_size_in_bytes":123})["headroom_bytes"]==CAP-123

def test_live_startup_policy_pins_and_order():
    validate_policy(STARTUP_POLICY)
    names = STARTUP_POLICY["startup_sequence"]
    assert names == ["janus-research-spine.yml", "janus-native-model.yml", "janus-rex-lifecycle.yml", "janus-outcome-learning.yml"]
    phases = ["START", "SENSE", "THINK", "VERIFY"]
    for step, (name, phase) in enumerate(zip(names, phases)):
        rows = admitted_buttons(STARTUP_POLICY, LAUNCHER, ROOT / ".github/workflows",
                                active_inventory(*names), phase, set(names[:step]), step)
        assert name in {r["workflow"] for r in rows}
        assert all(r["workflow"] in names for r in rows)
    rows = admitted_buttons(STARTUP_POLICY, LAUNCHER, ROOT / ".github/workflows",
                            active_inventory(*names), "REMEMBER", set(names), len(names))
    assert len(rows) == 1 and rows[0]["kind"] == "COMPLETE"

def test_startup_blob_change_blocks_dispatch(tmp_path):
    name = STARTUP_POLICY["startup_sequence"][0]
    (tmp_path / name).write_text("name: altered\non:\n  workflow_dispatch:\n")
    assert admitted_buttons(STARTUP_POLICY, LAUNCHER, tmp_path,
                            active_inventory(name), "START", set(), 0) == []


def test_exact_dispatch_receipt_rejects_ambiguous_or_foreign_runs():
    from tools.demiurge_conductor import exact_dispatch_id
    repo="Hawkar-usls/Janus-Demiurge"
    url="https://github.com/"+repo+"/actions/runs/12345"
    assert exact_dispatch_id(repo,url+"\n")==12345
    assert exact_dispatch_id(repo,url+"\n"+url) is None
    assert exact_dispatch_id(repo,url.replace(repo,"other/repo")) is None
    assert exact_dispatch_id(repo,"") is None


def test_causal_handoff_refuses_unrelated_sense_without_api(monkeypatch):
    from tools import demiurge_conductor as c
    def no_network(*args,**kwargs):
        raise AssertionError("network should not be reached")
    monkeypatch.setattr(c.subprocess,"check_output",no_network)
    result=c.follow_research_handoff("Hawkar-usls/Janus-Demiurge","a"*40,
        {"run_id":123,"conclusion":"success","child_head_sha":"b"*40},STARTUP_POLICY)
    assert result["status"]=="CAUSAL_HANDOFF_HOLD"
    assert result["terminal"] is False
    assert result["reason"]=="SENSE_NOT_EXACT_DISPATCH"


def test_main_state_writers_share_non_canceling_queue():
    names=("janus-research-spine.yml","janus-native-model.yml",
           "janus-keymaster-attribution.yml","janus-keymaster-attribution-r2.yml",
           "janus-keymaster-mechanism-composition.yml","janus-outcome-learning.yml")
    for name in names:
        content=(ROOT/".github/workflows"/name).read_text()
        assert "janus-main-state-writers-r1" in content
        assert "  queue: max" in content
        assert "  cancel-in-progress: false" in content
    conductor=(ROOT/".github/workflows/janus-demiurge-conductor.yml").read_text()
    assert "group: janus-main-state-writers-r1" not in conductor
    sense=(ROOT/".github/workflows/janus-research-spine.yml").read_text()
    assert "  schedule:" not in sense
    assert "Fresh-main persistence guard" in sense
    assert "sense_computation_base_sha" in sense
    assert "git switch -C main origin/main" in sense


def test_phase_source_refresh_rejects_changed_child_pin(monkeypatch):
    from tools import demiurge_conductor as c
    src="a"*40
    fresh="b"*40
    workflow="janus-native-model.yml"
    def fake(cmd,**kwargs):
        if cmd[1:]==["rev-parse","origin/main"]: return fresh
        if cmd[1]=="rev-parse":
            return "changed" if ".github/workflows/" in cmd[2] else "same"
        return ""
    monkeypatch.setattr(c.subprocess,"check_output",fake)
    with pytest.raises(ValueError,match="CHILD_WORKFLOW_PIN_CHANGED"):
        c.fresh_dispatch_source(src,workflow,STARTUP_POLICY)


def test_phase_source_refresh_rejects_changed_policy(monkeypatch):
    from tools import demiurge_conductor as c
    src="a"*40
    fresh="b"*40
    def fake(cmd,**kwargs):
        if cmd[1:]==["rev-parse","origin/main"]: return fresh
        if cmd[1]=="rev-parse": return "changed" if cmd[2].startswith(fresh+":") else "old"
        return ""
    monkeypatch.setattr(c.subprocess,"check_output",fake)
    with pytest.raises(ValueError,match="CYCLE_POLICY_OR_CODE_CHANGED"):
        c.fresh_dispatch_source(src,"janus-native-model.yml",STARTUP_POLICY)


@pytest.mark.parametrize("variant,verified", [
    ("exact", True), ("lagged", True), ("foreign", False),
    ("replay", False), ("stale_brain", False), ("wrong_context", False),
    ("event_pin", False), ("brain_pin", False), ("unrelated", False),
    ("final_attempt", False), ("no_persist", False), ("wrong_poll", False),
])
def test_sync_exact_handoff_with_lagged_event(monkeypatch, variant, verified):
    """Regression fixture based on the real 2026-12-10 handoff failure."""
    import subprocess
    from tools import demiurge_conductor as c
    repo = "Hawkar-usls/Janus-Demiurge"
    source, persisted, brain, unrelated = ("a"*40, "b"*40, "c"*40, "d"*40)
    context = "e"*64
    event = persisted if variant == "exact" else (unrelated if variant == "unrelated" else source)
    sid, tid = 123, 124
    sw, tw = "janus-research-spine.yml", "janus-native-model.yml"
    pins = STARTUP_POLICY["workflow_blob_pins"]
    sense = {"run_id": sid, "conclusion": "success", "child_head_sha": source,
             "dispatch_source_sha": source, "dispatch_returncode": 0,
             "dispatch_stdout": f"https://github.com/{repo}/actions/runs/{sid}"}
    common = {"head_branch": "main", "event": "workflow_dispatch",
              "head_repository": {"full_name": repo}, "run_attempt": 1,
              "status": "completed", "conclusion": "success"}
    sr = dict(common, id=sid, head_sha=source, path=".github/workflows/"+sw)
    tr = dict(common, id=tid, head_sha=event, path=".github/workflows/"+tw)
    if variant == "foreign":
        tr["head_repository"] = {"full_name": "other/repo"}
    if variant == "replay":
        tr["run_attempt"] = 2
    handoff = {"schema": "janus.research_spine.native_handoff.v1",
               "repository": repo, "sense_run_id": sid, "sense_attempt": 1,
               "sense_source_sha": source, "sense_computation_base_sha": source,
               "persisted_sha": persisted, "context_sha256": context,
               "think_run_id": tid, "authority_delta": 0}
    calls = {"think": 0}
    order = {source: 0, persisted: 1, brain: 2, "origin/main": 3}

    def fake_output(cmd, **kwargs):
        if cmd[0] == "gh":
            endpoint = cmd[2]
            if endpoint.endswith("/artifacts?per_page=100"):
                name = f"research-native-handoff-{sid}-1" if f"/{sid}/" in endpoint else f"janus-native-model-{tid}"
                return json.dumps({"total_count": 1, "artifacts": [
                    {"name": name, "expired": False, "size_in_bytes": 500}]})
            if endpoint.endswith("/"+str(sid)):
                return json.dumps(sr)
            if endpoint.endswith("/"+str(tid)):
                calls["think"] += 1
                obj = dict(tr)
                if calls["think"] > 1 and variant == "final_attempt":
                    obj["run_attempt"] = 2
                return json.dumps(obj)
            raise AssertionError(endpoint)
        if cmd[1] == "fetch":
            return ""
        if cmd[1:3] == ["merge-base", "--is-ancestor"]:
            a, b = cmd[3:]
            if a not in order or b not in order or order[a] > order[b]:
                raise subprocess.CalledProcessError(1, cmd)
            return ""
        if cmd[1] == "rev-parse":
            sha, path = cmd[2].split(":", 1)
            name = path.rsplit("/", 1)[-1]
            if name == tw and ((variant == "event_pin" and sha == event)
                               or (variant == "brain_pin" and sha == brain)):
                return "f"*40
            return pins[name]
        if cmd[1] == "show":
            sha = cmd[2].split(":", 1)[0]
            return json.dumps({"context_sha256": "f"*64 if variant == "wrong_context" and sha == brain else context})
        raise AssertionError(cmd)

    def fake_download(cmd, **kwargs):
        dest = pathlib.Path(cmd[cmd.index("--dir")+1])
        dest.mkdir(parents=True, exist_ok=True)
        if dest.name == "sense":
            (dest/"NATIVE_HANDOFF.json").write_text(json.dumps(handoff))
        else:
            (dest/"brain-base.json").write_text(json.dumps({
                "head_sha": source if variant == "stale_brain" else brain}))
            (dest/"persist-guard.json").write_text(json.dumps({
                "status": "FRESH_BRAIN_BASE", "downstream_persisted": variant != "no_persist"}))
            (dest/"native-inference.txt").write_text("native inference fixture")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(c.subprocess, "check_output", fake_output)
    monkeypatch.setattr(c.subprocess, "run", fake_download)
    monkeypatch.setattr(c, "wait_run", lambda *a: {
        "terminal": True, "conclusion": "success",
        "headSha": unrelated if variant == "wrong_poll" else event,
        "url": f"https://github.com/{repo}/actions/runs/{tid}"})
    result = c.follow_research_handoff(repo, source, sense, STARTUP_POLICY)
    assert result["terminal"] is verified, result
    if verified:
        assert result["status"] == "CAUSAL_HANDOFF_VERIFIED"
        assert result["think_event_sha"] == event
        assert result["persisted_context_sha"] == persisted
        assert result["brain_base_sha"] == brain
        assert result["authority_delta"] == 0
    else:
        assert result["status"] == "CAUSAL_HANDOFF_HOLD"
        assert result["conclusion"] == "unknown"


def test_key_metabolic_feedback_exact_context(monkeypatch):
    from tools import demiurge_conductor as c
    import subprocess
    from pathlib import Path
    raw = Path(c.METABOLIC_FEEDBACK_PATH).read_bytes()
    p = json.loads(Path("demiurge/JANUS_CONDUCTOR_POLICY.json").read_bytes())
    c.validate_policy(p)
    assert p["state_inputs"].count(c.METABOLIC_FEEDBACK_PATH) == 1
    assert p["resource_policy"]["external_model_calls"] is False
    assert len(p["startup_sequence"]) == 4
    monkeypatch.setattr(c.subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, stdout=raw))
    sig = c.bounded_signal(c.METABOLIC_FEEDBACK_PATH)
    assert sig["state"] == "HISTORICAL_VERIFIED_OBSERVATION"
    assert sig["summary"]["training_eligible_count"] == 0
    assert sig["summary"]["copilot_balance"] is None
    assert sig["summary"]["candidate"] == "REJECTED_RESEARCH_ONLY"
    candidates = [{"phase":"THINK","workflow":"janus-native-model.yml","score_text":"THINK"}]
    prompt = c.decision_prompt(source_sha="a"*40, current_phase="SENSE", step_count=1,
                               history=[], signals=[sig], candidates=candidates)
    payload = json.loads(prompt.split("|", 1)[1].rsplit("|", 1)[0])
    assert payload["signals"] == [sig]
    assert payload["choices"] == [{"phase":"THINK","button":"janus-native-model.yml"}]
    chosen, scores = c.select_with_scorer(prompt, candidates, lambda p, x: .25,
                                          current_phase="SENSE", history=[], policy=p)
    assert chosen["workflow"] == candidates[0]["workflow"]


@pytest.mark.parametrize("mutation", ["tamper", "reseal", "wrong_run", "bad_json", "oversize"])
def test_key_metabolic_feedback_rejects_untrusted(mutation):
    from tools import demiurge_conductor as c
    from tools.beacon_external_receiver import seal
    from pathlib import Path
    raw = Path(c.METABOLIC_FEEDBACK_PATH).read_bytes()
    r = json.loads(raw)
    if mutation == "bad_json":
        raw = b"{"
    elif mutation == "oversize":
        raw = b" " * 200001
    else:
        if mutation == "wrong_run":
            r["run_id"] = "1"
        else:
            r["rowan_copilot_balance"] = 1500
        if mutation != "tamper":
            r = seal({k:v for k,v in r.items() if k!="sha256"})
        raw = json.dumps(r).encode()
    signal = c.metabolic_feedback_signal(raw)
    assert signal["state"] == "HOLD_UNVERIFIED_METABOLIC_FEEDBACK"
    assert "summary" not in signal


def _native_feedback_fixture():
    """Two real durable native receipts; use a bounded historical prefix."""
    import copy
    from pathlib import Path
    from tools import demiurge_conductor as c
    state = json.loads(Path(c.NATIVE_FEEDBACK_PATH).read_bytes())
    ids = ("48527974410", "48529343293")
    rows = {r["run_id"]: r for r in state["history"]}
    if not all(rid in rows for rid in ids):
        # These exact immutable receipts survive the rolling 64-entry window.
        rows = {}
        for rid in ids:
            path = f"janus_model/receipts/training-{rid}.json"
            d = json.loads(Path(path).read_bytes())
            rows[rid] = {k:d[k] for k in ("status","source_digest","source_commit","promotion_reason",*c.NATIVE_FEEDBACK_METRICS)}
            rows[rid].update(run_id=rid,checkpoint_sha256=d["parent_checkpoint_sha256"])
    state["history"] = [copy.deepcopy(rows[rid]) for rid in ids]
    last = state["history"][-1]
    state["last_training_receipt"] = "janus_model/receipts/training-"+ids[-1]+".json"
    state["last_training_status"] = last["status"]
    state["last_source_commit"] = last["source_commit"]
    state["last_source_digest"] = last["source_digest"]
    state["checkpoint_sha256"] = last["checkpoint_sha256"]
    state["attempt_count"],state["promotion_count"],state["rejection_count"] = 2370,62,2308
    files = {f"janus_model/receipts/training-{rid}.json":Path(f"janus_model/receipts/training-{rid}.json").read_bytes() for rid in ids}
    return state,files


def test_dynamic_native_feedback_real_receipt_transition():
    from tools import demiurge_conductor as c
    import copy
    state,files = _native_feedback_fixture()
    earlier = copy.deepcopy(state)
    earlier["history"].pop()
    last = earlier["history"][-1]
    earlier.update(last_training_receipt="janus_model/receipts/training-"+last["run_id"]+".json",
                   last_training_status=last["status"],last_source_commit=last["source_commit"],
                   last_source_digest=last["source_digest"],checkpoint_sha256=last["checkpoint_sha256"],
                   attempt_count=2369,rejection_count=2307)
    def signal(s,snapshot):
        return c.native_training_feedback(snapshot,lambda p:json.dumps(s).encode() if p==c.NATIVE_FEEDBACK_PATH else files[p])
    a,b=signal(earlier,"a"*40),signal(state,"b"*40)
    assert a["summary"]["latest"]["run_id"]=="48527974410"
    assert b["summary"]["latest"]["run_id"]=="48529343293"
    assert b["summary"]["rejection_count"]==2 and b["summary"]["training_eligible_count"]==0
    assert b["summary"]["latest"]["adaptive_delta"]>0
    assert b["summary"]["latest"]["anchor_delta"]>0
    assert b["feedback_id"]!=a["feedback_id"]
    # Same immutable observation, even from a later unrelated main commit,
    # never manufactures a new evidence identity.
    assert b["feedback_id"]==signal(state,"c"*40)["feedback_id"]
    def prompt(sig):
        return c.decision_prompt(source_sha="a"*40,current_phase="THINK",step_count=2,history=[],signals=[sig],candidates=[{"phase":"VERIFY","workflow":"janus-rex-lifecycle.yml"}])
    assert prompt(a)!=prompt(b)
    assert "|LEARN=REJECT" in prompt(b).encode()[-128:].decode()
    assert "RUN=29343293" in prompt(b).encode()[-128:].decode()
    assert prompt(b).endswith("|NEXT=")


@pytest.mark.parametrize("mode", ["duplicate", "missing", "metric", "forged_gate", "wrong_source", "wrong_latest", "malformed", "oversize"])
def test_native_feedback_rejects_or_marks_unknown(mode):
    from tools import demiurge_conductor as c
    state,files=_native_feedback_fixture()
    latest=state["last_training_receipt"]
    r=json.loads(files[latest])
    if mode=="duplicate":
        state["history"].append(state["history"][-1].copy())
    elif mode=="wrong_latest":
        state["last_source_digest"]="f"*64
    elif mode=="missing":
        del files[latest]
    elif mode=="malformed":
        files[latest]=b"{"
    elif mode=="oversize":
        files[latest]=b" "*250001
    else:
        if mode=="metric": r["candidate_eval_loss"]+=1
        if mode=="forged_gate": r["promotion_gate"]["promote"]=True
        if mode=="wrong_source": r["source_commit"]="f"*40
        files[latest]=json.dumps(r).encode()
    signal=c.native_training_feedback("a"*40,lambda p:json.dumps(state).encode() if p==c.NATIVE_FEEDBACK_PATH else files[p])
    assert signal["authority_delta"]==0
    assert signal["state"] in ("UNKNOWN_NATIVE_FEEDBACK","NATIVE_FEEDBACK_PARTIAL")
    assert signal.get("summary",{}).get("latest") is None
    assert c.feedback_suffix([signal])=="|LEARN=UNKNOWN"


def test_dynamic_feedback_no_stale_fetch(monkeypatch):
    from tools import demiurge_conductor as c
    import subprocess
    monkeypatch.setattr(c.subprocess,"run",lambda *a,**k:subprocess.CompletedProcess(a,1))
    monkeypatch.setattr(c,"native_feedback_at",lambda *a:pytest.fail("must not use stale ref"))
    r=c.refresh_signals({"state_inputs":[c.NATIVE_FEEDBACK_PATH]})
    assert r[0]["state"]=="UNKNOWN_NATIVE_FEEDBACK"
    assert c.feedback_suffix(r)=="|LEARN=UNKNOWN"


def test_dynamic_feedback_reads_real_git_snapshot():
    import subprocess
    from tools import demiurge_conductor as c
    head = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    sig = c.native_feedback_at(head)
    assert sig["state"] in ("NATIVE_FEEDBACK_OBSERVED","NATIVE_FEEDBACK_PARTIAL")
    assert sig["summary"]["latest"] is not None
    assert sig["summary"]["record_count"] + sig["summary"]["unresolved_count"] == sig["summary"]["window_count"]
    assert sig["summary"]["training_eligible_count"] == 0
    assert sig["authority_delta"] == 0
