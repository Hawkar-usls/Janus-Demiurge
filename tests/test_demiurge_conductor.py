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
    assert report["environmental_immunity_r1"]["counts"]["UNKNOWN"] == 2
    assert report["environmental_immunity_r1"]["repair_authorized"] is False
    assert not any("None" in c for c in calls)


def test_r2_observation_requires_exact_manifest_head():
    from tools.conductor_organism_observation import read_manifest
    with pytest.raises(ValueError, match="CANONICAL_HEAD_UNKNOWN"):
        read_manifest(lambda _: {"sha": "main"})


def test_member_link_is_pinned_and_does_not_claim_runtime_connection():
    import base64
    import hashlib
    from tools.conductor_organism_observation import observe_member_link, ROOT, MANIFEST
    repo, commit = "Hawkar-usls/Janus", "a" * 40
    link = {"schema": "janus.organism.member_link.v1",
            "organism_id": "JANUS_FEDERATED_ORGANISM",
            "canonical_manifest": f"{ROOT}:{MANIFEST}",
            "member_repository": repo, "organ_key": "gateway"}
    raw = json.dumps(link).encode()
    blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    calls = []
    def read(endpoint):
        calls.append(endpoint)
        if endpoint == f"repos/{repo}":
            return {"private": False, "default_branch": "main"}
        if endpoint == f"repos/{repo}/commits/main":
            return {"sha": commit}
        if endpoint == f"repos/{repo}/contents/.janus/JANUS_ORGANISM_LINK.json?ref={commit}":
            return {"encoding": "base64", "content": base64.b64encode(raw).decode(), "sha": blob}
        raise AssertionError(endpoint)
    result = observe_member_link(repo, "gateway", read)
    assert result == {"state": "DECLARATION_MATCH", "runtime_connection": "UNKNOWN",
                      "commit": commit, "blob_sha": blob}
    assert observe_member_link(repo, "wrong", read)["state"] == "DECLARATION_MISMATCH"
    assert calls[-1].endswith(f"?ref={commit}")


def test_member_link_rejects_tampering_and_keeps_inaccessible_unknown():
    import base64
    from tools.conductor_organism_observation import observe_member_link
    repo, commit = "Hawkar-usls/Janus", "a" * 40
    def read(endpoint):
        if endpoint == f"repos/{repo}":
            return {"private": False, "default_branch": "main"}
        if endpoint == f"repos/{repo}/commits/main":
            return {"sha": commit}
        return {"encoding": "base64", "content": base64.b64encode(b"{}").decode(), "sha": "b" * 40}
    assert observe_member_link(repo, "gateway", read)["state"] == "INVALID_LINK"
    assert observe_member_link(repo, "gateway", lambda _: None)["state"] == "UNKNOWN"
    calls = []
    def private(endpoint):
        calls.append(endpoint)
        return {"private": True}
    assert observe_member_link(repo, "gateway", private)["state"] == "UNKNOWN"
    assert calls == [f"repos/{repo}"]


def test_member_link_supports_sha256_repositories():
    import base64
    import hashlib
    from tools.conductor_organism_observation import observe_member_link, ROOT, MANIFEST
    repo, commit = "Hawkar-usls/Janus_Cinema", "a" * 64
    raw = json.dumps({"schema": "janus.organism.member_link.v1",
                      "organism_id": "JANUS_FEDERATED_ORGANISM",
                      "canonical_manifest": f"{ROOT}:{MANIFEST}",
                      "member_repository": repo, "organ_key": "cinema"}).encode()
    blob = hashlib.sha256(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    def read(endpoint):
        if endpoint == f"repos/{repo}":
            return {"private": False, "default_branch": "main"}
        if endpoint == f"repos/{repo}/commits/main":
            return {"sha": commit}
        return {"encoding": "base64", "content": base64.b64encode(raw).decode(), "sha": blob}
    assert observe_member_link(repo, "cinema", read)["state"] == "DECLARATION_MATCH"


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


def test_blueprint_cycle_readiness_is_not_admission():
    from tools.demiurge_conductor import blueprint_cycle_ready, RECEIPT_SCHEMA
    good = {"schema": RECEIPT_SCHEMA, "authority_delta": 0, "final_phase": "COMPLETE",
            "terminal_reason": "JANUS_SELECTED_COMPLETE", "dispatch_count": 4,
            "child_runs": [{"terminal": True, "conclusion": "success"} for _ in range(4)]}
    assert blueprint_cycle_ready(good)
    for key, value in (("authority_delta", False), ("final_phase", "REMEMBER"),
                       ("dispatch_count", 3), ("terminal_reason", "STEP_BUDGET_EXHAUSTED")):
        assert not blueprint_cycle_ready(dict(good, **{key: value}))
    bad = copy.deepcopy(good)
    bad["child_runs"][0]["conclusion"] = "failure"
    assert not blueprint_cycle_ready(bad)

def test_blueprint_missing_transport_is_observation_hold(monkeypatch):
    import subprocess
    from tools.demiurge_conductor import blueprint_cycle_review
    def fail(*args, **kwargs):
        raise subprocess.TimeoutExpired("gh", 15)
    monkeypatch.setattr(subprocess, "run", fail)
    r = blueprint_cycle_review({"cycle_id": "test", "source_sha": "a"*40})
    assert r["status"] == "HOLD" and r["invoked"] is False
    assert r["authority_delta"] == r["provider_calls"] == 0
    assert r["training_admission"] is r["production_admission"] is False


def test_blueprint_source_tamper_does_not_execute(monkeypatch):
    import subprocess, json, base64
    from tools import demiurge_conductor as c
    calls=[]
    def mock_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({
            "sha": c.BLUEPRINT_SOURCE_BLOB, "path": c.BLUEPRINT_SOURCE_PATH,
            "encoding": "base64", "content": base64.b64encode(b"tampered").decode()
        }).encode())
    monkeypatch.setattr(subprocess, "run", mock_run)
    result=c.blueprint_cycle_review({"cycle_id":"test","source_sha":"a"*40})
    assert len(calls)==1
    assert result["status"]=="HOLD" and result["invoked"] is False

def test_blueprint_pure_child_receipt_matches_cycle(monkeypatch):
    import subprocess, json, hashlib, base64
    from tools import demiurge_conductor as c
    # A tiny local fixture tests the transport and receipt boundary only, not the original module.
    raw=b"fixture"
    blob=hashlib.sha1(b"blob "+str(len(raw)).encode()+bytes([0])+raw).hexdigest()
    monkeypatch.setattr(c,"BLUEPRINT_SOURCE_BLOB",blob)
    calls=[]
    graph={"schema":"fixture","nodes":[],"links":[]}
    def mock_run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[0]=="gh":
            body={"sha":blob,"path":c.BLUEPRINT_SOURCE_PATH,"encoding":"base64",
                  "content":base64.b64encode(raw).decode()}
        elif "compile" in cmd:
            assert "GH_TOKEN" not in kwargs["env"]
            body=graph
        else:
            assert "GH_TOKEN" not in kwargs["env"]
            assert json.loads(cmd[-1])=={"cycle_complete":False}
            body={"graph_sha256":c.canonical_sha(graph),"output":["HOLD"],
                  "trace":["start","branch","no"],"runtime":"LOCAL_IR_SIMULATOR",
                  "external_effect":False,"editor_compiled":False,"authority_delta":0}
        return subprocess.CompletedProcess(cmd,0,stdout=json.dumps(body).encode())
    monkeypatch.setattr(subprocess,"run",mock_run)
    receipt={"cycle_id":"test","source_sha":"a"*40}
    result=c.blueprint_cycle_review(receipt)
    assert len(calls)==3 and result["status"]=="OBSERVED"
    assert result["output"]=="HOLD" and result["invoked"] is True
    assert result["cycle_before_review_sha256"]==c.canonical_sha(receipt)
    assert result["production_admission"] is False


def test_oei_metadata_coverage_does_not_infer_health_or_causality():
    from datetime import datetime, timezone
    from tools.conductor_organism_observation import environmental_immunity_observation
    def member(stamp, run_id):
        return {"repository": "Hawkar-usls/Janus", "observation": {
            "state": "RUN_HISTORY_OBSERVED", "runs": [
                {"id": run_id, "updated_at": stamp, "conclusion": "success"}]}}
    organs = {"fresh": member("2026-12-11T09:00:00Z", 1),
              "stale": member("2026-12-09T09:00:00Z", 2),
              "future": member("2026-12-12T09:00:00Z", 3),
              "invalid": member("bad", 4),
              "private": {"repository": None, "observation": {"state": "PRIVATE_OR_UNBOUND_HOLD"}}}
    r = environmental_immunity_observation(organs, datetime(2026,12,11,10,tzinfo=timezone.utc))
    assert r["counts"] == {"FRESH_RUN_METADATA": 1, "STALE_RUN_METADATA": 1, "UNKNOWN": 3}
    assert r["fresh_metadata_coverage"] == 0.2
    assert r["risk_bounds"] == [0,1]
    assert all(row["organ_health"] == row["contamination"] == "UNKNOWN" for row in r["members"].values())
    assert r["causal_claim"] == "NOT_ESTABLISHED"
    assert r["authority_delta"] == r["gs_delta"] == 0
    assert not r["repair_authorized"] and not r["training_admission"]


def test_oei_r12_inheritance_prioritizes_recurrence_and_refuses_attempt_replay():
    from tools.beacon_external_receiver import seal
    from tools.rubicon_organic_failure_intake_r13c import (
        inherited_failure_memory, inherited_priority, inherited_diagnostic)
    prior = {"id":"old", "repository":"Hawkar-usls/Janus", "workflow":"a.yml",
             "run_id":1, "run_attempt":2, "head":"a"*40,
             "job_observation":{"state":"OBSERVED","run_attempt":2,"steps":[{"step":"failed"}]}}
    ledger=seal({"schema":"janus.rubicon.organic_failure.r13c.v1","run_id":"10",
                 "manifest_sha":"manifest","selected":[prior]})
    memory=inherited_failure_memory(ledger,"manifest","11")
    assert len(memory)==1
    assert inherited_failure_memory(ledger,"manifest","10")=={}
    assert inherited_failure_memory(ledger,"changed","11")=={}
    with pytest.raises(ValueError):
        inherited_failure_memory({**ledger,"run_id":"tampered"},"manifest","11")
    assert inherited_diagnostic(prior,memory)[1]=="REUSED_EXACT_ATTEMPT_DIAGNOSTIC"
    assert inherited_diagnostic({**prior,"run_attempt":3},memory)[0] is None
    assert inherited_diagnostic({**prior,"run_attempt":None},memory)[0] is None
    recurring={**prior,"id":"new","run_id":2,"new_to_ledger":True}
    unrelated={**recurring,"workflow":"b.yml"}
    assert inherited_priority(recurring,memory)<inherited_priority(unrelated,memory)
    assert inherited_diagnostic(recurring,memory)[0] is None


def test_oei_r13a_exam_requires_matched_prospective_outcome():
    from tools.beacon_external_receiver import seal
    from tools.rubicon_organic_failure_intake_r13c import oei_r13a_exam
    def gen(run,parent,pending,resolved,scored):
        return seal({"schema":"janus.oei.anticipatory.r13.v1","run_id":run,
                     "manifest_sha":"m","parent_sha256":parent,"pending":pending,
                     "resolved_this_cycle":resolved,"totals":{"scored":scored}})
    pred={"id":"p1","issuer_run":"1"}
    a=gen("1",None,[pred],[],0)
    ea=oei_r13a_exam(a,None)
    assert ea["linked_ledger_generations"]==1
    b=gen("2",a["sha256"],[],[{"forecast":pred,"outcome":"failure",
                              "brier_base":0.25,"brier_recent":0.16}],1)
    eb=oei_r13a_exam(b,{"oei_r13":a,"oei_r13a":ea})
    assert eb["linked_ledger_generations"]==2
    c=gen("3",b["sha256"],[],[],1)
    ec=oei_r13a_exam(c,{"oei_r13":b,"oei_r13a":eb})
    assert ec["matched_forecast_ids"]==["p1"]
    assert ec["prevention_proven"] is False
    assert ec["full_conductor_cycles_attested"] is False
    assert oei_r13a_exam(c,{"oei_r13":c,"oei_r13a":ec})==ec
    bad=gen("3","wrong",[],[],1)
    assert oei_r13a_exam(bad,{"oei_r13":b,"oei_r13a":eb})["linked_ledger_generations"]==1


def test_oei_r13a_preserves_real_pre_exam_generation():
    from tools.beacon_external_receiver import seal
    from tools.rubicon_organic_failure_intake_r13c import oei_r13a_exam
    p={"id":"p","issuer_run":"1"}
    a=seal({"schema":"janus.oei.anticipatory.r13.v1","run_id":"1",
            "manifest_sha":"m","parent_sha256":None,"pending":[p],
            "resolved_this_cycle":[],"totals":{"scored":0}})
    b=seal({"schema":"janus.oei.anticipatory.r13.v1","run_id":"2",
            "manifest_sha":"m","parent_sha256":a["sha256"],"pending":[p],
            "resolved_this_cycle":[],"totals":{"scored":0}})
    exam=oei_r13a_exam(b,{"run_id":"1","oei_r13":a})
    assert exam["linked_ledger_generations"]==2
    assert exam["history"][0]["issued_ids"]==["p"]
    assert exam["history"][0]["origin"]=="PERSISTED_PRE_EXAM_LEDGER"
    assert exam["status"]=="HOLD_PROSPECTIVE_EVIDENCE_INCOMPLETE"
    assert oei_r13a_exam(b,{"run_id":"unbound","oei_r13":a})["linked_ledger_generations"]==1


def test_oei_r13a_retains_delayed_forecast_in_rolling_exam():
    from tools.beacon_external_receiver import seal
    from tools.rubicon_organic_failure_intake_r13c import oei_r13a_exam
    pred={"id":"p","issuer_run":"1","durable_after":"2026-12-11T09:10:02+00:00"}
    def gen(run,parent,pending,resolved,scored):
        return seal({"schema":"janus.oei.anticipatory.r13.v1","run_id":run,
                     "manifest_sha":"m","parent_sha256":parent,"pending":pending,
                     "resolved_this_cycle":resolved,"totals":{"scored":scored}})
    a=gen("1",None,[pred],[],0)
    ea=oei_r13a_exam(a,None)
    for run in ("2","3","4","5"):
        b=gen(run,a["sha256"],[pred],[],0)
        eb=oei_r13a_exam(b,{"oei_r13":a,"oei_r13a":ea})
        a,ea=b,eb
    assert ea["history"][0]["run_id"]=="3"
    assert ea["history"][0]["issued_ids"]==[]
    assert ea["history"][0]["durable_pending_ids"]==["p"]
    b=gen("6",a["sha256"],[],[{"forecast":pred,"outcome":"failure",
                               "brier_base":0.25,"brier_recent":0.16}],1)
    eb=oei_r13a_exam(b,{"oei_r13":a,"oei_r13a":ea})
    c=gen("7",b["sha256"],[],[],1)
    ec=oei_r13a_exam(c,{"oei_r13":b,"oei_r13a":eb})
    assert ec["matched_forecast_ids"]==["p"]
    assert ec["prevention_proven"] is False


def test_oei_r14a_verifies_one_exact_attempt_and_replaces_mismatch():
    from tools.rubicon_organic_failure_intake_r13c import oei_r14a_compare
    cached={"state":"OBSERVED","run_attempt":2,"steps":[{"step":"old"}]}
    prior={"id":"p","repository":"Hawkar-usls/Janus","workflow":"a.yml",
           "run_id":1,"run_attempt":2,"head":"a"*40,"job_observation":cached}
    memory={("hawkar-usls/janus","a.yml"):prior}
    for fresh,status in [(cached,"MATCH"),
        ({"state":"OBSERVED","run_attempt":2,"steps":[{"step":"new"}]},"MISMATCH"),
        ({"state":"UNKNOWN","run_attempt":2,"steps":[]},"UNKNOWN")]:
        item=dict(prior); calls=[]
        def read(repo,rid,attempt):
            calls.append((repo,rid,attempt)); return fresh
        audit,n=oei_r14a_compare([item],memory,"11",read)
        assert n==1 and calls==[("Hawkar-usls/Janus",1,2)]
        assert audit["status"]==status and item["job_observation"]==fresh
        assert item["diagnostic_source"]=="FRESH_VERIFICATION_"+status
    assert oei_r14a_compare([{**prior,"run_attempt":3}],memory,"11",lambda *a: None)==(None,0)


def test_oei_r14b_custody_dedup_and_admission_boundary():
    from tools.beacon_external_receiver import seal
    from tools.rubicon_organic_failure_intake_r13c import oei_r14b_custody
    evidence={"repository":"Hawkar-usls/Janus","run_id":123,"attempt":1,
              "head":"a"*40,"fresh_sha256":"b"*64,"cached_sha256":"b"*64,
              "id":"c"*64,"status":"MATCH"}
    first=seal({"run_id":"1","paired_verification":evidence})
    old=seal({"manifest_sha":"m","oei_r14a":first})
    second=seal({"run_id":"2","paired_verification":evidence})
    result=oei_r14b_custody(old,second,"m","2")
    assert len(result["candidates"])==1
    assert len(result["new_candidate_ids"])==1
    assert result["candidates"][0]["source_cycle"]=="1"
    assert result["training_admission"] is False and result["nimb_ack"] is None
    third=seal({"run_id":"3","paired_verification":{**evidence,"status":"MISMATCH"}})
    old2=seal({"manifest_sha":"m","oei_r14a":second,"oei_r14b":result})
    retained=oei_r14b_custody(old2,third,"m","3")
    assert retained["retained_count"]==1 and retained["new_candidate_ids"]==[]
    assert retained["parent_custody_sha256"]==result["sha256"]
    assert oei_r14b_custody(old2,second,"m","2")==result

def test_causal_predecessor_real_git_state(monkeypatch):
    from tools.demiurge_conductor import load_cycle_predecessor
    monkeypatch.delenv("GITHUB_REF", raising=False)
    # Exact historical live CONDUCTOR commit, not a fabricated success.
    head = "bd4d291da06eae9970e46f4f379ace4598fb5aef"
    state = pathlib.Path("demiurge/conductor/state/JANUS_CONDUCTOR_STATE.json")
    out = pathlib.Path("demiurge/conductor/runs")
    prior = load_cycle_predecessor(head, state, out)
    assert prior is not None
    assert prior["source_sha"] == head
    assert len(prior["receipt_sha256"]) == len(prior["state_sha256"]) == 64
    assert prior["relay_verified"] is False and prior["depth"] == 0
    with pytest.raises(ValueError, match="PARTIAL_PARENT"):
        load_cycle_predecessor(head, state, out, expected_cycle=prior["cycle_id"])
    with pytest.raises(ValueError, match="EXACT_PARENT"):
        load_cycle_predecessor(head, state, out, expected_cycle=prior["cycle_id"],
                               expected_digest="0"*64, expected_run="48879095910",
                               expected_state=prior["state_sha256"])


@pytest.mark.parametrize("head", ["a"*40, "b"*40])
def test_startup_slot_waits_without_adopting_run(monkeypatch, head):
    from tools import demiurge_conductor as c
    from types import SimpleNamespace
    rows=iter([[{"databaseId":123,"status":"in_progress","headSha":head}],
               [{"databaseId":123,"status":"completed","headSha":head}]])
    pins=[]
    monkeypatch.setattr(c,"fresh_dispatch_source",lambda *a: pins.append(a) or "a"*40)
    monkeypatch.setattr(c.subprocess,"run",lambda *a,**k: SimpleNamespace(returncode=0,stdout=json.dumps(next(rows))))
    monkeypatch.setattr(c.time,"sleep",lambda n: None)
    r=c.await_startup_slot("Hawkar-usls/Janus-Demiurge","janus-research-spine.yml","a"*40,STARTUP_POLICY)
    assert r["status"]=="SLOT_READY" and r["phase_source_sha"]=="a"*40
    assert len(pins)==3
    assert r["observed_conflicts"]==[{"run_id":123,"head_sha":head,
        "relation":"SAME_SOURCE" if head=="a"*40 else "OTHER_SOURCE",
        "terminal_seen":True,"adopted_as_child":False}]


def test_startup_slot_blocks_changed_pins(monkeypatch):
    from tools import demiurge_conductor as c
    from types import SimpleNamespace
    calls=[]
    def pin(*args):
        calls.append(1)
        if len(calls)>1:raise ValueError("CHILD_WORKFLOW_PIN_CHANGED")
        return "a"*40
    monkeypatch.setattr(c,"fresh_dispatch_source",pin)
    monkeypatch.setattr(c.subprocess,"run",lambda *a,**k: SimpleNamespace(returncode=0,stdout=json.dumps([{"databaseId":123,"status":"queued","headSha":"b"*40}])))
    monkeypatch.setattr(c.time,"sleep",lambda n: None)
    r=c.dispatch_and_wait(chosen={"workflow":"janus-research-spine.yml","phase":"SENSE"},repo="Hawkar-usls/Janus-Demiurge",source_sha="a"*40,launcher_policy=LAUNCHER,policy=STARTUP_POLICY,prompt="test")
    assert r["status"]=="PHASE_SOURCE_HOLD" and r["terminal"] is False
    assert len(r["active_slot"]["observed_conflicts"])==1


def test_startup_slot_timeout_never_adopts_child(monkeypatch):
    from tools import demiurge_conductor as c
    from types import SimpleNamespace
    clock=[0.]
    monkeypatch.setattr(c.time,"monotonic",lambda: clock[0])
    monkeypatch.setattr(c.time,"sleep",lambda n: clock.__setitem__(0,clock[0]+n))
    monkeypatch.setattr(c,"fresh_dispatch_source",lambda *a:"a"*40)
    monkeypatch.setattr(c.subprocess,"run",lambda *a,**k: SimpleNamespace(returncode=0,stdout=json.dumps([{"databaseId":123,"status":"queued","headSha":"b"*40}])))
    policy={**STARTUP_POLICY,"wait_timeout_seconds":3,"poll_interval_seconds":1}
    r=c.await_startup_slot("Hawkar-usls/Janus-Demiurge","janus-research-spine.yml","a"*40,policy)
    assert r["status"]=="ACTIVE_SLOT_TIMEOUT_HOLD" and clock[0]==3.
    assert r["observed_conflicts"][0]["adopted_as_child"] is False


def test_startup_slot_does_not_treat_disappeared_run_as_completed(monkeypatch):
    from tools import demiurge_conductor as c
    from types import SimpleNamespace
    rows=iter([[{"databaseId":123,"status":"queued","headSha":"b"*40}],[]])
    monkeypatch.setattr(c,"fresh_dispatch_source",lambda *a:"a"*40)
    monkeypatch.setattr(c.subprocess,"run",lambda *a,**k: SimpleNamespace(returncode=0,stdout=json.dumps(next(rows))))
    monkeypatch.setattr(c.time,"sleep",lambda n: None)
    r=c.await_startup_slot("Hawkar-usls/Janus-Demiurge","janus-research-spine.yml","a"*40,STARTUP_POLICY)
    assert r["status"]=="ACTIVE_SLOT_TERMINAL_UNVERIFIED_HOLD"


def test_archived_node_receipts_keep_original_hash_and_attempt_checks(tmp_path):
    from tools.conductor_growth_r24 import import_canary, CANARY_REPO, CANARY_RUN, CANARY_HEAD
    from tools.conductor_homeostasis_r26 import witness, WITNESSES
    archive = ROOT / "tests/evidence/conductor_node_r23"
    rows = [(CANARY_REPO, CANARY_RUN, CANARY_HEAD, "pull_request", "research/conductor-r23-node", None)]
    rows += [(repo, run_id, head, "push", "main", key)
             for key, (repo, run_id, head, _) in WITNESSES.items()]
    for repo, run_id, head, event, branch, key in rows:
        p = archive / f"{run_id}-1.json"
        def read(endpoint):
            assert endpoint == f"repos/{repo}/actions/runs/{run_id}/attempts/1"
            return {"id": run_id, "head_sha": head, "head_branch": branch,
                    "event": event, "conclusion": "success", "status": "completed",
                    "run_attempt": 1, "path": ".github/workflows/conductor-repository-node.yml",
                    "head_repository": {"full_name": repo}, "updated_at": "2026-12-09T17:40:00Z"}
        def consume(path, reader):
            return import_canary(path, reader) if key is None else witness(key, path, reader)
        got = consume(p, read)
        assert got["authority_delta"] == 0
        bad = tmp_path / "changed.json"
        bad.write_bytes(p.read_bytes() + b" ")
        with pytest.raises(ValueError, match="SHA_MISMATCH|HASH_HOLD"):
            consume(bad, read)
        with pytest.raises(ValueError, match="PROVENANCE_HOLD"):
            consume(p, lambda endpoint: {**read(endpoint), "run_attempt": 2})
