"""R2.7B: accept only bounded, same-repository completion signals.
No dispatch, credential access, or execution of upstream artifacts.
"""
import argparse
import json
import os
from pathlib import Path
from tools.beacon_atomic_cas import bundle, verify, verify_transition, DIR

REPO = "Hawkar-usls/Janus-Demiurge"
SOURCES = {
    418285647: ("ESSENCE v2.3 continuous bounded evolutionary pulse",
                ".github/workflows/essence-v23-continuous-pulse.yml",
                {"schedule", "push", "workflow_run", "workflow_dispatch"}),
    419242542: ("JANUS Sentinel Cross-Repository Mesh Guardian",
                ".github/workflows/janus-sentinel-mesh.yml",
                {"schedule", "workflow_run"}),
}
PAUSE = ("SENTINEL_PAUSED", "ESSENCE_EVOLUTION_PAUSED", "ESSENCE_PULSE_PAUSED")


def source(event, payload, repo, ref, flags):
    if repo != REPO:
        raise ValueError("REPOSITORY")
    if event == "pull_request":
        return "PR_READ_ONLY"
    if ref != "refs/heads/main":
        raise ValueError("BRANCH")
    if any(str(flags.get(k, "")).lower() == "true" for k in PAUSE):
        raise ValueError("PAUSED")
    if event == "push":
        return "MAIN_MAINTENANCE"
    if event != "workflow_run" or payload.get("action") != "completed":
        raise ValueError("EVENT")
    run = payload.get("workflow_run") or {}
    identity = run.get("workflow_id")
    if type(identity) is not int or identity not in SOURCES:
        raise ValueError("SOURCE")
    name, path, events = SOURCES[identity]
    if (run.get("name") != name or run.get("path") != path
            or (run.get("head_repository") or {}).get("full_name") != REPO
            or (payload.get("repository") or {}).get("full_name") != REPO
            or run.get("head_branch") != "main"
            or run.get("status") != "completed" or run.get("conclusion") != "success"
            or type(run.get("id")) is not int or run["id"] <= 0
            or run.get("event") not in events):
        raise ValueError("UNTRUSTED_COMPLETION")
    if identity == 419242542:
        return "MESH_SCHEDULE" if run["event"] == "schedule" else "MESH_CHAIN"
    return "ESSENCE"


def has_new(before, after):
    verify_transition(before, after)
    old,_ = verify(before)
    new,_ = verify(after)
    fresh = set(new["records"]) - set(old["records"])
    report = json.loads(after["report.json"])
    feedback = json.loads(after["feedback-report.json"])
    if report["new"] != len(fresh) or feedback["new_packets"] != len(fresh):
        raise ValueError("NEW_COUNT")
    # No new UUID => preserve all four committed files, including previous report
    # counters and forecast state. Replays do not generate time-only writes.
    return bool(fresh)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["source","new"])
    p.add_argument("--repo",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    if a.mode=="source":
        result=source(os.environ["GITHUB_EVENT_NAME"],
                      json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text()),
                      os.environ["GITHUB_REPOSITORY"],os.environ["GITHUB_REF"],os.environ)
        print("BEACON_WAKE_SOURCE",result,flush=True)
    else:
        yes=has_new(bundle(a.repo/DIR),bundle(a.out,True))
        with open(os.environ["GITHUB_OUTPUT"],"a") as f:
            f.write("has_new="+str(yes).lower()+"\n")
        print("BEACON_WAKE_NEW_UUID" if yes else "BEACON_WAKE_NOOP",flush=True)


if __name__=="__main__":
    main()
