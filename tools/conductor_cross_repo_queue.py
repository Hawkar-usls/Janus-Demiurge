"""Fail-closed cross-repository CONDUCTOR queue planner (no dispatch authority).

Only explicitly admitted organs may enter the queue. BELL remains the sole
atomic dispatch authority; this planner cannot create refs or launch workflows.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
from tools.conductor_organism_observation import gh_read

ACTIVE = ("queued", "requested", "waiting", "pending", "in_progress")
SHA = re.compile(r"[0-9a-f]{40}\\Z")
REPO = re.compile(r"Hawkar-usls/[A-Za-z0-9_.-]+\\Z")
WORKFLOW = re.compile(r"[A-Za-z0-9_.-]+\\.ya?ml\\Z")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def plan(admitted, read=gh_read, stop=None):
    """Produce evidence-only queue; unknown data never grants dispatch."""
    require(isinstance(admitted, list) and len(admitted) <= 100, "ADMISSION_FORMAT")
    require(stop is not None, "STOP_STATE_UNKNOWN")
    entries = []
    seen = set()
    for item in admitted:
        require(isinstance(item, dict), "ADMISSION_ITEM")
        repo, workflow = item.get("repo"), item.get("workflow")
        require(isinstance(repo, str) and REPO.fullmatch(repo), "REPO_SCOPE")
        require(isinstance(workflow, str) and WORKFLOW.fullmatch(workflow), "WORKFLOW_SCOPE")
        require(item.get("organ_evidence_sha256") and re.fullmatch(r"[0-9a-f]{64}", item["organ_evidence_sha256"]), "ORGAN_EVIDENCE")
        require((repo, workflow) not in seen, "DUPLICATE_ADMISSION")
        seen.add((repo, workflow))
        row = {"repo": repo, "workflow": workflow, "decision": "HOLD", "reason": "UNVERIFIED",
               "run_id": None, "claim_ref": None, "exam": "PENDING",
               "organ_evidence_sha256": item["organ_evidence_sha256"]}
        entries.append(row)
        if stop:
            row["reason"] = "JANUS_STOP"
            continue
        try:
            head = read(f"repos/{repo}/commits/main")
            require(isinstance(head, dict) and isinstance(head.get("sha"), str) and SHA.fullmatch(head["sha"]), "HEAD_UNKNOWN")
            row["head_sha"] = head["sha"]
            meta = read(f"repos/{repo}/actions/workflows/{workflow}")
            require(isinstance(meta, dict) and meta.get("state") == "active" and
                    meta.get("path") == ".github/workflows/" + workflow and
                    type(meta.get("id")) is int, "WORKFLOW_UNKNOWN")
            row["workflow_id"] = meta["id"]
            # A workflow's metadata does not attest workflow_dispatch eligibility.
            # Admission must be independently established from the pinned YAML.
            source = read(f"repos/{repo}/contents/.github/workflows/{workflow}?ref={head['sha']}")
            require(isinstance(source, dict) and source.get("sha") and source.get("encoding") == "base64", "SOURCE_UNKNOWN")
            import base64
            raw = base64.b64decode("".join(source["content"].split()), validate=True)
            git_blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\\0" + raw).hexdigest()
            require(git_blob == source["sha"], "SOURCE_BLOB_MISMATCH")
            # Restrictive YAML line match; ambiguous syntax is HOLD, never eligible.
            yaml = raw.decode("utf-8")
            require(re.search(r"(?m)^  workflow_dispatch:\\s*(?:#.*)?$", yaml), "NOT_EXPLICIT_DISPATCH")
            require(not re.search(r"(?m)^  (?:workflow_run|repository_dispatch):", yaml), "RECURSIVE_TRIGGER_REVIEW")
            row["source_blob_sha"] = git_blob
            active = False
            for status in ACTIVE:
                runs = read(f"repos/{repo}/actions/workflows/{meta['id']}/runs?status={status}&per_page=1")
                require(isinstance(runs, dict) and type(runs.get("total_count")) is int, "ACTIVE_UNKNOWN")
                if runs["total_count"]:
                    active = True
            row["reason"] = "ACTIVE_RUN" if active else "BELL_CLAIM_AND_CUSTODY_REQUIRED"
            row["decision"] = "SKIP" if active else "HOLD"
        except (ValueError, KeyError, TypeError, UnicodeError) as exc:
            row["reason"] = str(exc) if isinstance(exc, ValueError) else "SOURCE_PARSE_UNKNOWN"
    payload = {"schema": "janus.conductor.cross_repo_queue.v1", "authority": False,
               "dispatch_count": 0, "entries": entries}
    payload["sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--admission", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.admission.read_text())
    report = plan(data, stop=os.environ.get("JANUS_STOP", "").lower() not in ("", "false", "0"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\\n")


if __name__ == "__main__":
    main()
