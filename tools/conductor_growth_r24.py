"""R2.4: evidence-bound growth planning and imported node receipt validation.

Read-only. Never create PRs, dispatch workflows, or execute imported data.
RUBICON requests are proposals only; NEXUS admission remains external.
"""
from __future__ import annotations
import base64
import hashlib
import json
import pathlib
import re
import sys
from tools.conductor_organism_observation import gh_read

ROOT = "Hawkar-usls/Janus"
NODE = "conductor-repository-node.yml"
REV = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
CANARY_REPO = "Hawkar-usls/Janus_Cinema"
CANARY_RUN = 48362346223
CANARY_HEAD = "5db30b5db34f9a8e1f0121cff53d6d691491d2986674c7a33fea451fc93c1058"
CANARY_RECEIPT = "dd12daa4e9d88a128fe9be2c975e5915c476be7ffb2a879b0b4caafd96517b84"

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def read_file(read, repo, path, sha):
    r = read(f"repos/{repo}/contents/{path}?ref={sha}")
    if not isinstance(r, dict) or r.get("encoding") != "base64":
        raise ValueError("FILE_UNAVAILABLE")
    raw = base64.b64decode("".join(r["content"].split()), validate=True)
    if len(raw) > 1048576:
        raise ValueError("FILE_TOO_LARGE")
    return raw

def plan(report, read=gh_read):
    out = []
    for item in report["enrollment"]["entries"]:
        if item["state"] != "PROPOSE_NODE_PR":
            continue
        repo, key = item["repository"], item["organ_key"]
        state = {"repository": repo, "organ_key": key, "status": "HOLD",
                 "authority_delta": 0, "install_authorized": False}
        try:
            if not re.fullmatch(r"Hawkar-usls/[A-Za-z0-9_.-]+", repo):
                raise ValueError("REPO_REFUSED")
            if report["organs"][key]["repository"].lower() != repo.lower():
                raise ValueError("MEMBERSHIP_MISMATCH")
            meta = read("repos/"+repo)
            if not meta or meta["private"] is not False or meta["archived"] is not False or meta["fork"] is not False:
                raise ValueError("REPO_METADATA_HOLD")
            head = read(f"repos/{repo}/commits/{meta['default_branch']}")["sha"]
            if not REV.fullmatch(head):
                raise ValueError("HEAD_UNKNOWN")
            raw = read_file(read, repo, ".janus/JANUS_ORGANISM_LINK.json", head)
            link = json.loads(raw)
            if not (link.get("schema") == "janus.organism.member_link.v1"
                    and link.get("organism_id") == "JANUS_FEDERATED_ORGANISM"
                    and link.get("member_repository","").lower() == repo.lower()
                    and link.get("organ_key") == key
                    and link.get("authority_delta") == 0
                    and link.get("cross_repo_write_default") == "DENY"):
                raise ValueError("MEMBER_LINK_HOLD")
            paths = read(f"repos/{repo}/contents/.github/workflows?ref={head}")
            if not isinstance(paths, list) or len(paths) >= 1000:
                raise ValueError("WORKFLOW_INVENTORY_HOLD")
            if any(p.get("name") == NODE for p in paths):
                raise ValueError("NODE_ALREADY_PRESENT")
            identity = {"repository_id": meta["id"], "organ_key": key,
                        "operation": "PROPOSE_REPOSITORY_NODE",
                        "target_path": ".github/workflows/"+NODE}
            state.update({"status": "RUBICON_PROPOSAL_PENDING_NEXUS_ADMISSION",
                          "proposal_id": digest(identity), "target_sha": head,
                          "membership_sha256": hashlib.sha256(raw).hexdigest(),
                          "manifest_sha": report["manifest_sha"],
                          "target_path": identity["target_path"],
                          "nexus_status": "NOT_ADMITTED", "rubicon_status": "NOT_DISPATCHED",
                          "paid_allowed": False, "review_required": True})
        except (ValueError, TypeError, KeyError, AttributeError):
            state["reason"] = "MEMBERSHIP_OR_INVENTORY_UNVERIFIED"
        out.append(state)
    return out

def import_canary(path, read=gh_read):
    raw = pathlib.Path(path).read_bytes()
    if len(raw) > 16384 or hashlib.sha256(raw).hexdigest() != CANARY_RECEIPT:
        raise ValueError("CANARY_RECEIPT_SHA_MISMATCH")
    run = read(f"repos/{CANARY_REPO}/actions/runs/{CANARY_RUN}/attempts/1")
    if not run or not (run["id"] == CANARY_RUN and run["head_sha"] == CANARY_HEAD
                       and run["path"] == ".github/workflows/"+NODE
                       and run["event"] == "pull_request" and run["conclusion"] == "success"
                       and run["status"] == "completed" and run["run_attempt"] == 1
                       and run["head_repository"]["full_name"].lower() == CANARY_REPO.lower()):
        raise ValueError("CANARY_RUN_PROVENANCE_HOLD")
    row = json.loads(raw)
    if not (row["schema"] == "janus.conductor.node_observation.v1"
            and row["repository"].lower() == CANARY_REPO.lower()
            and row["organ_key"] == "cinema" and row["run_id"] == str(CANARY_RUN)
            and row["run_attempt"] == "1" and row["state"] == "LOCAL_NODE_OBSERVED"
            and row["authority_delta"] == 0 and row["dispatch_count"] == 0
            and row["paid_allowed"] is False):
        raise ValueError("CANARY_RECEIPT_CONTRACT_HOLD")
    return {"repository": CANARY_REPO, "source_run": CANARY_RUN,
            "source_head": CANARY_HEAD, "receipt_sha256": CANARY_RECEIPT,
            "status": "EXACT_HISTORICAL_NODE_RECEIPT_IMPORTED",
            "fresh_scheduled_exchange": False, "authority_delta": 0}

TEMPLATE_SHA = "a712f8e911f4c5ddc87c86dec16ca182840a8e4c090cd82678bc0a6adcbd829c"
TEMPLATE_PIN = "992c55e013d3763cc4ca93ab9f79b938e1f1b0fd"
RUBICON_CYCLE_LIMIT = 3

def compile_review_queue(proposals, read=gh_read):
    """Prepare fixed-template, bounded review packages; no repository writes."""
    raw = read_file(read, CANARY_REPO, ".github/workflows/"+NODE, TEMPLATE_SHA)
    template = raw.decode("utf-8")
    expected = "uses: Hawkar-usls/Janus-Demiurge/.github/workflows/conductor-repository-node-r23.yml@" + TEMPLATE_PIN
    if template.count(expected) != 1 or template.count("37 */6 * * *") != 1:
        raise ValueError("REVIEWED_TEMPLATE_MISMATCH")
    packages, skipped, seen = [], [], set()
    for row in sorted(proposals, key=lambda r: r["repository"].lower()):
        if row.get("status") != "RUBICON_PROPOSAL_PENDING_NEXUS_ADMISSION":
            continue
        key, repo = row["proposal_id"], row["repository"]
        if key in seen:
            continue
        seen.add(key)
        prs = read(f"repos/{repo}/pulls?state=open&per_page=100")
        if not isinstance(prs, list) or len(prs) >= 100:
            skipped.append({"proposal_id":key,"repository":repo,"reason":"PR_INVENTORY_UNKNOWN"})
            continue
        if any("conductor" in str(p.get("head",{}).get("ref","")).lower()
               or "conductor" in str(p.get("title","")).lower() for p in prs):
            skipped.append({"proposal_id":key,"repository":repo,"reason":"CONDUCTOR_REVIEW_ALREADY_OPEN"})
            continue
        if len(packages) >= RUBICON_CYCLE_LIMIT:
            skipped.append({"proposal_id":key,"repository":repo,"reason":"CYCLE_BUDGET_DEFERRED"})
            continue
        # Stagger deterministic six-hour windows; the generated YAML is data
        # for review, not an execution instruction.
        minute = int(key[:8],16) % 60
        candidate = template.replace("37 */6 * * *",f"{minute} */6 * * *")
        packages.append({"proposal_id":key,"repository":repo,"target_sha":row["target_sha"],
                         "target_path":row["target_path"],"manifest_sha":row["manifest_sha"],
                         "membership_sha256":row["membership_sha256"],
                         "template_repository":CANARY_REPO,"template_sha":TEMPLATE_SHA,
                         "template_sha256":hashlib.sha256(raw).hexdigest(),
                         "candidate_sha256":hashlib.sha256(candidate.encode()).hexdigest(),
                         "candidate_yaml":candidate,"status":"REVIEW_QUEUE_ONLY",
                         "nexus_admitted":False,"automatic_execution":False,
                         "authority_delta":0})
    return {"schema":"janus.conductor.growth_review_queue.v2.5",
            "packages":packages,"skipped":skipped,"cycle_limit":RUBICON_CYCLE_LIMIT,
            "automatic_install":False,"authority_delta":0}

def main():
    report = json.loads(pathlib.Path(sys.argv[1]).read_text())
    proposals = plan(report)
    row = import_canary(sys.argv[2])
    queue = compile_review_queue(proposals)
    out = {"schema": "janus.conductor.growth.v2.4",
           "manifest_sha": report["manifest_sha"], "inventory_complete": report["enrollment"]["inventory_complete"],
           "proposals": proposals, "canary": row, "growth_review_queue": queue,
           "install_count": 0, "dispatch_count": 0, "authority_delta": 0,
           "organism_status": "HOLD"}
    pathlib.Path(sys.argv[3]).write_text(json.dumps(out, indent=2, sort_keys=True)+"\n")
    print("CONDUCTOR_R24_HISTORICAL_IMPORT=PASS",
          "proposals="+str(sum(x["status"].startswith("RUBICON_PROPOSAL") for x in proposals)),
          "hold="+str(sum(x["status"]=="HOLD" for x in proposals)),
          "inventory_complete="+str(out["inventory_complete"]),
          "review_packages="+str(len(queue["packages"])),
          "deferred_or_duplicate="+str(len(queue["skipped"])))

if __name__ == "__main__":
    main()
