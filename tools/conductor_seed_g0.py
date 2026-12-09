"""CONDUCTOR SEED G0: one-shot enrollment via reviewed pull requests.

Default is plan-only. Use --apply explicitly with an authorized GitHub CLI
credential scoped to these repositories (contents/workflows and PR writes).
Never overwrites, merges, dispatches, enables schedules, or changes permissions.
"""
import argparse
import base64
import json
import subprocess

ROOT = "Hawkar-usls/Janus"
MANIFEST = "organism/JANUS_ORGANISM_v1.json"
PATH = ".github/workflows/conductor-repository-node.yml"
BRANCH = "feature/conductor-seed-g0"
ALLOW = frozenset("Hawkar-usls/" + x for x in (
    "Janus", "janus-meta-registry", "Janus-Fundamentum", "AIFC", "Demi_Head",
    "-Terminal-for-Janus", "Hrain", "iNaiHR", "janus-io-public",
    "janus-distributed-ai-swarm", "aura-oracle-tg", "TOPA", "Janus-Cosmos",
    "Janus_Genesis", "The-Voice-of-Janus", "Echo-Pyramid", "SCOBY-D0",
    "Fast-CAT-SHAiTan", "janus-first-followers-club-"))
TEMPLATE = """name: JANUS Conductor repository node
on:
  workflow_dispatch:
  pull_request:
    branches: [main]
    paths: ['.github/workflows/conductor-repository-node.yml']
  push:
    branches: [main]
    paths: ['.github/workflows/conductor-repository-node.yml']
permissions:
  contents: read
  actions: read
concurrency:
  group: conductor-repository-node
  cancel-in-progress: false
jobs:
  node:
    if: github.event_name != 'pull_request' || github.event.pull_request.head.repo.full_name == github.repository
    uses: Hawkar-usls/Janus-Demiurge/.github/workflows/conductor-repository-node-r23.yml@992c55e013d3763cc4ca93ab9f79b938e1f1b0fd
"""
TITLE = "CONDUCTOR SEED G0: canonical local node"
BODY = ("Universal read-only Conductor seed using the reviewed R2.3 reusable workflow. "
        "No cross-repository write, automatic dispatch, schedule, or authority elevation. "
        "Local specialization and weight promotion require independent evidence and a separate admission.")

def api(endpoint, method="GET", data=None):
    cmd = ["gh", "api", "--method", method, endpoint]
    if data is not None:
        cmd += ["--input", "-"]
    p = subprocess.run(cmd, input=None if data is None else json.dumps(data),
                       text=True, capture_output=True, timeout=40, check=True)
    return json.loads(p.stdout)

def read_json(repo, path, sha):
    d = api(f"repos/{repo}/contents/{path}?ref={sha}")
    return json.loads(base64.b64decode(d["content"]))

def enrollment(repo, key, manifest, apply):
    meta = api("repos/"+repo)
    if (meta.get("full_name") != repo or meta.get("default_branch") != "main"
        or meta.get("private") is not False or meta.get("archived") is not False
        or meta.get("fork") is not False):
        return {"repo": repo, "state": "HOLD_REPO_POLICY"}
    sha = api(f"repos/{repo}/commits/main")["sha"]
    link = read_json(repo, ".janus/JANUS_ORGANISM_LINK.json", sha)
    if (link.get("schema") != "janus.organism.member_link.v1"
        or link.get("organ_key") != key or link.get("member_repository") != repo
        or link.get("organism_id") != manifest["organism_id"]
        or link.get("authority_delta") != 0 or link.get("cross_repo_write_default") != "DENY"):
        return {"repo": repo, "state": "HOLD_LINK"}
    paths = api(f"repos/{repo}/contents/.github/workflows?ref={sha}")
    if not isinstance(paths, list) or len(paths) >= 1000:
        return {"repo": repo, "state": "HOLD_INVENTORY"}
    if any("conductor" in p["name"].lower() or "bell" in p["name"].lower() for p in paths):
        return {"repo": repo, "state": "EXISTING_PRESERVED"}
    prs = api(f"repos/{repo}/pulls?state=open&head=Hawkar-usls:{BRANCH}&base=main")
    if prs:
        return {"repo": repo, "state": "EXISTING_PR_PRESERVED", "url": prs[0]["html_url"]}
    if not apply:
        return {"repo": repo, "state": "READY_FOR_PR", "source_sha": sha}
    # No force updates; if an existing branch has no PR, stop and review it.
    api(f"repos/{repo}/git/refs", "POST", {"ref":"refs/heads/"+BRANCH,"sha":sha})
    api(f"repos/{repo}/contents/{PATH}", "PUT", {
        "branch": BRANCH, "message": TITLE,
        "content": base64.b64encode(TEMPLATE.encode()).decode()})
    pr = api(f"repos/{repo}/pulls", "POST",
             {"title":TITLE,"body":BODY,"head":BRANCH,"base":"main"})
    return {"repo":repo,"state":"PR_CREATED","url":pr["html_url"],"source_sha":sha}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--apply", action="store_true")
    p.add_argument("--repo", choices=sorted(ALLOW), action="append")
    a = p.parse_args()
    sha = api(f"repos/{ROOT}/commits/main")["sha"]
    m = read_json(ROOT, MANIFEST, sha)
    if m.get("schema") != "janus.organism.v1" or m.get("canonical_repository") != ROOT:
        raise SystemExit("MANIFEST_HOLD")
    members = {v["repo"]: k for k,v in m["members"].items()
               if v.get("class") != "PRIVATE_GATED" and v.get("repo") in ALLOW}
    selected = set(a.repo or ALLOW)
    if not selected <= members.keys():
        raise SystemExit("CANONICAL_MEMBERSHIP_HOLD")
    results = []
    for repo in sorted(selected):
        try:
            results.append(enrollment(repo,members[repo],m,a.apply))
        except (subprocess.SubprocessError, ValueError, KeyError, TypeError):
            results.append({"repo":repo,"state":"HOLD_API_OR_CONFLICT"})
    print(json.dumps({"manifest_sha":sha,"apply":a.apply,"results":results,
                      "authority_delta":0,"dispatch_count":0,"paid_allowed":False}, indent=2))
if __name__ == "__main__":
    main()
