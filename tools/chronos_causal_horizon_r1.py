"""CHRONOS × GRAVITY: read-only structural reachability, actual Actions snapshots."""
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from urllib.request import Request, urlopen
from janus_model.extensions.temporal_address import seal, verified, digest

PLAN = Path("protocol/CHRONOS_CAUSAL_HORIZON_R1.json")
OUT = Path(os.environ["RUNNER_TEMP"]) / "causal-horizon"
REPO = "Hawkar-usls/Janus-Demiurge"
HEX = re.compile(r"[a-f0-9]{40}")

def require(ok, why):
    if not ok:
        raise ValueError(why)

def get(path):
    req = Request("https://api.github.com/repos/" + REPO + path, headers={
        "Authorization": "Bearer " + os.environ["GH_TOKEN"],
        "Accept": "application/vnd.github+json", "User-Agent": "janus-chronos-horizon-r1",
        "X-GitHub-Api-Version": "2022-11-28"})
    with urlopen(req, timeout=35) as response:
        raw = response.read(16_000_001)
    require(len(raw) <= 16_000_000, "API_RESPONSE_BOUND")
    return json.loads(raw), hashlib.sha256(raw).hexdigest()

def main():
    plan = json.loads(PLAN.read_bytes())
    require(plan["repository"] == REPO and len(plan["runs"]) == 8, "PLAN")
    sources = []
    for rid, sha, created, event in plan["runs"]:
        row, raw_sha = get("/actions/runs/" + str(rid))
        require((row["id"], row["head_sha"], row["created_at"], row["event"]) ==
                (rid, sha, created, event) and row["status"] == "completed" and
                row["conclusion"] == "success" and row["run_attempt"] == 1 and
                row["updated_at"] < plan["cutoff"] and
                row["head_repository"]["full_name"].lower() == REPO.lower() and
                (event != "push" or row["head_branch"] == "main") and HEX.fullmatch(sha),
                "RUN_PROVENANCE")
        fields = dict(id=rid, head_sha=sha, created_at=created, event=event,
                      updated_at=row["updated_at"], run_attempt=1, status="completed",
                      conclusion="success", head_branch=row["head_branch"])
        sources.append(dict(fields=fields, fields_sha256=digest(fields), response_sha256=raw_sha))
    heads = [x[1] for x in plan["runs"]]
    require(len(set(heads)) == len(heads), "DUPLICATE_HEAD")
    # Only commit metadata fetched; no historical source files checked out or executed.
    graphdir = Path(os.environ["RUNNER_TEMP"]) / "horizon-commit-objects.git"
    subprocess.run(["git", "init", "--bare", str(graphdir)], check=True, stdout=subprocess.DEVNULL)
    def git(*args, capture=False, env=None):
        return subprocess.run(["git", "-C", str(graphdir), *args], check=True,
                              stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
                              env=env, timeout=180).stdout
    git("remote", "add", "origin", "https://github.com/" + REPO + ".git")
    git("config", "remote.origin.promisor", "true")
    git("config", "remote.origin.partialclonefilter", "tree:0")
    auth = base64.b64encode(("x-access-token:" + os.environ["GH_TOKEN"]).encode()).decode()
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_CONFIG_COUNT="1",
               GIT_CONFIG_KEY_0="http.https://github.com/.extraheader",
               GIT_CONFIG_VALUE_0="AUTHORIZATION: basic " + auth)
    git("fetch", "--no-tags", "--filter=tree:0", "origin", *heads, env=env)
    require(git("rev-parse", "--is-shallow-repository", capture=True).strip() == b"false",
            "SHALLOW_GRAPH")
    raw = git("rev-list", "--parents", *heads, capture=True)
    require(0 < len(raw) <= 30_000_000, "GRAPH_BYTES")
    graph = {}
    for line in raw.decode("ascii").splitlines():
        node, *parents = line.split()
        require(HEX.fullmatch(node) and node not in graph and
                all(HEX.fullmatch(p) for p in parents), "GRAPH_NODE")
        graph[node] = parents
    require(0 < len(graph) <= 200_000 and all(h in graph for h in heads) and
            all(p in graph for ps in graph.values() for p in ps), "GRAPH_INCOMPLETE")
    # Existing temporal-address ancestry engine; adapt actual commit IDs/parents only.
    # Do not append fake model checkpoint or fabricated ledger events.
    from janus_model.extensions.temporal_address import Ledger
    ledger = Ledger()
    ledger.states = {k: {"parents": v} for k, v in graph.items()}
    ancestors = {h: ledger.ancestors(graph[h]) for h in heads}
    require(all(h not in ancestors[h] for h in heads), "GRAPH_CYCLE")
    predictions = []
    for a, ah, at, _ in plan["runs"]:
        for b, bh, bt, _ in plan["runs"]:
            if a != b:
                predictions.append(dict(a=a, b=b, graph=int(ah in ancestors[bh]),
                                        baseline=int(at < bt)))
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "graph.txt").write_bytes(raw)
    receipt = seal(dict(schema="janus.chronos.causal_horizon.predictions.r1",
        status="FROZEN_UNGRADED", plan_sha256=digest(plan),
        experiment_sha=os.environ["JANUS_EXPERIMENT_SHA"], run_id=os.environ["GITHUB_RUN_ID"],
        run_attempt=os.environ["GITHUB_RUN_ATTEMPT"], sources=sources,
        graph_nodes=len(graph), graph_bytes_sha256=hashlib.sha256(raw).hexdigest(),
        predictions=predictions, training_authorized=False, promotion_authority=False,
        authority_delta=0, model_invocations=0, gradient_updates=0))
    require(verified(receipt), "SEAL")
    (OUT / "predictions.json").write_text(json.dumps(receipt, sort_keys=True, indent=2)+"\n")
    print("CAUSAL_HORIZON_FROZEN", len(predictions), len(graph), receipt["sha256"])

if __name__ == "__main__":
    main()
