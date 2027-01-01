"""Independent implementation of the retrospective reachability examiner.
No predictor import, no model updates, no promotion or physical-causality claim."""
from collections import Counter
import hashlib
import itertools
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen
from janus_model.extensions.temporal_address import digest, seal, verified

REPO = "Hawkar-usls/Janus-Demiurge"
PLAN = Path("protocol/CHRONOS_CAUSAL_HORIZON_R1.json")
ROOT = Path(os.environ["RUNNER_TEMP"])

def check(ok, reason):
    if not ok:
        raise ValueError(reason)

def api(path):
    request = Request("https://api.github.com/repos/" + REPO + path, headers={
        "Authorization": "Bearer " + os.environ["GH_TOKEN"],
        "Accept":"application/vnd.github+json", "User-Agent":"janus-causal-horizon-exam",
        "X-GitHub-Api-Version":"2022-11-28"})
    with urlopen(request, timeout=45) as response:
        data = response.read(16_000_001)
    check(len(data) <= 16_000_000, "API_BOUND")
    return json.loads(data), hashlib.sha256(data).hexdigest()

def score(rows, truth):
    check(len(rows) == len(truth) == 56, "PAIR_COUNT")
    seen = set()
    scores = {method: Counter() for method in ("graph", "baseline")}
    for row in rows:
        key = (row["a"], row["b"])
        check(key in truth and key not in seen, "PAIR_SET")
        seen.add(key)
        for method in scores:
            guess = row[method]
            check(type(guess) is int and guess in (0, 1), "INVALID_LABEL")
            label = truth[key]
            scores[method]["TP" if guess and label else "FP" if guess else "FN" if label else "TN"] += 1
    check(seen == set(truth), "MISSING_PAIRS")
    result = {}
    for method, counts in scores.items():
        result[method] = {k: counts[k] for k in ("TP", "TN", "FP", "FN")}
        result[method]["correct"] = counts["TP"] + counts["TN"]
        result[method]["accuracy"] = result[method]["correct"] / len(truth)
    return result

def main():
    plan = json.loads(PLAN.read_bytes())
    path = ROOT / "horizon-input" / "predictions.json"
    raw = path.read_bytes()
    pred = json.loads(raw)
    check(verified(pred) and pred["schema"] == "janus.chronos.causal_horizon.predictions.r1"
          and pred["status"] == "FROZEN_UNGRADED" and pred["plan_sha256"] == digest(plan)
          and pred["experiment_sha"] == os.environ["JANUS_EXPERIMENT_SHA"]
          and pred["run_id"] == os.environ["GITHUB_RUN_ID"]
          and pred["run_attempt"] == os.environ["GITHUB_RUN_ATTEMPT"]
          and pred["training_authorized"] is False and pred["promotion_authority"] is False
          and pred["authority_delta"] == pred["model_invocations"] == pred["gradient_updates"] == 0,
          "PREDICTION_CUSTODY")
    graphraw = (ROOT / "horizon-input" / "graph.txt").read_bytes()
    check(0 < len(graphraw) <= 30_000_000 and hashlib.sha256(graphraw).hexdigest()
          == pred["graph_bytes_sha256"] and len(graphraw.splitlines()) == pred["graph_nodes"],
          "GRAPH_ARTIFACT")
    check(len(plan["runs"]) == len(pred["sources"]) == 8, "SOURCE_COUNT")
    source_audits = []
    byid = {}
    for pin, source in zip(plan["runs"], pred["sources"]):
        rid, sha, created, event = pin
        item, response_sha = api("/actions/runs/" + str(rid))
        fields = {k:item[k] for k in ("id","head_sha","created_at","event","updated_at",
                                       "run_attempt","status","conclusion","head_branch")}
        check([fields[k] for k in ("id","head_sha","created_at","event")] == pin
              and fields["status"] == "completed" and fields["conclusion"] == "success"
              and fields["run_attempt"] == 1 and fields["updated_at"] < plan["cutoff"]
              and item["head_repository"]["full_name"].lower() == REPO.lower()
              and (event != "push" or fields["head_branch"] == "main")
              and source["fields"] == fields and source["fields_sha256"] == digest(fields),
              "INDEPENDENT_SOURCE_MISMATCH")
        byid[rid] = fields
        source_audits.append(dict(fields=fields, fields_sha256=digest(fields), response_sha256=response_sha))
    truth, comparisons = {}, []
    # Query official compare only after the candidate artifact exists; never import predictor.
    for a, b in itertools.combinations(byid, 2):
        ah, bh = byid[a]["head_sha"], byid[b]["head_sha"]
        cmp, sha = api("/compare/" + ah + "..." + bh + "?per_page=1&page=1")
        status, mb = cmp["status"], cmp["merge_base_commit"]["sha"]
        check(cmp["base_commit"]["sha"] == ah and ah != bh, "COMPARE_IDENTITY")
        check((status == "ahead" and mb == ah and cmp["behind_by"] == 0 and cmp["ahead_by"] > 0)
              or (status == "behind" and mb == bh and cmp["ahead_by"] == 0 and cmp["behind_by"] > 0)
              or (status == "diverged" and mb not in (ah,bh) and cmp["ahead_by"] > 0 and cmp["behind_by"] > 0),
              "COMPARE_SEMANTICS")
        truth[(a,b)], truth[(b,a)] = int(status == "ahead"), int(status == "behind")
        comparisons.append(dict(a=a,b=b,base_sha=ah,head_sha=bh,status=status,merge_base=mb,
                                ahead_by=cmp["ahead_by"],behind_by=cmp["behind_by"],response_sha256=sha))
    for row in pred["predictions"]:
        a, b = row["a"], row["b"]
        check(row["baseline"] == int(byid[a]["created_at"] < byid[b]["created_at"]), "BASELINE_MISMATCH")
    scores = score(pred["predictions"], truth)
    # Negative integrity controls on the observed receipt, not synthetic training or exam data.
    corrupt = dict(pred, graph_nodes=pred["graph_nodes"]+1)
    check(not verified(corrupt), "TAMPER_ACCEPTED")
    try:
        score(pred["predictions"][:-1], truth)
    except ValueError:
        pass
    else:
        raise ValueError("MISSING_PAIR_ACCEPTED")
    check(0 < sum(truth.values()) < len(truth), "CLASS_SUPPORT")
    passed = scores["graph"]["correct"] == 56 and scores["graph"]["correct"] > scores["baseline"]["correct"]
    result = seal(dict(schema="janus.chronos.causal_horizon.independent_exam.r1",
        status="PASS_STRUCTURAL_REPLAY_ONLY" if passed else "HOLD_NO_VERIFIED_GAIN",
        plan_sha256=digest(plan), prediction_sha256=pred["sha256"],
        prediction_file_sha256=hashlib.sha256(raw).hexdigest(),
        graph_sha256=pred["graph_bytes_sha256"], graph_nodes=pred["graph_nodes"],
        experiment_sha=pred["experiment_sha"], run_id=pred["run_id"], run_attempt=pred["run_attempt"],
        source_audits=source_audits, comparisons=comparisons, scores=scores,
        positives=sum(truth.values()), negatives=len(truth)-sum(truth.values()),
        integrity_controls=["tampered_seal_rejected","missing_pair_rejected"],
        scope=plan["scope"], independent_method="separate runner, GitHub compare API vs temporal-address parent traversal; historical public source, not blind prospective MAAT",
        training_authorized=False,promotion_authority=False,authority_delta=0,model_invocations=0,gradient_updates=0,
        SURVIVE="UNCHANGED_NOT_RUN", MAAT="UNCHANGED_NOT_RUN", OCEAN="HOLD_RESEARCH_ONLY"))
    out = ROOT / "horizon-exam"
    out.mkdir(exist_ok=False)
    (out/"exam.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print("CAUSAL_HORIZON_EXAM", result["status"], json.dumps(scores), result["sha256"])
    if not passed:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
