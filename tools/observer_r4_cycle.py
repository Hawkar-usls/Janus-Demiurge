"""Read-only bridge from a frozen forecast to the next disjoint R4 block."""
import hashlib
import json
import os
from pathlib import Path
import sys


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def need(ok):
    if not ok:
        raise ValueError("R4_HANDOFF_HOLD")


def checked(path):
    item = json.loads(Path(path).read_bytes())
    need(item["sha256"] == digest({k:v for k,v in item.items() if k != "sha256"}))
    return item


def emit(**items):
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        for k,v in items.items():
            print(k+"="+str(v), file=output)


def validate(previous, expected, block, cfg):
    policy = checked(previous/"policy.json")
    source = checked(previous/"source.json")
    forecast = checked(previous/"predictions.json")
    need(policy["sha256"] == forecast["policy_sha256"] == expected)
    need(policy["block"] == source["block"] == block-1)
    need(policy["checkpoint"] == cfg["checkpoint"] and source["archive_sha256"] == cfg["archive"])
    need(policy["source_sha256"] == source["sha256"])
    need(source["test_segments"] == [20*(block-2)+1, 20*(block-1)])
    need(source["roles"]["test"] == [6,7,8] and policy["training_authorized"] is False
         and policy["promotion_allowed"] is False and not (previous/"answers.json").exists())
    return policy["sha256"]


def main():
    cfg = json.loads(Path("tools/observer_r4_intake.json").read_bytes())
    env = os.environ
    mode = sys.argv[1]
    if mode == "intake" and json.loads(Path(env["GITHUB_EVENT_PATH"]).read_bytes()).get("before") != cfg["parent"]:
        return
    need(hashlib.sha256(Path("tools/observer_r4_evidence.py").read_bytes()).hexdigest() == cfg["implementation"])
    need(hashlib.sha256(Path("janus_model/checkpoints/promoted.pt").read_bytes()).hexdigest() == cfg["checkpoint"])
    if mode == "intake":
        # Single-use intake. Main's existing controller serializes this job.
        # A schedule, rerun, unrelated push or changed parent cannot replay it.
        if (env["GITHUB_EVENT_NAME"] == "push" and env["GITHUB_RUN_ATTEMPT"] == "1"
                and env["GITHUB_REF"] == "refs/heads/main"
                and env["GITHUB_REPOSITORY"] == "Hawkar-usls/Janus-Demiurge"
                and json.loads(Path(env["GITHUB_EVENT_PATH"]).read_bytes())["before"] == cfg["parent"]):
            d = checked("runtime/generation-controller/decision.json")
            need(d["champion_sha256"] == cfg["checkpoint"] and d["production_authority"] is False)
            emit(prior=cfg["policy"], origin=cfg["run"])
        return
    block = int(env["R4_BLOCK"])
    need(block in (2,3))
    if mode == "previous":
        expected = cfg["policy"] if block == 2 else env["R4_PREVIOUS"]
        validate(Path("previous"), expected, block, cfg)
        if env["GITHUB_EVENT_NAME"] == "pull_request":
            try:
                validate(Path("previous"), expected, 3, cfg)
            except ValueError:
                return
            raise ValueError("REPLAY_ACCEPTED")
        need(expected == env["R4_PREVIOUS"])
    elif mode == "finish":
        root = Path("runtime/revision")
        result = checked(root/"report.json")
        policy = checked(root/"policy.json")
        source = checked(root/"source.json")
        pred = checked(root/"predictions.json")
        need(result["tested"] == env["GITHUB_SHA"] and result["run"] == env["GITHUB_RUN_ID"])
        need(result["block"] == policy["block"] == source["block"] == block)
        need(result["policy_sha256"] == policy["sha256"] == pred["policy_sha256"])
        need(result["source_sha256"] == source["sha256"] == policy["source_sha256"])
        need(source["prior"] == env["R4_PREVIOUS"] and result["gradient_updates"] == 0)
        need(source["test_segments"] == [20*(block-1)+1, 20*block])
        old = checked("previous/predictions.json")
        def ids(rows):
            return {s["input_sha256"] for row in rows for s in row["trace"]}
        need(not ids(old["rows"]).intersection(ids(pred["rows"])))
        need(len(ids(pred["rows"])) == result["predicted"]*5)
        emit(policy=policy["sha256"])
    else:
        raise ValueError("UNKNOWN_PHASE")


if __name__ == "__main__":
    main()
