"""R65D reviewed reservation custody. A claim is a one-shot receipt, not promotion.
Never writes main; never retries a claim after uncertain execution.
"""
import hashlib
import json
import os
import secrets
import subprocess
from pathlib import Path
from urllib.parse import quote
from janus_model.extensions import temporal_address as t
from tools import nimb_review_admission as a
from tools import nimb_review_staging as n

SCHEMA = "janus.native.homeostasis.r65d.reservation.v2"
CLAIM = "janus.native.homeostasis.r65d.execution-claim.v1"
ROOT = Path("janus_model/state/r65d-native-homeostasis")
STATE = "janus_model/state/JANUS_MODEL_STATE.json"
CHECKPOINT = "janus_model/checkpoints/promoted.pt"
CORPUS = ("train.txt", "holdout.txt", "corpus_manifest.json")
LR = .0000075

def need(condition, reason):
    if not condition:
        raise ValueError("R65D_CONTINUATION_" + reason)

def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()

def validate_reservation(v, run, attempt, path):
    need(t.verified(v) and v.get("schema") == SCHEMA and v.get("run") == run
         and v.get("attempt") == attempt == "1" and n.ID.fullmatch(run)
         and v.get("authority") is False and v.get("promotion_authority") is False,
         "RESERVATION")
    for key in ("parent", "corpus", "native_plan_sha256", "state_sha256",
                "evaluation_contract_sha256", "r3a"):
        t.sha(v.get(key))
    need(type(v.get("slot")) is int and v["slot"] in (1, 2)
         and type(v.get("steps")) is int and
         ((v["slot"] == 1 and v["steps"] == 12) or
          (v["slot"] == 2 and v["steps"] in (6, 24)))
         and v.get("lr") == LR, "DOSE")
    if v["steps"] == 24:
        need(v.get("reason") == "R65E_NEUTRAL_ZONE_DOSE_CHALLENGE"
             and isinstance(v.get("neutral_zone"), dict), "DOSE")
    need(path == str(ROOT / v["parent"] / ("slot-" + str(v["slot"])) / "reservation.json"),
         "PATH")
    need(type(v.get("corpus_bytes")) is dict and set(v["corpus_bytes"]) == set(CORPUS), "CORPUS")
    for value in v["corpus_bytes"].values():
        t.sha(value)
    need(type(v.get("r65c_pairs")) is list and len(v["r65c_pairs"]) == 3, "EVIDENCE")
    for value in v["r65c_pairs"]:
        t.sha(value)
    return v

def equivalent(old, new):
    # The new plan and run are freshly evaluated; all other inputs (including
    # exact corpus bytes, model state, budget, evidence and decision) must match.
    ignored = {"run", "native_plan_sha256", "sha256"}
    need(t.verified(old) and t.verified(new)
         and old.get("schema") == new.get("schema") == SCHEMA
         and {k:v for k,v in old.items() if k not in ignored} ==
             {k:v for k,v in new.items() if k not in ignored}, "STALE_DOSE")
    need(n.ID.fullmatch(str(old.get("run", ""))) and
         n.ID.fullmatch(str(new.get("run", ""))) and int(new["run"]) > int(old["run"]), "RUN_ORDER")

def claim_ref(v):
    return "refs/heads/janus/nimb-claims/r65d/" + t.sha(v["parent"]) + "/slot-" + str(v["slot"])

def verify_git_reservation(row, main, path):
    v = json.loads(n.git("show", row["proposal_sha"] + ":" + path).stdout)
    validate_reservation(v, row["run"], row["attempt"], path)
    for commit in (row["source_sha"], main):
        state = n.git("show", commit + ":" + STATE).stdout
        need(sha_bytes(state) == v["state_sha256"] and
             json.loads(state)["checkpoint_sha256"] == v["parent"], "STATE")
        need(sha_bytes(n.git("show", commit + ":" + CHECKPOINT).stdout) == v["parent"], "PARENT")
    return v

def reviewed(v):
    path = str(ROOT / v["parent"] / ("slot-" + str(v["slot"])) / "reservation.json")
    validate_reservation(v, v["run"], v["attempt"], path)
    branch = a.PREFIX + "native-reservation/" + v["run"] + "-" + v["attempt"]
    prs = a.pages("pulls?state=all&head=" + quote("Hawkar-usls:" + branch, safe="") + "&base=main")
    need(len(prs) == 1, "REVIEW_PR")
    number = str(prs[0]["number"])
    row, pr, main = a.verify(number, True, dispatch=False)
    need(row["ref"] == "refs/heads/" + branch and
         json.loads(n.git("show", main + ":" + path).stdout) == v, "MAIN_RESERVATION")
    return {"pr": number, "proposal": row["proposal_sha"],
            "merge": pr["merge_commit_sha"], "main": main}

def create_claim(v, plan, review):
    validate_reservation(v,v["run"],v["attempt"],str(ROOT/v["parent"]/("slot-"+str(v["slot"]))/"reservation.json"))
    need(plan.get("parent")==v["parent"] and plan.get("corpus")==v["corpus"]
         and plan.get("attempt")=="1" and n.ID.fullmatch(str(plan.get("run","")))
         and int(plan["run"])>int(v["run"]),"EXECUTION_PLAN")
    ref = claim_ref(v)
    # No replay even after a failed run. A lost acknowledgement is a HOLD,
    # never a reason to issue a replacement claim.
    need(n.remote_head(ref) is None, "CLAIM_ALREADY_EXISTS")
    need(a.current_main() == review["main"], "MAIN_MOVED")
    record = t.seal({"schema":CLAIM, "reservation":v["sha256"],
        "reservation_run":v["run"], "run":plan["run"], "attempt":plan["attempt"],
        "parent":v["parent"], "slot":v["slot"], "corpus":v["corpus"],
        "plan_sha256":t.digest(plan), "steps":v["steps"], "lr":v["lr"],
        "review":review, "nonce":secrets.token_hex(16),
        "authority":False, "promotion_authority":False})
    # The commit has exactly the reviewed merge tree and a fixed parent.
    # Concurrent claims are siblings, so a non-force push cannot replace one.
    tree = n.out("rev-parse", review["merge"] + "^{tree}")
    commit = n.out("-c", "user.name=janus-nimb-claim",
                   "-c", "user.email=janus-nimb-claim@users.noreply.github.com",
                   "commit-tree", tree, "-p", review["merge"], "-m", t.canonical(record).decode())
    n.git("push", "origin", commit + ":" + ref)
    need(n.remote_head(ref) == commit, "CLAIM_READBACK")
    verify_claim(v, plan, {"record":record, "commit":commit}, require_fresh_main=True)
    return {"record":record, "commit":commit}

def verify_claim(v, plan, claim, require_fresh_main=False):
    record, commit = claim["record"], claim["commit"]
    need(t.verified(record) and record.get("schema") == CLAIM and
         record.get("reservation") == v["sha256"] and record.get("reservation_run") == v["run"]
         and record.get("run") == plan["run"] and record.get("attempt") == plan["attempt"] == "1"
         and record.get("parent") == v["parent"] and record.get("slot") == v["slot"]
         and record.get("corpus") == v["corpus"] and record.get("plan_sha256") == t.digest(plan)
         and record.get("steps") == v["steps"] and record.get("lr") == v["lr"]
         and record.get("authority") is False and record.get("promotion_authority") is False
         and n.SHA.fullmatch(commit), "CLAIM_BINDING")
    ref = claim_ref(v)
    need(n.remote_head(ref) == commit, "CLAIM_MOVED")
    n.git("fetch", "--no-tags", "origin", ref)
    need(n.out("rev-parse", "FETCH_HEAD") == commit and n.remote_head(ref) == commit, "CLAIM_MOVED")
    review = record["review"]
    need(n.out("rev-list", "--parents", "-n", "1", commit).split() == [commit, review["merge"]]
         and n.out("rev-parse", commit+"^{tree}") == n.out("rev-parse", review["merge"]+"^{tree}")
         and json.loads(n.out("show", "-s", "--format=%B", commit)) == record, "CLAIM_CONTENT")
    if require_fresh_main:
        need(a.current_main() == review["main"], "MAIN_MOVED")
    return record
