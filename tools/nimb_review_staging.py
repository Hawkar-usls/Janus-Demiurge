"""NIMB review staging: durable evidence proposal, never main admission."""
import argparse
import json
import os
import re
import subprocess

REPO = "Hawkar-usls/Janus-Demiurge"
SCOPES = {
    "conductor": ("demiurge/conductor/runs/", "demiurge/conductor/state/"),
    "native-witness": ("janus_model/state/counterfactual-r311i/observations/",
                       "janus_model/state/counterfactual-r311i/maturation/"),
}
SHA = re.compile(r"[0-9a-f]{40}\Z")
ID = re.compile(r"[1-9][0-9]{0,19}\Z")

def git(*args, check=True):
    p = subprocess.run(["git", *args], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, timeout=90)
    if check and p.returncode:
        raise RuntimeError("NIMB_REVIEW_GIT_HOLD:" + args[0])
    return p

def out(*args):
    return git(*args).stdout.decode("utf-8").strip()

def remote_head(ref):
    p = git("ls-remote", "--exit-code", "origin", ref, check=False)
    if p.returncode == 2:
        return None
    if p.returncode:
        raise RuntimeError("NIMB_REVIEW_REMOTE_UNKNOWN")
    rows = p.stdout.decode("ascii").splitlines()
    if len(rows) != 1:
        raise RuntimeError("NIMB_REVIEW_REMOTE_AMBIGUOUS")
    value, name = rows[0].split("\t")
    if name != ref or not SHA.fullmatch(value):
        raise RuntimeError("NIMB_REVIEW_REMOTE_INVALID")
    return value

def validate_candidate(lane, base, candidate, run, attempt):
    if lane not in SCOPES or not all(SHA.fullmatch(v) for v in (base, candidate)):
        raise ValueError("INVALID_REVIEW_IDENTITY")
    if not ID.fullmatch(run) or not ID.fullmatch(attempt):
        raise ValueError("INVALID_REVIEW_RUN")
    parents = out("rev-list", "--parents", "-n", "1", candidate).split()
    if parents != [candidate, base]:
        raise RuntimeError("NIMB_REVIEW_PARENT_MISMATCH")
    raw = git("diff-tree", "--no-commit-id", "--name-status", "--no-renames",
              "-r", "-z", base, candidate).stdout.split(b"\0")
    if raw[-1] != b"" or len(raw) < 3 or (len(raw)-1)%2:
        raise RuntimeError("NIMB_REVIEW_EMPTY_OR_INVALID")
    for kind, item in zip(raw[0:-1:2], raw[1:-1:2]):
        path = item.decode("utf-8")
        if kind not in (b"A", b"M") or not path.startswith(SCOPES[lane]):
            raise RuntimeError("NIMB_REVIEW_SCOPE_HOLD")
        if lane == "native-witness":
            if kind != b"A":
                raise RuntimeError("NIMB_REVIEW_IMMUTABLE_WITNESS")
            obs = f"janus_model/state/counterfactual-r311i/observations/{run}/{attempt}/"
            if path.startswith(SCOPES[lane][0]) and not path.startswith(obs):
                raise RuntimeError("NIMB_REVIEW_WRONG_ATTEMPT")
        entry = git("ls-tree", candidate, "--", path).stdout
        if not entry.startswith(b"100644 blob "):
            raise RuntimeError("NIMB_REVIEW_UNSAFE_MODE")
    return out("rev-parse", candidate + "^{tree}")

def stage(lane, base, candidate, run, attempt):
    tree = validate_candidate(lane, base, candidate, run, attempt)
    ref = f"refs/heads/janus/nimb-review/{lane}/{run}-{attempt}"
    before = remote_head(ref)
    if before is None:
        # A per-run/attempt ref is create-only. Never force, rebase, retry, or
        # publish to main. Concurrent sibling proposals cannot overwrite it.
        git("push", "origin", candidate + ":" + ref, check=False)
    seen = remote_head(ref)
    if seen is None:
        raise RuntimeError("NIMB_REVIEW_NOT_DURABLE")
    git("fetch", "--no-tags", "origin", ref)
    confirmed = out("rev-parse", "FETCH_HEAD")
    if confirmed != seen or remote_head(ref) != seen:
        raise RuntimeError("NIMB_REVIEW_REF_CHANGED")
    # Readback accepts only the exact persisted parent and tree, so recovery
    # after an ambiguous acknowledgement is safe even if commit time differs.
    if validate_candidate(lane, base, seen, run, attempt) != tree:
        raise RuntimeError("NIMB_REVIEW_IMMUTABLE_CONFLICT")
    return {"status": "HOLD_PENDING_REVIEW", "lane": lane, "run": run,
            "attempt": attempt, "source_sha": base, "proposal_sha": seen,
            "tree_sha": tree, "ref": ref, "main_admitted": False,
            "promotion_authority": False}

def cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("lane", choices=SCOPES)
    parser.add_argument("base")
    parser.add_argument("candidate")
    args = parser.parse_args()
    if (os.environ.get("GITHUB_REPOSITORY") != REPO or
            os.environ.get("GITHUB_REF") != "refs/heads/main" or
            os.environ.get("GITHUB_EVENT_NAME") in (None, "pull_request", "pull_request_target")):
        raise SystemExit("NIMB_REVIEW_SOURCE_DENIED")
    record = stage(args.lane, args.base, args.candidate, os.environ["GITHUB_RUN_ID"],
                   os.environ["GITHUB_RUN_ATTEMPT"])
    print("NIMB_REVIEW_RECEIPT " + json.dumps(record, sort_keys=True))
    print("NIMB_REVIEW_URL https://github.com/" + REPO + "/compare/main..." +
          record["ref"].removeprefix("refs/heads/"))
    # The state is durable but not yet authoritative. Downstream consumers
    # must not mistake staging for main readback or release the next relay.
    raise SystemExit(3)

if __name__ == "__main__":
    cli()
