"""NIMB review staging: durable evidence proposal, never main admission."""
import argparse
import json
import os
import re
import subprocess

REPO = "Hawkar-usls/Janus-Demiurge"
SCOPES = {
    "survive-r7-plan": ("demiurge/conductor/state/SURVIVE_FRESH_PAIRED_R7/",),
    "native-observability": ("janus_model/state/JANUS_WEIGHT_TELEMETRY.json",
                             "janus_model/state/JANUS_LATEST_DECISION.json",
                             "janus_model/outbox/patch-proposals/"),
    "rex-needs": ("rex/need_proposals/generated/", "rex/need_admissions/",
                  "rex/desires/approved/", "rex/need_gate_observations/"),
    "research-spine": (
        "janus_model/state/JANUS_RESEARCH_SPINE.json",
        "janus_model/state/JANUS_ORG_SURFACE.json",
        "janus_model/state/JANUS_WIKIPEDIA_TRUNK.json",
        "janus_model/state/JANUS_SEMANTIC_SYNTHESIS_CONTEXT.json",
        "janus_model/extensions/RESEARCH_SPINE_WAKE.json"),
    "outcome-learning": ("janus_model/state/JANUS_VERIFIED_OUTCOME_MEMORY.json",),
    "rex-lifecycle": ("rex/lifecycle_runs/",),
    "conductor": ("demiurge/conductor/runs/", "demiurge/conductor/state/"),
    "native-witness": ("janus_model/state/counterfactual-r311i/observations/",
                       "janus_model/state/counterfactual-r311i/maturation/"),
    "survive-retry": tuple("demiurge/conductor/state/" + name + "/" for name in (
        "SURVIVE_PARENT_REPLAY_R1", "SURVIVE_ADAPTIVE_PLASTICITY_R2",
        "SURVIVE_ADAMW_LAYER_R3", "SURVIVE_HOMEOSTASIS_R4",
        "SURVIVE_GENERALIZATION_R5", "SURVIVE_PROTECTION_CUSTODY_R6",
        "SURVIVE_ADAPTIVE_META_R6", "SURVIVE_SELECTIVE_META_R6B",
        "SURVIVE_FIXED_META_CONTROL_R6B")),
    "yo-custody": ("janus_model/state/population-yo-r1/",),
    "organic-attestation": ("janus_model/state/organic-continuity/attestations/",),
    "native-r65g": ("janus_model/state/r65g-native-selective/",),
    "native-r65c": ("janus_model/state/r65c-protected-exploration/",),
    "native-reservation": ("janus_model/state/r65d-native-homeostasis/",),
    "native-training": (
        "janus_model/checkpoints/promoted.pt",
        "janus_model/state/JANUS_MODEL_STATE.json",
        "janus_model/state/LAST_CORPUS_MANIFEST.json",
        "janus_model/receipts/training-",
        "janus_model/state/organic-continuity/",
        "janus_model/state/r65d-native-homeostasis/",
        "janus_model/state/TEMPORAL_ALLOCATION_R32.json"),
    "native-reflection": ("janus_model/state/JANUS_LATEST_DECISION.json",
                          "janus_model/outbox/"),
    "native-akinator": ("janus_model/state/temporal-akinator-r32/",),
    "survive-r8-plan": ("demiurge/conductor/state/SURVIVE_FRESH_PAIRED_R8/",),
    "survive-comparison": ("demiurge/conductor/state/",),
}
AGENTS = ("SCOUT_DEMIHEAD_08", "SCOUT_INAIHR_03")
ARMS = ("FIXED", "ADAPTIVE", "PARETO")
for agent in AGENTS:
    for arm in ARMS:
        SCOPES[f"survive-worker-{agent}-{arm}"] = ("demiurge/conductor/state/",)

MESH_ROOT = r"demiurge/conductor/state/(?:SURVIVE_PARETO_R6C|SURVIVE_FRESH_PAIRED_R7|SURVIVE_FRESH_PAIRED_R8)/[a-f0-9]{64}/[a-f0-9]{64}/"
IMMUTABLE_LANES = {"rex-lifecycle", "native-witness", "organic-attestation", "native-reservation",
                   "native-r65g", "native-r65c", "native-akinator",
                   "survive-r7-plan", "survive-r8-plan", "survive-comparison"}

def allowed_path(lane, path, run, attempt):
    if not any(path.startswith(p) if p.endswith("/") else
               (path == p or (p.endswith("-") and path.startswith(p)))
               for p in SCOPES[lane]):
        return False
    if lane == "survive-r7-plan":
        return re.fullmatch(r"demiurge/conductor/state/SURVIVE_FRESH_PAIRED_R7/[a-f0-9]{64}/[a-f0-9]{64}/plan\.json", path) is not None
    if lane == "native-observability":
        return (path in SCOPES[lane][:2] or
                re.fullmatch(r"janus_model/outbox/patch-proposals/jpatch-jnd-[A-Za-z0-9_-]+\.json", path) is not None)
    if lane == "rex-needs":
        return re.fullmatch(r"rex/(?:need_proposals/generated|need_admissions|desires/approved)/need_[a-f0-9]{16}\.json|rex/need_gate_observations/REX-STALE-[a-f0-9]{20}\.json", path) is not None
    if lane == "rex-lifecycle":
        return re.fullmatch(r"rex/lifecycle_runs/[a-z][a-z0-9_]{1,63}/[a-f0-9]{24}\.json", path) is not None
    if lane == "native-training" and path.startswith("janus_model/receipts/training-"):
        return path == f"janus_model/receipts/training-{run}.json"
    if lane == "native-reflection":
        return (path == "janus_model/state/JANUS_LATEST_DECISION.json" or
                re.fullmatch(r"janus_model/outbox/(?:reflection-[^/]+|decisions/decision-[^/]+|patch-proposals/jpatch-[^/]+)\.json", path) is not None)
    if lane == "native-reservation":
        return re.fullmatch(r"janus_model/state/r65d-native-homeostasis/[a-f0-9]{64}/slot-[12]/reservation\.json", path) is not None
    if lane == "native-r65g":
        return re.fullmatch(r"janus_model/state/r65g-native-selective/[a-f0-9]{64}/[a-f0-9]{64}/.+", path) is not None
    if lane == "native-r65c":
        return re.fullmatch(r"janus_model/state/r65c-protected-exploration/[a-f0-9]{64}/.+", path) is not None
    if lane == "native-akinator":
        return path == f"janus_model/state/temporal-akinator-r32/{run}-{attempt}.json"
    if lane == "organic-attestation":
        return path.endswith(".json")
    if lane == "survive-r8-plan":
        return re.fullmatch(r"demiurge/conductor/state/SURVIVE_FRESH_PAIRED_R8/[a-f0-9]{64}/[a-f0-9]{64}/plan\.json", path) is not None
    if lane == "survive-comparison":
        return re.fullmatch(MESH_ROOT + r"comparison/.+", path) is not None
    if lane.startswith("survive-worker-"):
        worker = lane.removeprefix("survive-worker-")
        return re.fullmatch(MESH_ROOT + "workers/" + re.escape(worker) + r"/.+", path) is not None
    return True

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
        if kind not in (b"A", b"M") or not allowed_path(lane, path, run, attempt):
            raise RuntimeError("NIMB_REVIEW_SCOPE_HOLD")
        if (lane in IMMUTABLE_LANES or lane.startswith("survive-worker-") or
                (lane in ("native-reflection", "native-observability") and path.startswith("janus_model/outbox/"))) and kind != b"A":
            raise RuntimeError("NIMB_REVIEW_IMMUTABLE_WITNESS")
        if lane == "native-witness":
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
        # A per-run/attempt ref is create-only. An empty lease rejects any existing ref; never rebase, retry, or
        # publish to main. Concurrent sibling proposals cannot overwrite it.
        git("push", "--force-with-lease=" + ref + ":", "origin", candidate + ":" + ref, check=False)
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
