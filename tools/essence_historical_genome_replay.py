"""NIMB historical ESSENCE checkpoint replay, isolated CI checkout only.

Original identities remain immutable; no main checkout or live model is changed.
The historical snapshot must be recovered from the exact ancestor Git commit.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

HISTORY = "e229fe47c12acfc21c04413914815800d6be16a2"
WEIGHT_ORIGIN = "c98910f92395bf2c04ddb9972938777ac1fc2a23"
WEIGHT = "janus_model/checkpoints/promoted.pt"
STATE = "janus_model/state/JANUS_MODEL_STATE.json"
WEIGHT_SHA = "fc767adb812ac3bea54c44cbccfa9680941f95e2c8a77120559b41da044d9463"
PINS = {
    WEIGHT: "88cad884b437dd0ab655d913b1c83d6a6d669735",
    STATE: "7ac1aba026c21bbb95e7023de5eee0e31a4f78ff",
    "janus_model/model.py": "11e359e89d3946895b2e0d6817c54253f09dfed1",
    "janus_model/eval/JANUS_ANCHOR_EVAL-v1.txt": "63633267137d0130db3c3cde045f91fef895b38f",
    "research/essence/v16/frozen_probes.json": "86f1d41aee5b3bffa488ee7ff523f0a62bca1873",
}

def blob(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()

def verify_pair(weight, state):
    if blob(weight) != PINS[WEIGHT] or hashlib.sha256(weight).hexdigest() != WEIGHT_SHA:
        raise ValueError("HISTORICAL_WEIGHT_IDENTITY")
    if blob(state) != PINS[STATE]:
        raise ValueError("HISTORICAL_STATE_IDENTITY")
    doc = json.loads(state)
    if doc.get("checkpoint_sha256") != WEIGHT_SHA:
        raise ValueError("HISTORICAL_PAIR_CONFLICT")
    return doc

def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], timeout=60)

def safe_file(root, relative):
    path = root / relative
    if not path.is_file() or path.is_symlink() or root not in path.resolve().parents:
        raise ValueError("UNSAFE_REPLAY_PATH")
    return path

def stage(root):
    root = root.resolve()
    # A dedicated nested Actions checkout only; no arbitrary working copy.
    if (os.environ.get("GITHUB_ACTIONS") != "true"
            or os.environ.get("GITHUB_REPOSITORY") != "Hawkar-usls/Janus-Demiurge"
            or root != (Path(os.environ["GITHUB_WORKSPACE"]) / "historical-replay").resolve()
            or Path(os.environ["GITHUB_WORKSPACE"]) == root):
        raise ValueError("ISOLATED_CI_CHECKOUT_REQUIRED")
    before = {p: hashlib.sha256(safe_file(root,p).read_bytes()).hexdigest() for p in (WEIGHT,STATE)}
    # The source checkout is isolated and cannot push (read-only token).
    # Fetch only the exact historical commit if absent, no floating ref lookup.
    git(root, "fetch", "--no-tags", "--depth=1", "origin", HISTORY)
    if git(root, "rev-parse", "FETCH_HEAD").decode().strip() != HISTORY:
        raise ValueError("HISTORICAL_COMMIT_IDENTITY")
    old = {p: git(root, "show", HISTORY + ":" + p) for p in (WEIGHT,STATE)}
    doc = verify_pair(old[WEIGHT], old[STATE])
    for p in PINS.keys() - {WEIGHT,STATE}:
        if blob(safe_file(root,p).read_bytes()) != PINS[p]:
            raise ValueError("REPLAY_SOURCE_MISMATCH:" + p)
    for p, raw in old.items():
        target = safe_file(root,p)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
            temp.write(raw)
            temp_name = temp.name
        os.replace(temp_name,target)
    verify_pair(safe_file(root,WEIGHT).read_bytes(),safe_file(root,STATE).read_bytes())
    receipt = {"schema":"janus.nimb.historical_genome_replay.v1",
               "historical_commit":HISTORY,"weight_origin_commit":WEIGHT_ORIGIN,
               "source_commit":git(root,"rev-parse","HEAD").decode().strip(),
               "historical_checkpoint_sha256":WEIGHT_SHA,
               "historical_state_git_blob":PINS[STATE],
               "pinned_blobs":PINS,"original_checkout_sha256":before,
               "attempt_count":doc["attempt_count"],"production_authority":False,
               "model_training":False,"independent_snap":False,"gs_delta":None,
               "status":"HISTORICAL_PAIR_VERIFIED_IN_DISPOSABLE_CHECKOUT"}
    out=root/"runtime"/"genome_identity"
    out.mkdir(parents=True,exist_ok=True)
    (out/"receipt.json").write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n")
    print("GENOME_IDENTITY",json.dumps(receipt,sort_keys=True))

if __name__ == "__main__":
    stage(Path.cwd())
