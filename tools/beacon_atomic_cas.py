"""BEACON R2.7A: bind one validated bundle to its exact Git parent."""
import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

from tools.beacon_external_receiver import check, validate, LINES

REF = "refs/heads/beacon-external-receiver-state"
DIR = "data/beacon-external-receiver/"
FILES = {"state.json": "state.json", "report.json": "report.json",
         "feedback-state.json": "feedback/state.json",
         "feedback-report.json": "feedback/report.json"}


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("NOT_REGULAR_FILE")
    return path.read_bytes()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def bundle(root, artifact=False):
    return {k: read(root / (v if artifact else k)) for k, v in FILES.items()}


def hashes(b):
    return {k: digest(v) for k, v in b.items()}


def verify(b):
    s, r, f, fr = [json.loads(b[k]) for k in FILES]
    check(s)
    check(f)
    if [v.get("schema") for v in (s,r,f,fr)] != [
        "janus.beacon.external.receiver.state.v1",
        "janus.beacon.external.receiver.report.v1",
        "janus.beacon.sensory.feedback.v1",
        "janus.beacon.sensory.feedback.report.v1"]:
        raise ValueError("SCHEMA")
    if (r["state_sha256"] != s["sha256"] or fr["state_sha256"] != f["sha256"]
            or fr["receiver_state_sha256"] != s["sha256"]):
        raise ValueError("ROOT_BINDING")
    records = s["records"]
    if (r["accepted"] != len(records) or fr["received_total"] != len(records)
            or f["seen"] != {k:v["mailbox_sha256"] for k,v in records.items()}):
        raise ValueError("RECORD_BINDING")
    if (any(v.get("production") is not False for v in (s,r,f,fr))
            or r.get("dispatch_authorized") is not False
            or r.get("training_authorized") is not False
            or fr.get("dispatch_authorized") is not False
            or fr.get("quality_gate") != "HOLD"
            or set(fr["lines"]) != set(LINES)
            or set(f["lines"]) != set(LINES)
            or any(v.get("admitted") is not False for v in fr["lines"].values())):
        raise ValueError("AUTHORITY")
    if r["rejected"] or r["missing_prior"]:
        raise ValueError("RECEIVER_REFUSAL")
    for k,v in records.items():
        if v.get("authority") is not False:
            raise ValueError("AUTHORITY")
        validate(v["observation"], k+".json")
    return s,f


def verify_transition(before, after):
    s0,f0 = verify(before)
    s1,f1 = verify(after)
    for k,v in s0["records"].items():
        if s1["records"].get(k) != v:
            raise ValueError("HISTORICAL_RECORD")
    for k in ("base_chain","base_checkpoint","archive_cutoff"):
        if f0[k] != f1[k]:
            raise ValueError("BASE_CHANGED")
    for k in LINES:
        for field in ("updates","prospective"):
            old = f0["lines"][k][field]
            if f1["lines"][k][field][:len(old)] != old:
                raise ValueError("FEEDBACK_HISTORY")
        ids = [x["run_id"] for x in f1["lines"][k]["updates"]]
        if len(ids) != len(set(ids)):
            raise ValueError("DUPLICATE_COMPLETION")


def context():
    return {k: os.environ.get(k,"") for k in ("GITHUB_RUN_ID","GITHUB_RUN_ATTEMPT","GITHUB_SHA")}


def manifest(repo, out):
    a = git(repo,"rev-parse","HEAD")
    before = bundle(repo / DIR)
    after = bundle(out, True)
    verify_transition(before,after)
    m = {"schema":"janus.beacon.cas.v1","parent":a,
         "before":hashes(before),"after":hashes(after),"run":context()}
    (out/"cas-manifest.json").write_text(json.dumps(m,sort_keys=True)+"\n")
    return m


def remote_head(repo):
    row = git(repo,"ls-remote","--exit-code","origin",REF).split()
    if len(row) != 2 or row[1] != REF:
        raise ValueError("REMOTE_REF")
    return row[0]


def prepare(repo,out):
    m = json.loads(read(out/"cas-manifest.json"))
    a = m["parent"]
    if (set(m) != {"schema","parent","before","after","run"}
            or m["schema"] != "janus.beacon.cas.v1" or m["run"] != context()
            or not re.fullmatch(r"[0-9a-f]{40}",a)):
        raise ValueError("MANIFEST")
    if git(repo,"rev-parse","HEAD") != a or remote_head(repo) != a:
        raise ValueError("CAS_CONFLICT")
    if git(repo,"status","--porcelain","--untracked-files=all"):
        raise ValueError("DIRTY_TREE")
    before = bundle(repo/DIR)
    after = bundle(out,True)
    if hashes(before) != m["before"] or hashes(after) != m["after"]:
        raise ValueError("BUNDLE_HASH")
    verify_transition(before,after)
    for k,v in after.items():
        target = repo/DIR/k
        if target.is_symlink():
            raise ValueError("SYMLINK")
        target.write_bytes(v)
    paths = [DIR+k for k in FILES]
    git(repo,"add","-f","--",*paths)
    changed = git(repo,"diff","--cached","--name-only").splitlines()
    if not set(changed) <= set(paths):
        raise ValueError("PATH_SCOPE")
    if not changed:
        return None
    git(repo,"-c","user.name=janus-beacon","-c",
        "user.email=41898282+github-actions[bot]@users.noreply.github.com",
        "commit","-m","Persist validated external witness evidence (atomic CAS)")
    if git(repo,"rev-list","--parents","-n","1","HEAD").split()[1:] != [a]:
        raise ValueError("PARENT_BINDING")
    return git(repo,"rev-parse","HEAD")


def publish(repo,commit):
    if commit is None:
        return
    # Non-force fast-forward only; branch must forbid rollback/delete/force push.
    # Competing descendants of the validated parent cannot both be published.
    git(repo,"push","origin",commit+":"+REF)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["manifest","persist"])
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.mode=="manifest":
        manifest(a.repo,a.out)
    else:
        publish(a.repo,prepare(a.repo,a.out))
    print("BEACON_ATOMIC_"+a.mode.upper()+"_PASS")


if __name__=="__main__":
    main()
