"""EGO R1.1: append-only shadow review journal for exact Git commits.
Git identity is provenance, not independent scientific verification.
"""
import argparse
import json
import math
import pathlib
import subprocess
from critic import BASELINE, EXAMS, seal, review, SHA

BASE_BLOB = "05490689e07e0d8bbc9f396816050dda0142ff13"
START = "f63c8385688391dad17b01907413b190e4348461"
MAX_RECORDS = 10000
MAX_BYTES = 16 * 1024 * 1024

def git(*args):
    return subprocess.check_output(["git", *args], stderr=subprocess.PIPE)

def verify_baseline(path):
    if git("hash-object", str(path)).decode().strip() != BASE_BLOB:
        raise ValueError("founding review differs from pinned Git blob")
    obj = json.loads(path.read_bytes())
    if obj["id"] != "EGO" or obj["baseline"]["overall"] != 3.6:
        raise ValueError("baseline schema mismatch")

def training_diagnostic(receipt):
    if not isinstance(receipt, dict):
        raise ValueError("receipt must be object")
    out = {"status": "REPORTED_ONLY", "independent": False,
           "training_status": receipt.get("status"), "metrics": {}}
    for name, before, after in (
        ("adaptive", "incumbent_eval_loss", "candidate_eval_loss"),
        ("anchor", "incumbent_anchor_eval_loss", "candidate_anchor_eval_loss")):
        a,b = receipt.get(before),receipt.get(after)
        if (type(a) not in (int,float) or type(b) not in (int,float)
                or not math.isfinite(a) or not math.isfinite(b) or a <= 0 or b < 0):
            out["metrics"][name] = {"verdict":"UNKNOWN"}
        else:
            out["metrics"][name] = {"before":a,"after":b,
                "delta":b-a,"verdict":"REPORTED_REGRESSION" if b>a else "REPORTED_NONINCREASE"}
    return out

def make_record(sha, previous, evidence):
    if not isinstance(evidence, list):
        raise ValueError("invalid evidence list")
    base = review(sha, {}, previous["shadow"] if previous else None)
    r = {"change_sha":sha, "shadow":base, "baseline_blob":BASE_BLOB,
         "parent":previous["digest"] if previous else None, "evidence":evidence,
         "independent_verdict":"UNKNOWN", "new_score":None, "ego_tears":"LOCKED"}
    r["digest"] = seal(r)
    return r

def validate(journal):
    if set(journal) != {"schema","baseline","start","cursor","records","seal"}:
        raise ValueError("journal schema")
    if journal["schema"] != "janus.ego.journal.v1" or journal["baseline"] != BASELINE or journal["start"] != START:
        raise ValueError("baseline mismatch")
    if journal["seal"] != seal({k:v for k,v in journal.items() if k!="seal"}):
        raise ValueError("journal seal mismatch")
    prev, seen = None, set()
    if len(journal["records"]) > MAX_RECORDS:
        raise ValueError("capacity")
    for r in journal["records"]:
        sha = r["change_sha"]
        if sha in seen or sha == START or r != make_record(sha,prev,r["evidence"]):
            raise ValueError("replay or record mismatch")
        seen.add(sha)
        prev = r
    if journal["cursor"] != (prev["change_sha"] if prev else START):
        raise ValueError("cursor mismatch")
    return seen

def append(journal, items):
    seen = validate(journal)
    records = list(journal["records"])
    for sha,evidence in items:
        if sha in seen or sha == START:
            raise ValueError("replayed change")
        if len(records) >= MAX_RECORDS:
            raise ValueError("capacity HOLD; no deletion")
        records.append(make_record(sha,records[-1] if records else None,evidence))
        seen.add(sha)
    result = {"schema":"janus.ego.journal.v1","baseline":BASELINE,"start":START,
              "cursor":records[-1]["change_sha"] if records else START,"records":records}
    result["seal"] = seal(result)
    return result

def empty():
    j = {"schema":"janus.ego.journal.v1","baseline":BASELINE,"start":START,
         "cursor":START,"records":[]}
    j["seal"] = seal(j)
    return j

def git_evidence(sha):
    # Only newly added/modified training receipts, never execute their content.
    paths = git("diff-tree","--root","-m","--no-commit-id","--name-only",
                "--diff-filter=AM","-r","-z",sha).decode().split("\0")
    result = []
    for p in sorted(set(paths)):
        if not p.startswith("janus_model/receipts/training-") or not p.endswith(".json"):
            continue
        try:
            blob = git("rev-parse",sha+":"+p).decode().strip()
            size = int(git("cat-file","-s",blob))
            if size > 262144:
                result.append({"path":p,"blob":blob,"status":"OVERSIZE_UNKNOWN"})
                continue
            data = json.loads(git("cat-file","blob",blob))
            result.append({"path":p,"blob":blob,"diagnostic":training_diagnostic(data)})
        except (ValueError,subprocess.CalledProcessError):
            result.append({"path":p,"status":"INVALID_OR_MISSING_UNKNOWN"})
    return result

def run(path, target, output):
    verify_baseline(pathlib.Path(__file__).with_name("founding_review.json"))
    if not SHA.fullmatch(target) or git("rev-parse",target+"^{commit}").decode().strip()!=target:
        raise ValueError("target is not exact commit")
    if path.exists() and path.stat().st_size > MAX_BYTES:
        raise ValueError("journal byte capacity HOLD")
    j = json.loads(path.read_bytes()) if path.exists() else empty()
    seen = validate(j)
    # First-parent main states; include every newly reachable constituent commit.
    # Cursor is the last fully observed main state, not a partial batch.
    git("merge-base","--is-ancestor",j["cursor"],target)
    commits = git("rev-list","--reverse","--topo-order",j["cursor"]+".."+target).decode().splitlines()
    if len(commits)>256:
        raise ValueError("backlog >256; bounded manual catch-up required")
    if commits and commits[-1]!=target:
        raise ValueError("target ordering mismatch")
    result=append(j,[(s,git_evidence(s)) for s in commits if s not in seen])
    if result["cursor"] != target:
        raise ValueError("cursor not target")
    payload=(json.dumps(result,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n").encode()
    if len(payload)>MAX_BYTES:
        raise ValueError("journal byte capacity HOLD")
    output.write_bytes(payload)

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--journal",type=pathlib.Path,required=True)
    p.add_argument("--target",required=True)
    p.add_argument("--output",type=pathlib.Path,required=True)
    a=p.parse_args()
    run(a.journal,a.target,a.output)
