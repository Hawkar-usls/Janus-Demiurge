"""EGO R1.1: append-only shadow review journal for exact Git commits.
Git identity is provenance, not independent scientific verification.
"""
import argparse
import contextlib
import fcntl
import json
import math
import os
import pathlib
import re
import subprocess
import tempfile
from critic import BASELINE, EXAMS, seal, review, SHA

BASE_BLOB = "05490689e07e0d8bbc9f396816050dda0142ff13"
START = "f63c8385688391dad17b01907413b190e4348461"
MAX_RECORDS = 10000
MAX_BYTES = 16 * 1024 * 1024
MAX_BATCH = 256
REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]

def git(*args):
    env = os.environ.copy()
    env["GIT_NO_REPLACE_OBJECTS"] = "1"
    return subprocess.check_output(["git", *args], cwd=REPO_ROOT, env=env,
                                   stderr=subprocess.PIPE)

def strict_json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result
    def reject_constant(value):
        raise ValueError(f"invalid JSON number: {value}")
    # Explicit depth limit before parsing: interpreter recursion limits vary.
    # Canonical journal/receipt input is UTF-8; structural characters inside
    # quoted strings (including escaped quotes) must not count as nesting.
    if isinstance(data, (bytes, bytearray)):
        data = data.decode("utf-8-sig")
    if not isinstance(data, str):
        raise ValueError("JSON input must be UTF-8 text")
    depth = 0
    quoted = escaped = False
    for char in data:
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in "[{":
            depth += 1
            if depth > 128:
                raise ValueError("JSON nesting exceeds limit")
        elif char in "]}":
            depth -= 1
            if depth < 0:
                raise ValueError("unbalanced JSON")
    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("nonfinite JSON float")
        return number
    return json.loads(data, object_pairs_hook=pairs, parse_constant=reject_constant,
                      parse_float=finite_float)

@contextlib.contextmanager
def locked(path):
    lock_path = pathlib.Path(str(path) + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

def atomic_write(path, payload):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(name):
            os.unlink(name)

def verify_baseline(path):
    if git("hash-object", str(path)).decode().strip() != BASE_BLOB:
        raise ValueError("founding review differs from pinned Git blob")
    obj = strict_json(path.read_bytes())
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

def _validate(journal):
    required = {"schema","baseline","start","cursor","records","seal"}
    legacy = {frozenset(required), frozenset(required | {"catch_up"})}
    current = required | {"catch_up","generation","parent_seal"}
    if not isinstance(journal, dict) or (
            frozenset(journal) not in legacy and set(journal) != current):
        raise ValueError("journal schema")
    expected_schema = "janus.ego.journal.v2" if "generation" in journal else "janus.ego.journal.v1"
    if journal["schema"] != expected_schema or journal["baseline"] != BASELINE or journal["start"] != START:
        raise ValueError("baseline mismatch")
    if "generation" in journal:
        if (type(journal["generation"]) is not int or journal["generation"] < 1
                or not isinstance(journal["parent_seal"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", journal["parent_seal"])):
            raise ValueError("invalid journal lineage")
    if journal["seal"] != seal({k:v for k,v in journal.items() if k!="seal"}):
        raise ValueError("journal seal mismatch")
    prev, seen = None, set()
    if not isinstance(journal["records"], list):
        raise ValueError("invalid records")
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
    if "catch_up" in journal:
        status = journal["catch_up"]
        if (not isinstance(status, dict)
                or set(status) not in ({"target","complete"},
                                       {"target","complete","batch_size"})
                or not isinstance(status["target"], str)
                or not SHA.fullmatch(status["target"])
                or type(status["complete"]) is not bool
                or (status["complete"] and journal["cursor"] != status["target"])
                or (not status["complete"] and journal["cursor"] == status["target"])):
            raise ValueError("invalid catch-up status")
        if "batch_size" in status and (
                type(status["batch_size"]) is not int
                or not 1 <= status["batch_size"] <= MAX_BATCH):
            raise ValueError("invalid catch-up batch size")
    return seen

def validate(journal):
    try:
        return _validate(journal)
    except (KeyError, TypeError, RecursionError) as exc:
        raise ValueError("invalid journal structure") from exc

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
            data = strict_json(git("cat-file","blob",blob))
            result.append({"path":p,"blob":blob,"diagnostic":training_diagnostic(data)})
        except (ValueError,RecursionError,subprocess.CalledProcessError):
            result.append({"path":p,"status":"INVALID_OR_MISSING_UNKNOWN"})
    return result

def run(path, target, output, batch_size=MAX_BATCH, expected_seal=None):
    path, output = pathlib.Path(path), pathlib.Path(output)
    if path.is_symlink() or output.is_symlink():
        raise ValueError("journal paths must not be symlinks")
    path, output = path.resolve(), output.resolve()
    if type(batch_size) is not int or not 1 <= batch_size <= MAX_BATCH:
        raise ValueError("invalid catch-up batch size")
    if not isinstance(expected_seal, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_seal):
        raise ValueError("invalid expected journal seal")
    if path != output:
        raise ValueError("journal CAS requires in-place update")
    with locked(path):
        verify_baseline(pathlib.Path(__file__).with_name("founding_review.json"))
        if git("rev-parse","--is-shallow-repository").decode().strip() != "false":
            raise ValueError("shallow Git history; catch-up HOLD")
        if not SHA.fullmatch(target) or git("rev-parse",target+"^{commit}").decode().strip()!=target:
            raise ValueError("target is not exact commit")
        if path.exists() and path.stat().st_size > MAX_BYTES:
            raise ValueError("journal byte capacity HOLD")
        j = strict_json(path.read_bytes()) if path.exists() else empty()
        seen = validate(j)
        if j["seal"] != expected_seal:
            raise ValueError("journal compare-and-swap conflict")
        status = j.get("catch_up")
        if status and status["complete"] is False and status["target"] != target:
            raise ValueError("in-progress catch-up target is frozen")
        git("merge-base","--is-ancestor",START,j["cursor"])
        covered = git("rev-list","--reverse","--topo-order",START+".."+j["cursor"]).decode().splitlines()
        record_shas = [r["change_sha"] for r in j["records"]]
        if set(covered) != set(record_shas) or len(covered) != len(record_shas):
            raise ValueError("journal ancestry coverage mismatch")
        positions = {sha:index for index,sha in enumerate(record_shas)}
        for line in git("rev-list","--parents",START+".."+j["cursor"]).decode().splitlines():
            fields = line.split()
            child = fields[0]
            for parent in fields[1:]:
                if parent in positions and positions[parent] >= positions[child]:
                    raise ValueError("journal record order is not topological")
        for record in j["records"]:
            if record["evidence"] != git_evidence(record["change_sha"]):
                raise ValueError("journal evidence differs from Git")
        git("merge-base","--is-ancestor",j["cursor"],target)
        first_parent_history = git("rev-list","--first-parent",target).decode().splitlines()
        if j["cursor"] != target and j["cursor"] not in first_parent_history:
            raise ValueError("journal cursor is not on target first-parent history")
        if j["cursor"] == target and j.get("catch_up", {}).get("complete") is True:
            return j
        first_parent = git("rev-list","--first-parent","--reverse",
                           j["cursor"]+".."+target).decode().splitlines()
        selected_cursor = j["cursor"]
        selected = []
        for boundary in first_parent:
            closure = git("rev-list","--reverse","--topo-order",
                          j["cursor"]+".."+boundary).decode().splitlines()
            if len(closure) > batch_size:
                break
            selected_cursor, selected = boundary, closure
        if first_parent and not selected:
            raise ValueError("next ancestor-closed batch exceeds bound; catch-up HOLD")
        complete = selected_cursor == target
        if not selected and selected_cursor != target:
            raise ValueError("no forward history to target")
        if any(sha in seen for sha in selected):
            raise ValueError("replayed Git commit in catch-up range")
        result=append(j,[(sha,git_evidence(sha)) for sha in selected])
        expected = git("rev-list","--reverse","--topo-order",
                       START+".."+selected_cursor).decode().splitlines()
        result_shas = [record["change_sha"] for record in result["records"]]
        if set(expected) != set(result_shas) or len(expected) != len(result_shas):
            raise ValueError("catch-up boundary is not ancestor-closed")
        result["schema"] = "janus.ego.journal.v2"
        result["generation"] = j.get("generation", 0) + 1
        result["parent_seal"] = j["seal"]
        result["cursor"] = selected_cursor
        result["catch_up"] = {"target":target,"complete":complete}
        result["seal"] = seal({k:v for k,v in result.items() if k!="seal"})
        payload=(json.dumps(result,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n").encode()
        if len(payload)>MAX_BYTES:
            raise ValueError("journal byte capacity HOLD")
        atomic_write(output,payload)
        readback = strict_json(output.read_bytes())
        validate(readback)
        if readback["seal"] != result["seal"] or readback != result:
            raise ValueError("journal readback mismatch")
        return result

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--journal",type=pathlib.Path,required=True)
    p.add_argument("--target",required=True)
    p.add_argument("--output",type=pathlib.Path,required=True)
    p.add_argument("--batch-size",type=int,default=MAX_BATCH)
    p.add_argument("--expected-seal",required=True)
    a=p.parse_args()
    run(a.journal,a.target,a.output,a.batch_size,a.expected_seal)
