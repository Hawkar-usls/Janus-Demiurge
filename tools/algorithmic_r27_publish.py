"""DEMIURGE single writer: validate both R2.7 runtimes before atomic publication."""
import json
import os
import re
from pathlib import Path
from tools.key_cat_log_daily import canon, sha, REPO
from tools.key_atomic_write import publish

def collect(root, run, source):
    if not re.fullmatch(r"[0-9]+", run) or not re.fullmatch(r"[a-f0-9]{40}", source):
        raise ValueError("RUN_SOURCE")
    files = {}
    for runtime in ("3.11", "3.12"):
        folder = root / runtime / "atomic"
        suffix = runtime.replace(".", "-") + "-" + run
        prefix = "algorithmic-r27-"
        names = {prefix + part + "-" + suffix + ".json" for part in ("fit", "cal", "test")}
        name = prefix + suffix + ".json"
        names.add(name)
        if folder.is_symlink() or not folder.is_dir() or {p.name for p in folder.iterdir()} != names:
            raise ValueError("MISSING_OR_EXTRA_PROFILE")
        rows = []
        for part, count in (("fit", 320), ("cal", 240), ("test", 480), ("receipt", None)):
            filename = name if part == "receipt" else prefix + part + "-" + suffix + ".json"
            path = folder / filename
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 750000:
                raise ValueError("ARTIFACT_PATH")
            raw = path.read_bytes()
            doc = json.loads(raw)
            if raw != canon(doc) + b"\n" or doc.get("receipt_sha256") != sha({k:v for k,v in doc.items() if k != "receipt_sha256"}):
                raise ValueError("RECEIPT_HASH")
            if doc.get("runtime") != runtime:
                raise ValueError("RUNTIME_BINDING")
            if part != "receipt":
                if doc.get("schema") != "janus.i0.r27.profiles.v1" or doc.get("split") != part or len(doc["rows"]) != count:
                    raise ValueError("PROFILE_SCHEMA")
                rows.extend(doc["rows"])
            else:
                if (doc.get("schema") != "janus.algorithmic.r27.homeostasis.v1"
                        or doc.get("run_id") != run or doc.get("source_commit") != source
                        or doc.get("profile_sha256") != sha(rows) or doc.get("oracle_agreement") != 1040
                        or doc.get("gateway_checks") != 480 or doc.get("fit") != 320
                        or doc.get("calibration") != 240 or doc.get("holdout") != 480
                        or doc.get("home") is not False or doc.get("independent_snap") is not False
                        or doc.get("gs_delta") is not None or doc.get("provider_calls") != 0 or doc.get("paid_budget") != 0):
                    raise ValueError("EXAM_OR_AUTHORITY")
            files["key-history/metabolism/" + filename] = raw
    return files

def main():
    if os.environ.get("GITHUB_REPOSITORY") != REPO or os.environ.get("GITHUB_REF") != "refs/heads/main" or os.environ.get("GITHUB_RUN_ATTEMPT") != "1":
        raise ValueError("RUN_SCOPE")
    files = collect(Path("runtime/r27-publish"), os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_SHA"])
    receipt = publish(files, os.environ["KEY_HISTORY_WRITE_TOKEN"])
    print("ATOMIC_PUBLICATION", json.dumps(receipt, sort_keys=True))
    Path("runtime/r27-publish/PUBLICATION.json").write_text(json.dumps(receipt, sort_keys=True) + "\n")

if __name__ == "__main__":
    main()
