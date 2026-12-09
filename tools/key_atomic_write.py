"""KEY/NIMB immutable batch writer: one non-force Git ref transition.
No reservation, mutable queue, model admission or external provider authority.
Competing non-participating writers may still force a bounded HOLD.
"""
import base64
import hashlib
import json
import re
from urllib.parse import quote
from urllib.error import HTTPError
from tools.algorithmic_r21_queue import request
from tools.key_cat_log_daily import REPO, BRANCH

ROOT = "https://api.github.com/repos/" + REPO
REF = "/git/ref/heads/" + quote(BRANCH, safe="/")
UPDATE = "/git/refs/heads/" + quote(BRANCH, safe="/")
PATH = re.compile(r"key-history/(?:metabolism/[A-Za-z0-9_-]+\.json|genome-vault/[a-f0-9]{64}\.pt)")
SHA = re.compile(r"[a-f0-9]{40}")

def blob_id(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()

def validate(files):
    if not isinstance(files, dict) or not 1 <= len(files) <= 16:
        raise ValueError("BATCH_COUNT")
    total = 0
    for path, raw in files.items():
        if not PATH.fullmatch(path) or type(raw) is not bytes or not 1 <= len(raw) <= 750000:
            raise ValueError("PATH_OR_SIZE")
        total += len(raw)
        if path.endswith(".pt") and hashlib.sha256(raw).hexdigest() != path.rsplit("/", 1)[1][:-3]:
            raise ValueError("WEIGHT_PIN")
    if total > 3000000:
        raise ValueError("BATCH_SIZE")

def api(token, path, method="GET", body=None):
    return json.loads(request(ROOT + path, token, method, body, limit=4000000))

def checked_sha(value):
    if not isinstance(value, str) or not SHA.fullmatch(value):
        raise ValueError("GIT_SHA")
    return value

def read_exact(call, path, commit, raw):
    try:
        obj = call("/contents/" + path + "?ref=" + commit)
    except HTTPError as exc:
        if exc.code == 404:
            return False
        raise
    if (obj.get("type") != "file" or obj.get("encoding") != "base64"
            or obj.get("sha") != blob_id(raw)
            or base64.b64decode(obj["content"].replace("\n", ""), validate=True) != raw):
        raise ValueError("IMMUTABLE_CONTENT_COLLISION")
    return True

def publish(files, token, call=None):
    validate(files)
    if not token:
        raise ValueError("TOKEN_REQUIRED")
    call = call or (lambda path, method="GET", body=None: api(token, path, method, body))
    # At most four parent transitions, unchanged retry budget.
    # Blobs are immutable; only a successful non-force ref update publishes a batch.
    blobs = {}
    for attempt in range(4):
        parent = checked_sha(call(REF)["object"]["sha"])
        old_tree = checked_sha(call("/git/commits/" + parent)["tree"]["sha"])
        missing = [p for p, raw in sorted(files.items()) if not read_exact(call, p, parent, raw)]
        if not missing:
            return {"status": "ALREADY_PRESENT", "commit": parent, "files": len(files), "attempts": attempt+1}
        for path in missing:
            if path not in blobs:
                raw = files[path]
                got = checked_sha(call("/git/blobs", "POST", {"encoding": "base64", "content": base64.b64encode(raw).decode()})["sha"])
                if got != blob_id(raw):
                    raise ValueError("BLOB_PIN")
                blobs[path] = got
        tree = checked_sha(call("/git/trees", "POST", {"base_tree": old_tree, "tree": [
            {"path": p, "mode": "100644", "type": "blob", "sha": blobs[p]} for p in missing]})["sha"])
        commit = checked_sha(call("/git/commits", "POST", {"message": "KEY atomic immutable evidence batch", "tree": tree, "parents": [parent]})["sha"])
        try:
            updated = call(UPDATE, "PATCH", {"sha": commit, "force": False})
        except HTTPError as exc:
            if exc.code not in (409, 422):
                raise
            # Retry only a proven parent change, not unrelated permission/schema errors.
            if checked_sha(call(REF)["object"]["sha"]) == parent or attempt == 3:
                raise
            continue
        if checked_sha(updated["object"]["sha"]) != commit:
            raise ValueError("REF_RECEIPT")
        if not all(read_exact(call, p, commit, raw) for p, raw in files.items()):
            raise ValueError("POST_COMMIT_READBACK")
        return {"status": "PUBLISHED", "commit": commit, "files": len(files), "attempts": attempt+1}
    raise ValueError("CAS_HOLD")
