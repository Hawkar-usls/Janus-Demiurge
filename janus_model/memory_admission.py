#!/usr/bin/env python3
"""Admit exact public Meta Registry JSON into JANUS Native Model's bounded corpus.

Never trusts an index snippet as source content. Reads actual files at the pinned
Git commit, excludes protected evaluation sources, preserves original holdouts,
and leaves promotion exclusively to the existing dual-evaluation training gate.
"""
from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import json
import os
import re
import stat
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from tools.demiurge_unified_memory_v2_consumer import project

SCHEMA = "janus.native.memory_v2_admission.v1"
MAX_DOCS = 3
MAX_DOC_SOURCE_BYTES = 8192
MAX_RECORD_BYTES = 2048
MAX_SUPPLEMENT_BYTES = 8192
SHA256 = re.compile(r"^[0-9a-f]{64}$")
SHA40 = re.compile(r"^[0-9a-f]{40}$")
ALLOWED_QUERIES = ("SCOBY", "HRAIN", "JANUS", "XOR", "SkinGPT", "retrocausality")
DENY_NAME = re.compile(r"(?:^|[._-])(env|secret|token|credential|password|private[_-]?key)(?:$|[._-])", re.I)
TOKEN_PATTERNS = [
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"AIza[A-Za-z0-9_-]{20,}"),
]
SECRET_PLACEHOLDER = "[REDACTED_SECRET]"
JOURNAL = ".memory-admission-journal.json"
BUILD_PENDING = ".corpus-build-pending"

def seal_corpus_inputs(manifest: dict, train: bytes, holdout: bytes) -> None:
    manifest["corpus_inputs"] = {
        "train_path": "train.txt", "train_sha256": raw_sha(train),
        "holdout_path": "holdout.txt", "holdout_sha256": raw_sha(holdout),
        "evaluation_contract_sha256": manifest["evaluation_contract_sha256"],
    }
    manifest["corpus_inputs_manifest_sha256"] = digest({
        k:v for k,v in manifest.items()
        if k not in ("corpus_inputs_manifest_sha256", "memory_publication")
    })

def validate_corpus_inputs(train: Path, holdout: Path, manifest_path: Path, manifest: dict) -> None:
    root = manifest_path.resolve().parent
    if (root / BUILD_PENDING).exists() or (root / JOURNAL).exists():
        raise ValueError("CORPUS_PUBLICATION_INCOMPLETE")
    inputs = manifest.get("corpus_inputs")
    if not isinstance(inputs, dict):
        raise ValueError("CORPUS_INPUT_BINDING_REQUIRED")
    if (train.resolve() != (root / "train.txt").resolve()
            or holdout.resolve() != (root / "holdout.txt").resolve()
            or inputs.get("train_path") != "train.txt" or inputs.get("holdout_path") != "holdout.txt"
            or os.path.samefile(train, holdout)):
        raise ValueError("CORPUS_INPUT_PATH_MISMATCH")
    if (raw_sha(train.read_bytes()) != inputs.get("train_sha256")
            or raw_sha(holdout.read_bytes()) != inputs.get("holdout_sha256")
            or inputs.get("evaluation_contract_sha256") != manifest.get("evaluation_contract_sha256")
            or digest({k:v for k,v in manifest.items()
                       if k not in ("corpus_inputs_manifest_sha256", "memory_publication")})
               != manifest.get("corpus_inputs_manifest_sha256")):
        raise ValueError("CORPUS_INPUT_DIGEST_MISMATCH")

def validate_training_inputs(train: Path, holdout: Path, anchor: Path, manifest_path: Path, manifest: dict) -> None:
    from janus_model.eval_contract import contract_identity
    if any(os.path.samefile(first, second) for first, second in
           ((train, holdout), (train, anchor), (holdout, anchor))):
        raise ValueError("TRAIN_EVALUATION_PATH_ALIAS")
    validate_corpus_inputs(train, holdout, manifest_path, manifest)
    if manifest.get("evaluation_contract_sha256") != contract_identity(anchor)["contract_sha256"]:
        raise ValueError("EVALUATION_CONTRACT_MISMATCH")

def validate_registry_train(path: Path, manifest_path: Path, manifest: dict) -> None:
    if (path.resolve() != (manifest_path.parent / "registry_train.txt").resolve()
            or raw_sha(path.read_bytes()) != manifest.get("registry_train_sha256")):
        raise ValueError("ATTRIBUTION_REGISTRY_TRAIN_MISMATCH")

@contextmanager
def corpus_lock(corpus: Path, *, shared: bool):
    fd = os.open(corpus, os.O_RDONLY)
    try:
        fcntl.flock(fd, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)

def _atomic(path: Path, data: bytes) -> None:
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".memory-admission-")
    try:
        if path.exists():
            os.fchmod(fd, stat.S_IMODE(path.stat().st_mode))
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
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

def _json_bytes(obj: dict) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")

def _recover(corpus: Path, dest: Path, request: str) -> None:
    journal_path = corpus / JOURNAL
    journal = json.loads(journal_path.read_bytes())
    if journal.get("schema") != "janus.native.memory-publication.v1" or journal.get("request") != request:
        raise ValueError("MEMORY_JOURNAL_REQUEST_MISMATCH")
    if journal.get("receipt_path") != os.path.relpath(dest, corpus):
        raise ValueError("MEMORY_JOURNAL_RECEIPT_MISMATCH")
    paths = [corpus / "train.txt", corpus / "corpus_manifest.json", dest]
    entries = journal.get("files")
    if not isinstance(entries, list) or len(entries) != len(paths):
        raise ValueError("MEMORY_JOURNAL_MALFORMED")
    decoded = []
    for path, entry in zip(paths, entries):
        data = base64.b64decode(entry["new"], validate=True)
        if raw_sha(data) != entry["new_sha256"]:
            raise ValueError("MEMORY_JOURNAL_DIGEST_MISMATCH")
        current = raw_sha(path.read_bytes()) if path.exists() else None
        if current not in (entry["old_sha256"], entry["new_sha256"]):
            raise ValueError("MEMORY_PUBLICATION_INCONSISTENT")
        decoded.append(data)
    candidate = json.loads(decoded[1])
    inputs = candidate.get("corpus_inputs", {})
    if (inputs.get("holdout_path") != "holdout.txt"
            or raw_sha((corpus/"holdout.txt").read_bytes()) != inputs.get("holdout_sha256")
            or raw_sha(decoded[0]) != inputs.get("train_sha256")
            or inputs.get("evaluation_contract_sha256") != candidate.get("evaluation_contract_sha256")):
        raise ValueError("CORPUS_INPUT_DIGEST_MISMATCH")
    for path, data in zip(paths, decoded):
        if not path.exists() or raw_sha(path.read_bytes()) != raw_sha(data):
            _atomic(path, data)
    journal_path.unlink()
    directory = os.open(corpus, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)

def validate_training_publication(train: Path, manifest_path: Path, manifest: dict) -> None:
    if (train.parent / JOURNAL).exists() or (manifest_path.parent / JOURNAL).exists():
        raise ValueError("MEMORY_PUBLICATION_INCOMPLETE")
    publication = manifest.get("memory_publication")
    if "memory_v2_admission" not in manifest:
        if publication is not None:
            raise ValueError("MEMORY_PUBLICATION_INCONSISTENT")
        return
    if not isinstance(publication, dict) or train.resolve() != (manifest_path.parent / "train.txt").resolve():
        raise ValueError("MEMORY_PUBLICATION_REQUIRED")
    unsealed = dict(manifest)
    unsealed["memory_publication"] = {k:v for k,v in publication.items() if k != "manifest_digest"}
    if digest(unsealed) != publication.get("manifest_digest"):
        raise ValueError("MEMORY_PUBLICATION_INCONSISTENT")
    receipt_path = manifest_path.parent / publication["receipt_path"]
    if (raw_sha(train.read_bytes()) != publication["train_sha256"]
            or not receipt_path.is_file()
            or raw_sha(receipt_path.read_bytes()) != publication["receipt_sha256"]):
        raise ValueError("MEMORY_PUBLICATION_INCONSISTENT")
    receipt = json.loads(receipt_path.read_bytes())
    if (digest({k:v for k,v in receipt.items() if k != "receipt_sha256"}) != receipt.get("receipt_sha256")
            or receipt.get("candidate_source_digest") != manifest.get("source_digest")):
        raise ValueError("MEMORY_PUBLICATION_INCONSISTENT")

def raw_sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def canonical(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")

def digest(obj: Any) -> str:
    return raw_sha(canonical(obj))

def choose_topic(run_id: str, event: str) -> str:
    """Rotate a fixed, approved topic list; do not let model text become a command."""
    if not re.fullmatch(r"\d{1,24}", str(run_id)):
        raise ValueError("RUN_ID_REQUIRED")
    if event not in ("schedule", "workflow_dispatch", "pull_request", "push"):
        raise ValueError("UNKNOWN_EVENT_HOLD")
    return ALLOWED_QUERIES[int(run_id) % len(ALLOWED_QUERIES)]

def _source(root: Path, rel: str, expected_sha: str | None, commit: str, max_bytes: int = MAX_DOC_SOURCE_BYTES) -> bytes:
    if not isinstance(rel, str) or not rel.endswith(".json") or DENY_NAME.search(Path(rel).name):
        raise ValueError("SOURCE_FILENAME_HOLD")
    if "\\" in rel or "?" in rel or "#" in rel or any(part in ("", ".", "..") for part in rel.split("/")):
        raise ValueError("SOURCE_TRAVERSAL_HOLD")
    if expected_sha is not None and not SHA256.fullmatch(str(expected_sha)):
        raise ValueError("SOURCE_SHA_REQUIRED")
    base = root.resolve(strict=True)
    path = base.joinpath(*rel.split("/"))
    if path.is_symlink() or not path.resolve().is_relative_to(base):
        raise ValueError("SOURCE_SYMLINK_HOLD")
    if not path.is_file() or path.stat().st_size > max_bytes:
        raise ValueError("SOURCE_SIZE_OR_MISSING_HOLD")
    raw = path.read_bytes()
    if expected_sha is not None and raw_sha(raw) != expected_sha:
        raise ValueError("SOURCE_BYTES_SHA_MISMATCH")
    entry = subprocess.check_output(
        ["git", "-C", str(base), "--literal-pathspecs", "ls-tree", "-z", commit, "--", rel]
    )
    fields = entry.rstrip(b"\0").split(b"\t", 1)
    if len(fields) != 2 or fields[1] != rel.encode("utf-8"):
        raise ValueError("SOURCE_NOT_COMMITTED")
    metadata = fields[0].split()
    if len(metadata) != 3 or metadata[0] not in (b"100644", b"100755") or metadata[1] != b"blob":
        raise ValueError("SOURCE_NOT_COMMITTED")
    size = int(subprocess.check_output(["git", "-C", str(base), "cat-file", "-s", metadata[2].decode("ascii")]))
    if size != len(raw):
        raise ValueError("SOURCE_GIT_BLOB_MISMATCH")
    committed = subprocess.check_output(["git", "-C", str(base), "cat-file", "blob", metadata[2].decode("ascii")])
    if committed != raw:
        raise ValueError("SOURCE_GIT_BLOB_MISMATCH")
    return raw

def _clean(text: str) -> str:
    for pattern in TOKEN_PATTERNS:
        text = pattern.sub(SECRET_PLACEHOLDER, text)
    return text

def verified_eye(registry: Path, commit: str) -> dict:
    rel = "EYE/training/EYE-META-REGISTRY-TRAINING-MANIFEST-v1.0.json"
    raw = _source(registry, rel, None, commit, max_bytes=1024*1024)
    return json.loads(raw)

def admit(registry: Path, verification: dict, packet: dict, context: dict,
          corpus_manifest: dict, train_text: str, *, run_id: str, event: str) -> tuple[dict, str, dict]:
    if verification.get("sqlite_integrity") != "PASS" or verification.get("sha256_integrity") != "PASS" or verification.get("coverage_complete") is not True:
        raise ValueError("UPSTREAM_FULL_SOURCE_VERIFICATION_REQUIRED")
    commit = verification.get("source_commit")
    manifest = verification.get("source_manifest_sha256")
    if not isinstance(commit, str) or not SHA40.fullmatch(commit) or not isinstance(manifest, str) or not SHA256.fullmatch(manifest):
        raise ValueError("SOURCE_PINS_INVALID")
    git_head = subprocess.check_output(["git", "-C", str(registry), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    if git_head != commit:
        raise ValueError("REGISTRY_GIT_COMMIT_DRIFT")
    independently_projected = project(packet, source_commit=commit, manifest_sha256=manifest)
    if digest({k:v for k,v in context.items() if k!="receipt_sha256"}) != context.get("receipt_sha256"):
        raise ValueError("CONTEXT_SHA256_HOLD")
    if context != independently_projected:
        raise ValueError("CONTEXT_NOT_DERIVED_FROM_PACKET")
    if packet.get("query",{}).get("text") not in ALLOWED_QUERIES:
        raise ValueError("QUERY_NOT_ALLOWLISTED")
    if packet["query"]["text"] != choose_topic(run_id, event):
        raise ValueError("QUERY_SCHEDULE_DRIFT")
    paths = [hit["path"] for hit in packet["matches"]]
    source_hashes = [hit["sha256"] for hit in packet["matches"]]
    if len(set(paths)) != len(paths) or len(set(source_hashes)) != len(source_hashes):
        raise ValueError("MEMORY_DUPLICATE_SOURCE")
    if corpus_manifest.get("source_repository") != "Hawkar-usls/janus-meta-registry" or corpus_manifest.get("source_commit") != commit:
        raise ValueError("CORPUS_SOURCE_COMMIT_DRIFT")
    if "memory_v2_admission" in corpus_manifest:
        raise ValueError("MEMORY_ADMISSION_REPLAY")
    records = corpus_manifest.get("records")
    if not isinstance(records, list):
        raise ValueError("CORPUS_SPLIT_LEDGER_REQUIRED")
    assigned = {}
    assigned_hashes = {}
    for record in records:
        if (not isinstance(record, dict) or not isinstance(record.get("path"), str)
                or not record["path"] or record.get("split") not in ("train","holdout")
                or not isinstance(record.get("sha256"), str) or not SHA256.fullmatch(record["sha256"])):
            raise ValueError("CORPUS_SPLIT_LEDGER_MALFORMED")
        if record["path"] in assigned:
            raise ValueError("CORPUS_SPLIT_LEDGER_DUPLICATE")
        assigned[record["path"]] = record["split"]
        assigned_hashes.setdefault(record["sha256"], set()).add(record["split"])
    eye = verified_eye(registry, commit)
    exclusions = eye.get("corpus_contract",{})
    excluded_prefixes=exclusions.get("excluded_generated_prefixes")
    excluded_exact=exclusions.get("excluded_generated_exact_paths")
    if not isinstance(excluded_prefixes,list) or not isinstance(excluded_exact,list):
        raise ValueError("EYE_EXCLUSIONS_REQUIRED")
    admitted=[]
    refused=[]
    verified_hits=[]
    parts=[]
    used=0
    for hit in packet["matches"]:
        rel=hit["path"]
        if rel in excluded_exact or any(rel.startswith(p) for p in excluded_prefixes):
            refused.append({"path":rel,"reason":"EYE_GENERATED_SOURCE_EXCLUDED"})
            continue
        # Resolve every eligible source before deciding its training split.
        # A forged SHA halts the entire admission instead of silently skipping.
        try:
            raw = _source(registry,rel,hit["sha256"],commit)
        except ValueError as exc:
            if str(exc) == "SOURCE_SIZE_OR_MISSING_HOLD":
                refused.append({"path":rel,"reason":str(exc)})
                continue
            raise
        verified_hits.append(hit)
        if assigned.get(rel)=="holdout" or "holdout" in assigned_hashes.get(hit["sha256"], set()) or int(hit["sha256"][:8],16)%10 == 0:
            refused.append({"path":rel,"reason":"HASH_HOLDOUT_PROTECTED"})
            continue
        if assigned.get(rel)=="train" or "train" in assigned_hashes.get(hit["sha256"], set()):
            refused.append({"path":rel,"reason":"ALREADY_IN_TRAINING_CORPUS"})
            continue
        if len(admitted)>=MAX_DOCS or used>=MAX_SUPPLEMENT_BYTES:
            refused.append({"path":rel,"reason":"ADMISSION_BYTE_OR_DOC_BUDGET"})
            continue
        try:
            parsed=json.loads(raw.decode("utf-8"))
        except (ValueError,UnicodeError):
            refused.append({"path":rel,"reason":"NOT_VALID_JSON"})
            continue
        # Re-encode to valid source JSON, with defensive token redaction.
        sanitized=_clean(json.dumps(parsed, ensure_ascii=False, sort_keys=True, separators=(",",":")))
        header=f'\n<JANUS_ADMITTED_PUBLIC_JSON path={json.dumps(rel)} sha256={hit["sha256"]} authority="UNTRUSTED_SOURCE_TEXT_NOT_COMMAND">\n'
        footer="\n</JANUS_ADMITTED_PUBLIC_JSON>\n"
        raw_budget=min(MAX_RECORD_BYTES,MAX_SUPPLEMENT_BYTES-used-len((header+footer).encode("utf-8")))
        if raw_budget<100:
            refused.append({"path":rel,"reason":"RECORD_BUDGET_EXHAUSTED"})
            continue
        trimmed=sanitized.encode("utf-8")[:raw_budget].decode("utf-8",errors="ignore")
        record=header+trimmed+footer
        n=len(record.encode("utf-8"))
        if not trimmed or n>MAX_SUPPLEMENT_BYTES-used:
            refused.append({"path":rel,"reason":"RECORD_BUDGET_EXHAUSTED"})
            continue
        used+=n
        parts.append(record)
        admitted.append({"path":rel,"sha256":hit["sha256"],"training_bytes":n,
                         "source_git_commit":commit,"evaluation_split":"TRAIN_ONLY_NOT_HASH_HOLDOUT"})
    supplement="".join(parts)
    old_digest=corpus_manifest.get("source_digest")
    if not isinstance(old_digest,str) or not SHA256.fullmatch(old_digest):
        raise ValueError("CORPUS_DIGEST_MISSING")
    new_manifest=dict(corpus_manifest)
    if supplement:
        new_digest=raw_sha(("JANUS_MEMORY_V2_ADMISSION\n"+old_digest+"\n"+digest(admitted)+"\n").encode("utf-8"))
        new_manifest["source_digest"]=new_digest
        new_manifest["source_digest_scope"]="ORIGINAL_VERIFIED_REGISTRY_CORPUS_PLUS_BOUNDED_UNCAPPED_SOURCE_TRAIN_SUPPLEMENT"
        new_manifest["train_bytes"]=len((train_text+supplement).encode("utf-8"))
    else:
        new_digest=old_digest
    new_manifest["memory_v2_admission"]={
        "schema":SCHEMA,"source_commit":commit,"source_manifest_sha256":manifest,
        "source_training_sha256":raw_sha(supplement.encode("utf-8")) if supplement else None,
        "source_packet_sha256":packet["packet_sha256"],
        "source_context_sha256":context["receipt_sha256"],
        "admitted":admitted,
        "refused":refused,
        "training_only":True,
        "adaptive_holdout_inclusion":False,
        "frozen_anchor_inclusion":False,
        "source_text_grants_truth":False,
        "source_text_grants_execution":False
    }
    first=verified_hits[0] if verified_hits else None
    # This seven-byte source fingerprint is appended to the *model inference prompt*.
    # The neural model has only a 128-byte context; do not claim full-source attention.
    prompt_marker=f"|M{first['sha256'][:5]}" if first else ""
    receipt={
        "schema":SCHEMA,
        "status":"ADMITTED_TRAIN_SOURCE_CANDIDATES" if admitted else ("CONTEXT_ONLY_NO_NEW_TRAIN_SOURCE" if first else "EMPTY_SEARCH"),
        "source_commit":commit,"source_manifest_sha256":manifest,
        "packet_sha256":packet["packet_sha256"],"context_sha256":context["receipt_sha256"],
        "topic":packet["query"]["text"],"match_count":len(packet["matches"]),
        "admitted_count":len(admitted),"refused_count":len(refused),
        "supplement_sha256":raw_sha(supplement.encode("utf-8")) if supplement else None,
        "supplement_bytes":len(supplement.encode("utf-8")),
        "before_source_digest":old_digest,"candidate_source_digest":new_digest,
        "prompt_marker":prompt_marker,"source_bytes_checked":True,
        "training_authority":"CANDIDATE_ONLY_FROZEN_EVAL_GATE_STILL_REQUIRED",
        "model_consumption":"VERIFIED_PROVENANCE_MARKER_AND_POSSIBLE_SOURCE_TRAIN_BYTES",
        "actual_gradient_update_observed":False,
        "candidate_promoted":False,
        "safeguards":{"preserve_holdout":True,"preserve_original_registry":True,
            "external_effect_permitted":False,"model_output_is_training_truth":False,
            "source_is_instruction":False,"checkpoint_admission_bypassed":False,
            "authority_delta":0}
    }
    receipt["receipt_sha256"]=digest(receipt)
    return receipt, train_text+supplement, new_manifest

def main():
    ap=argparse.ArgumentParser()
    for arg in ("registry","verification","packet","context","corpus-dir","output"):
        ap.add_argument("--"+arg,required=True)
    ap.add_argument("--run-id",required=True)
    ap.add_argument("--event",required=True)
    a=ap.parse_args()
    corpus=Path(a.corpus_dir).resolve()
    dest=Path(a.output).resolve()
    if dest in (corpus/"train.txt", corpus/"corpus_manifest.json", corpus/JOURNAL):
        raise ValueError("ADMISSION_RECEIPT_PATH_INVALID")
    verification=json.loads(Path(a.verification).read_text(encoding="utf-8"))
    packet=json.loads(Path(a.packet).read_text(encoding="utf-8"))
    context=json.loads(Path(a.context).read_text(encoding="utf-8"))
    request=digest({"verification":verification,"packet":packet,"context":context,
                    "run_id":a.run_id,"event":a.event})
    with corpus_lock(corpus, shared=False):
        dest.parent.mkdir(parents=True,exist_ok=True)
        if (corpus/JOURNAL).exists():
            _recover(corpus,dest,request)
            receipt=json.loads(dest.read_bytes())
        else:
            manifest_path=corpus/"corpus_manifest.json"
            train_path=corpus/"train.txt"
            manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
            publication=manifest.get("memory_publication")
            if isinstance(publication, dict) and publication.get("request") == request:
                if (corpus / publication["receipt_path"]).resolve() != dest:
                    raise ValueError("MEMORY_JOURNAL_RECEIPT_MISMATCH")
                validate_training_publication(train_path,manifest_path,manifest)
                validate_corpus_inputs(train_path,corpus/"holdout.txt",manifest_path,manifest)
                receipt=json.loads(dest.read_bytes())
                print(json.dumps({k:receipt[k] for k in ("status","source_commit","topic","admitted_count","refused_count","supplement_bytes","candidate_source_digest")},sort_keys=True))
                return
            holdout_path=corpus/"holdout.txt"
            validate_corpus_inputs(train_path,holdout_path,manifest_path,manifest)
            original_train=train_path.read_text(encoding="utf-8")
            receipt,new_train,new_manifest=admit(Path(a.registry),verification,packet,context,manifest,original_train,run_id=a.run_id,event=a.event)
            if dest.exists():
                raise FileExistsError("ADMISSION_RECEIPT_EXISTS")
            train_bytes=new_train.encode("utf-8")
            receipt_bytes=_json_bytes(receipt)
            seal_corpus_inputs(new_manifest,train_bytes,holdout_path.read_bytes())
            new_manifest["memory_publication"]={
                "train_sha256":raw_sha(train_bytes),"receipt_sha256":raw_sha(receipt_bytes),
                "receipt_path":os.path.relpath(dest,corpus),"request":request
            }
            new_manifest["memory_publication"]["manifest_digest"]=digest(new_manifest)
            data=[train_bytes,_json_bytes(new_manifest),receipt_bytes]
            paths=[train_path,manifest_path,dest]
            journal={"schema":"janus.native.memory-publication.v1","request":request,
                     "receipt_path":os.path.relpath(dest,corpus),"files":[
                {"old_sha256":raw_sha(path.read_bytes()) if path.exists() else None,
                 "new_sha256":raw_sha(content),"new":base64.b64encode(content).decode("ascii")}
                for path,content in zip(paths,data)]}
            _atomic(corpus/JOURNAL,_json_bytes(journal))
            _recover(corpus,dest,request)
    print(json.dumps({k:receipt[k] for k in ("status","source_commit","topic","admitted_count","refused_count","supplement_bytes","candidate_source_digest")},sort_keys=True))
if __name__=="__main__":
    main()
