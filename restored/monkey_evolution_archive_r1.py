"""DGM-inspired, data-only repair memory for the existing MonkeyPatcher.
A historical repair is evidence, never executable authority. No code loading.
"""
import base64,hashlib,json,re
from pathlib import Path
from janus_model.extensions.temporal_address import seal,verified

MAX_SOURCE_BYTES=131072
MAX_ARCHIVE_BYTES=1048576
HEX=re.compile(r"[a-f0-9]{40}")
def need(v,msg):
    if not v:raise ValueError(msg)
def blob(raw):
    return hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
def snapshot(raw,expected):
    need(type(raw) is bytes and 0<len(raw)<=MAX_SOURCE_BYTES and HEX.fullmatch(expected) and blob(raw)==expected,"SOURCE_BLOB")
    return {"git_blob":expected,"sha256":hashlib.sha256(raw).hexdigest(),"bytes":len(raw),"raw_b64":base64.b64encode(raw).decode("ascii")}
def restore_snapshot(row):
    need(type(row["bytes"]) is int and 0<row["bytes"]<=MAX_SOURCE_BYTES and isinstance(row["raw_b64"],str)
         and len(row["raw_b64"])<=4*((MAX_SOURCE_BYTES+2)//3),"SOURCE_SIZE")
    raw=base64.b64decode(row["raw_b64"],validate=True)
    need(snapshot(raw,row["git_blob"])==row,"SOURCE_INTEGRITY")
    return raw
def validate_record(row):
    need(verified(row) and row["schema"]=="janus.monkey.evolution_archive.r1"
         and row["authority"] is False and row["automatic_apply"] is False
         and row["ego_independent_verdict"] is None and row["status"]=="HISTORICAL_REPAIR_VERIFIED__NEW_APPLICATION_HOLD","ARCHIVE_SEAL")
    old=restore_snapshot(row["before"]);new=restore_snapshot(row["after"])
    need(old!=new and HEX.fullmatch(row["parent_commit"]) and HEX.fullmatch(row["repair_commit"])
         and row["parent_commit"]!=row["repair_commit"],"REPAIR_LINEAGE")
    return row
def inspect_archive(path,*,current_source=None):
    """Historical source-bound suggestion for human/EGO review only."""
    p=Path(path)
    need(p.is_file() and not p.is_symlink() and p.stat().st_size<=MAX_ARCHIVE_BYTES,"ARCHIVE_PATH")
    row=validate_record(json.loads(p.read_bytes()))
    matches= current_source is not None and type(current_source) is bytes and blob(current_source)==row["before"]["git_blob"]
    return {"archive":row["sha256"],"source_exact_match":matches,
            "status":"EXACT_HISTORICAL_ANALOG_REQUIRES_EGO_AND_FRESH_TESTS" if matches else "HISTORICAL_REFERENCE_ONLY",
            "next_gates":["EGO_INDEPENDENT_REVIEW","NEW_REAL_DEFECT_REPRODUCTION","INDEPENDENT_REGRESSION","NEXUS_PROBATION"],
            "automatic_apply":False,"authority":False}
