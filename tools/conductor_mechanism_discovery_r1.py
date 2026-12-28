"""CONDUCTOR read-only mechanism discovery and DEMI-HEAD dispatch preflight.

No arbitrary imports, shell execution, or workflow dispatch from untrusted packets.
"""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIXES = ("tools/", "janus_model/", "janus_core/")
MAX_FILES = 2000

def digest(data):
    return hashlib.sha256(data).hexdigest()

def discover(root=ROOT):
    root = Path(root).resolve()
    results = []
    paths = sorted(p for prefix in PREFIXES for p in (root / prefix).rglob("*.py"))
    if len(paths) > MAX_FILES:
        raise ValueError("INVENTORY_LIMIT")
    for path in paths:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 250000:
            continue
        data = path.read_bytes()
        try:
            tree = ast.parse(data, filename=str(path))
        except (SyntaxError, UnicodeError):
            continue
        funcs = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if funcs:
            results.append({"path": path.relative_to(root).as_posix(),
                            "sha256": digest(data), "functions": sorted(set(funcs))})
    return {"schema": "janus.conductor.mechanism_discovery.r1",
            "status": "READ_ONLY_INVENTORY", "files": results,
            "execution_authorized": False}

def preflight(signal, inventory, allowlist):
    """A signal is a request, NOT authentication. Require external trusted admission."""
    reason = "HOLD"
    match = None
    if type(signal) is not dict or set(signal) != {"schema","issuer","mechanism_id","source_sha256","signal_id"}:
        reason = "INVALID_SIGNAL"
    elif signal["schema"] != "janus.demi_head.mechanism_signal.r1" or signal["issuer"] != "DEMI-HEAD":
        reason = "WRONG_ISSUER"
    elif type(allowlist) is not dict or signal["mechanism_id"] not in allowlist:
        reason = "NOT_ALLOWLISTED"
    else:
        target = allowlist[signal["mechanism_id"]]
        if type(target) is not dict or set(target) != {"path","function","sha256"}:
            reason = "INVALID_ALLOWLIST"
        else:
            match = next((f for f in inventory.get("files", []) if f["path"] == target["path"]), None)
            if (match is None or match["sha256"] != target["sha256"]
                or target["function"] not in match["functions"]
                or signal["source_sha256"] != target["sha256"]):
                reason = "PIN_MISMATCH"
            else:
                reason = "HOLD_EXTERNAL_AUTHENTICATION_AND_AUTHORIZED_RUNNER"
    return {"schema":"janus.conductor.mechanism_preflight.r1",
            "signal_id":signal.get("signal_id") if isinstance(signal,dict) else None,
            "mechanism_id":signal.get("mechanism_id") if isinstance(signal,dict) else None,
            "status":reason, "matched_source":match["path"] if match else None,
            "execution_authorized":False,"execution_performed":False,
            "training_admission":False,"champion_change":False}

if __name__ == "__main__":
    report = discover()
    print(json.dumps({"schema":report["schema"],"status":report["status"],
                      "indexed_files":len(report["files"]),"inventory_sha256":digest(json.dumps(report,sort_keys=True).encode()),
                      "execution_authorized":False},indent=2))
