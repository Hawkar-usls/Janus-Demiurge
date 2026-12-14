"""Historical public MonkeyPatcher ABI; reviewed R2 and quarantined legacy memory.

Preserve history for RIVER/LINEAGE review, not patch authority. Never write the
old file, run a legacy patch, or restore unverified counters into the selector.
"""
import base64
import copy
import hashlib
import json
from pathlib import Path
from restored.monkey_patcher_r2_reviewed import (
    MonkeyPatcher as _Reviewed, BasePatch, OptimizeLoopPatch, CacheResultsPatch,
    ReduceComplexityPatch, PATCH_HISTORY_FILE, TEST_TIMEOUT, MAX_PATCH_TRIALS,
)

SCHEMA = "janus.monkey_patcher.legacy_custody.v1"
MAX_HISTORY_BYTES = 1024 * 1024
MAX_EVIDENCE_BYTES = 2 * MAX_HISTORY_BYTES
MAX_RECORDS = 32

def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")

def _strict_object(raw):
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError("DUPLICATE_KEY")
            result[k] = v
        return result
    def bad_constant(value):
        raise ValueError("NONFINITE_JSON")
    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=bad_constant)
    if not isinstance(value, dict):
        raise ValueError("HISTORY_NOT_OBJECT")
    return value

class MonkeyPatcher(_Reviewed):
    @staticmethod
    def inspect_evolution_archive(path, *, current_source=None):
        from restored.monkey_evolution_archive_r1 import inspect_archive
        return inspect_archive(path, current_source=current_source)

    def __init__(self, integrator, world=None, memory=None):
        super().__init__(integrator, world, memory)
        self.legacy_evidence = {}
        self.legacy_history_status = "MISSING"
        path = Path(PATCH_HISTORY_FILE)
        try:
            if path.is_symlink() or path.parent.is_symlink():
                self.legacy_history_status = "HOLD_SYMLINK"
                return
            if not path.exists():
                return
            if not path.is_file():
                self.legacy_history_status = "HOLD_NOT_REGULAR"
                return
            with path.open("rb") as f:
                raw = f.read(MAX_HISTORY_BYTES + 1)
            if len(raw) > MAX_HISTORY_BYTES:
                self.legacy_history_status = "HOLD_SIZE"
                return
            _strict_object(raw)
            self._remember(raw, "legacy_file")
            self.legacy_history_status = "QUARANTINED_NOT_ADMITTED"
        except (OSError, ValueError, UnicodeError, RecursionError):
            self.legacy_history_status = "HOLD_INVALID_OR_UNREADABLE"

    def _remember(self, raw, origin):
        if len(raw) > MAX_HISTORY_BYTES:
            raise ValueError("LEGACY_EVIDENCE_SIZE")
        _strict_object(raw)
        digest = hashlib.sha256(raw).hexdigest()
        if digest in self.legacy_evidence:
            return
        total = sum(r["bytes"] for r in self.legacy_evidence.values())
        if len(self.legacy_evidence) >= MAX_RECORDS or total + len(raw) > MAX_EVIDENCE_BYTES:
            raise ValueError("LEGACY_EVIDENCE_BUDGET")
        self.legacy_evidence[digest] = {
            "origin": origin, "bytes": len(raw), "sha256": digest,
            "raw_b64": base64.b64encode(raw).decode("ascii"),
            "authority": False,
        }

    def save_state(self):
        state = super().save_state()
        state["legacy_custody"] = {
            "schema": SCHEMA, "status": self.legacy_history_status,
            "records": copy.deepcopy(self.legacy_evidence),
            "authority": False,
        }
        return state

    def load_state(self, state):
        # The legacy core's state loader supplies no signed/reviewed receipt.
        # Preserve its exact canonical contents; do not restore selector power.
        if not isinstance(state, dict):
            raise ValueError("STATE_NOT_OBJECT")
        before = copy.deepcopy(self.legacy_evidence)
        try:
            archive = state.get("legacy_custody")
            if archive is not None:
                if (not isinstance(archive, dict) or archive.get("schema") != SCHEMA
                        or archive.get("authority") is not False
                        or not isinstance(archive.get("records"), dict)
                        or len(archive["records"]) > MAX_RECORDS):
                    raise ValueError("LEGACY_CUSTODY_SCHEMA")
                for key, record in archive["records"].items():
                    if not isinstance(record, dict) or record.get("authority") is not False:
                        raise ValueError("LEGACY_RECORD_SCHEMA")
                    encoded = record.get("raw_b64")
                    if not isinstance(encoded, str) or len(encoded) > 4*((MAX_HISTORY_BYTES+2)//3):
                        raise ValueError("LEGACY_RECORD_SIZE")
                    raw = base64.b64decode(encoded, validate=True)
                    if (key != record.get("sha256") or key != hashlib.sha256(raw).hexdigest()
                            or type(record.get("bytes")) is not int or record["bytes"] != len(raw)
                            or record.get("origin") not in ("legacy_file", "unattested_state")):
                        raise ValueError("LEGACY_RECORD_BINDING")
                    self._remember(raw, record["origin"])
            incoming = {k: v for k, v in state.items() if k != "legacy_custody"}
            # Do not create new records for empty R2 state on every round trip.
            if any(incoming.values()):
                self._remember(_canonical(incoming), "unattested_state")
        except (ValueError, TypeError, KeyError, RecursionError):
            self.legacy_evidence = before
            raise
        if self.legacy_evidence:
            self.legacy_history_status = "QUARANTINED_NOT_ADMITTED"

    def inspect_anti_stub(self, *, path, source_bytes):
        """Accept source-bound ANTI-STUB diagnostics; never auto-apply a patch."""
        from restored.anti_stub import inspect_source
        return inspect_source(path=path, source_bytes=source_bytes)

    def prepare_anti_stub_candidate(self, *, finding, path, source_sha256, diagnostic_sha256):
        """Delegate diagnosis to the restored original INDUS; not patch admission."""
        from restored.indus_repair_candidate import build
        return build(module_key="anti_stub", source_sha256=source_sha256,
                     failure_receipt_sha256=diagnostic_sha256,
                     reason="Static suspect " + finding["kind"] + " " + finding["symbol"] +
                     "; establish reachability and reproduce a behavioral defect before repair.",
                     target_path=path)
