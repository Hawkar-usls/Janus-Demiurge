"""Read-only CONDUCTOR archival evidence bridge. NEVER admits training examples.

Caller supplies already fetched registry receipt bytes and an explicit sealed-source
manifest. No network, checkpoint writes, R8 mutation or model scoring.
"""
import base64
import binascii
import hashlib
import json
import re

SOURCE = "Hawkar-usls/Janus-Demiurge"
SCHEMA = "janus.conductor.registry_receipt.v1"
HOLD = "HOLD_PENDING_SOURCE_AND_EXAM_ISOLATION"
SHA = re.compile(r"^[0-9a-f]{64}$")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def inspect(receipt_bytes, prior_receipts=(), sealed_source_hashes=(), sealed_semantic_hashes=()):
    """Return evidence-only result; any uncertainty is a HOLD, never an admission."""
    errors = []
    try:
        receipt = json.loads(receipt_bytes)
        if not isinstance(receipt, dict):
            raise ValueError("RECEIPT_NOT_OBJECT")
        source = receipt.get("source")
        if not isinstance(source, dict):
            raise ValueError("SOURCE_MISSING")
        run = str(source.get("run_id", ""))
        attempt = str(source.get("run_attempt", ""))
        if (receipt.get("schema") != SCHEMA or source.get("repository") != SOURCE
                or not run.isdecimal() or not attempt.isdecimal()
                or int(run) <= 0 or int(attempt) <= 0
                or source.get("artifact_name") != "conductor-r2-organism-observation-" + run):
            errors.append("SOURCE_IDENTITY_INVALID")
        if (receipt.get("authority") != "ARCHIVE_CANDIDATE_ONLY"
                or receipt.get("training_admission") != HOLD
                or receipt.get("independent_maat") is not False):
            errors.append("AUTHORITY_INVALID")
        original_hash = receipt.get("original_sha256")
        if not isinstance(original_hash, str) or not SHA.fullmatch(original_hash):
            errors.append("ORIGINAL_SHA_INVALID")
        try:
            original = base64.b64decode(receipt["original_base64"], validate=True)
        except (KeyError, ValueError, binascii.Error, TypeError):
            original = b""
            errors.append("ORIGINAL_BYTES_INVALID")
        if len(original) > 786432 or len(original) == 0:
            errors.append("ORIGINAL_SIZE_INVALID")
        if receipt.get("original_size_bytes") != len(original) or sha(original) != original_hash:
            errors.append("ORIGINAL_INTEGRITY_INVALID")
        try:
            observation = json.loads(original)
            if not isinstance(observation, dict):
                errors.append("OBSERVATION_NOT_OBJECT")
        except (ValueError, UnicodeError):
            errors.append("OBSERVATION_NOT_JSON")
        if not isinstance(prior_receipts, (tuple, list, set, frozenset)):
            errors.append("DUPLICATE_INVENTORY_MISSING")
        elif (run, attempt) in prior_receipts or original_hash in prior_receipts:
            errors.append("DUPLICATE_RECEIPT")
        if not isinstance(sealed_source_hashes, (tuple, list, set, frozenset)) or not isinstance(sealed_semantic_hashes, (tuple, list, set, frozenset)):
            errors.append("SEALED_INVENTORY_INVALID")
        elif original_hash in sealed_source_hashes:
            errors.append("EXAM_EXACT_OVERLAP")
        # An archive does not establish semantic group provenance. Even with
        # no exact overlap, semantic independence remains unproven.
        errors.append("SEMANTIC_EXAM_ISOLATION_UNPROVEN")
        errors.append("R8_FEATURE_LABEL_ADMISSION_UNPROVEN")
        identity = {"repository": SOURCE, "run_id": run, "run_attempt": attempt,
                    "original_sha256": original_hash}
    except (ValueError, TypeError, KeyError) as exc:
        errors.append("MALFORMED_RECEIPT")
        identity = {}
    return {"schema": "janus.conductor.r8.evidence_bridge.r1",
            "identity": identity, "errors": sorted(set(errors)),
            "source_integrity_verified": not any(e in errors for e in
                ("MALFORMED_RECEIPT", "SOURCE_IDENTITY_INVALID", "AUTHORITY_INVALID",
                 "ORIGINAL_SHA_INVALID", "ORIGINAL_BYTES_INVALID",
                 "ORIGINAL_SIZE_INVALID", "ORIGINAL_INTEGRITY_INVALID",
                 "OBSERVATION_NOT_OBJECT", "OBSERVATION_NOT_JSON")),
            "r8_admission": "HOLD", "training_examples_created": 0,
            "exam_admitted": False, "independent_maat": False,
            "production_authority": False}
