"""CONDUCTOR R2: source-bound receipt envelope for existing registry custody.

This module does not publish or grant authority. Existing registry-owned
conductor_receipt_archive_relay.py is the sole publisher.
"""
import base64
from tools.conductor_r2_transition import HEX40, HEX64, seal

SOURCE = "Hawkar-usls/Janus-Demiurge"
REGISTRY = "Hawkar-usls/janus-meta-registry"
REGISTRY_WORKFLOW = ".github/workflows/conductor-receipt-archive.yml"


def registry_candidate(observation, *, run_id, run_attempt, head_sha, artifact_name):
    if not isinstance(observation, dict) or observation.get("schema") != "janus.conductor.r2.bell_observation.v1":
        raise ValueError("R2_OBSERVATION")
    if not isinstance(run_id, int) or run_id <= 0 or not isinstance(run_attempt, int) or run_attempt < 1:
        raise ValueError("RUN_ID")
    if not isinstance(head_sha, str) or not HEX40.fullmatch(head_sha):
        raise ValueError("HEAD_SHA")
    if observation.get("transition", {}).get("head_sha") != head_sha:
        raise ValueError("SOURCE_HEAD_MISMATCH")
    if observation.get("receipt_sha256") != seal(observation["transition"]):
        raise ValueError("OBSERVATION_HASH")
    if observation.get("dispatch_authorized") is not False or observation.get("authority_delta") != 0:
        raise ValueError("AUTHORITY")
    if observation["transition"].get("state") != "HOLD":
        raise ValueError("NOT_HOLD")
    if artifact_name != "conductor-r2-organism-observation-" + str(run_id):
        raise ValueError("ARTIFACT_NAME")
    # The registry relay currently accepts only its v1 archive envelope.
    # A new R2 schema must not be silently relabeled as a v1 receipt.
    return {"schema": "janus.conductor.r2.registry_custody_candidate.v1",
            "source_repository": SOURCE, "source_run_id": run_id,
            "source_run_attempt": run_attempt, "source_head_sha": head_sha,
            "source_artifact_name": artifact_name,
            "source_receipt_sha256": observation["receipt_sha256"],
            "registry_repository": REGISTRY, "registry_workflow": REGISTRY_WORKFLOW,
            "registry_admission": "HOLD_PENDING_REGISTRY_SCHEMA_AND_REMOTE_READBACK",
            "survive": "NOT_EXAMINED", "maat": "NOT_EXAMINED",
            "promotion_authority": False, "dispatch_authority": False}
