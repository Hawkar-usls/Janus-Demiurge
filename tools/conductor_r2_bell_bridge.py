"""Read-only BELL -> CONDUCTOR R2 custody bridge; never dispatches or promotes."""
from tools.conductor_r2_transition import begin, advance, seal, HEX40, HEX64

BELL_ADMITTED = {"RENEWAL_CANDIDATE", "READ_ONLY_RENEWAL_CANDIDATE", "HOLD_COOLDOWN"}
BELL_TERMINAL = {"HOLD_ACTIVE_WORK", "HOLD_FAILURE_OR_STOP_NEEDS_TASK_ADMISSION",
                 "HOLD_CLAIM_EXISTS_OR_TRANSPORT_UNKNOWN", "HOLD_CHANGED_AFTER_CLAIM",
                 "HOLD_DISPATCH_UNCERTAIN_NO_RETRY", "STOP"}


def observe_bell(report, *, event_id, main_sha):
    """Bind an existing BELL receipt to a non-authoritative R2 observation.

    BELL continuation and R2 exam are different authorities. Even an eligible
    renewal is HOLD until actual execution and independent SURVIVE/MAAT evidence.
    """
    if not isinstance(report, dict) or report.get("schema") != "janus.bell.renewal.v1":
        raise ValueError("BELL_SCHEMA")
    if not isinstance(main_sha, str) or not HEX40.fullmatch(main_sha):
        raise ValueError("MAIN_SHA")
    status = report.get("status")
    if status not in BELL_ADMITTED | BELL_TERMINAL:
        if not isinstance(status, str) or not status.startswith("HOLD_"):
            raise ValueError("BELL_STATUS_UNKNOWN")
    if report.get("authority_delta") != 0 or report.get("failure_recovery_authorized") is not False:
        raise ValueError("BELL_AUTHORITY")
    if status in BELL_ADMITTED:
        if report.get("main_sha") != main_sha or not isinstance(report.get("receipt_sha256"), str) or not HEX64.fullmatch(report["receipt_sha256"]):
            raise ValueError("BELL_PROVENANCE")
        parent = report["receipt_sha256"]
    else:
        parent = seal({"bell_status": status, "source": "janus.bell.renewal.v1"})
    record = begin(event_id, "CONDUCTOR_BELL", main_sha, parent)
    record = advance(record, "HOLD")
    return {"schema": "janus.conductor.r2.bell_observation.v1",
            "bell_status": status, "bell_receipt_sha256": parent,
            "transition": record, "receipt_sha256": seal(record),
            "authority_delta": 0, "dispatch_authorized": False,
            "survive": "NOT_EXAMINED", "maat": "NOT_EXAMINED"}
